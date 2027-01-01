//! AEGIS-256 authenticated encryption (draft-irtf-cfrg-aegis-aead).
//!
//! AES-round-based AEAD with a 256-bit key, 256-bit nonce, and 128-bit
//! authentication tag.

use core::fmt;

#[cfg(any(
  all(target_arch = "x86_64", target_feature = "sse2"),
  target_arch = "aarch64",
  all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ),
  all(target_arch = "riscv64", not(feature = "portable-only")),
  all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
))]
use super::targets::AeadBackend;
#[cfg(any(
  all(target_arch = "x86_64", target_feature = "sse2"),
  target_arch = "aarch64",
  all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ),
  all(target_arch = "riscv64", not(feature = "portable-only")),
  all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
))]
use super::targets::{AeadPrimitive, select_backend};
use super::{AeadBufferError, Nonce256, OpenError, SealError};
use crate::{
  backend::stack::scrubbed,
  traits::{
    Aead,
    aead::{DirectBuffers, DirectKernel},
  },
};

const KEY_SIZE: usize = 32;
const NONCE_SIZE: usize = Nonce256::LENGTH;
const TAG_SIZE: usize = 16;
const BLOCK_SIZE: usize = 16;
/// Eight-byte words that a kernel with secrets in memory can use below its caller.
const STACK_SCRUB_WORDS: usize = cfg_select! {
  target_pointer_width = "32" => 184,
  _ => 152,
};

/// Fibonacci-derived constant C0.
const C0: [u8; 16] = [
  0x00, 0x01, 0x01, 0x02, 0x03, 0x05, 0x08, 0x0d, 0x15, 0x22, 0x37, 0x59, 0x90, 0xe9, 0x79, 0x62,
];

/// Fibonacci-derived constant C1.
const C1: [u8; 16] = [
  0xdb, 0x3d, 0x18, 0x55, 0x6d, 0xc2, 0x2f, 0xf1, 0x20, 0x11, 0x31, 0x42, 0x73, 0xb5, 0x28, 0xdd,
];

type Block = [u8; BLOCK_SIZE];

/// The block operations of one backend. A value of the backend proves that the CPU has its instructions.
///
/// Each method is `#[inline(always)]`, so that [`crypt`] runs in the target-feature scope of the backend.
trait Backend {
  /// One block, in a register where the backend has one.
  type Vector: Copy;

  fn load(&self, block: &Block) -> Self::Vector;
  fn store(&self, vector: Self::Vector) -> Block;
  fn xor(&self, a: Self::Vector, b: Self::Vector) -> Self::Vector;
  /// `data` with the keystream block `S1 ^ S4 ^ S5 ^ (S2 & S3)`.
  fn transform(&self, state: &[Self::Vector; 6], data: Self::Vector) -> Self::Vector;
  /// The Update function. Each word becomes one AES round of the word before it, with its own old
  /// value as the round key. S0 also takes `message`.
  fn update(&self, state: &mut [Self::Vector; 6], message: Self::Vector);
}

/// The bitsliced steps of the portable AES.
struct Portable;

impl Backend for Portable {
  type Vector = Block;

  #[inline(always)]
  fn load(&self, block: &Block) -> Block {
    *block
  }

  #[inline(always)]
  fn store(&self, vector: Block) -> Block {
    vector
  }

  #[inline(always)]
  fn xor(&self, a: Block, b: Block) -> Block {
    (u128::from_ne_bytes(a) ^ u128::from_ne_bytes(b)).to_ne_bytes()
  }

  #[inline(always)]
  fn transform(&self, state: &[Block; 6], data: Block) -> Block {
    let [_, s1, s2, s3, s4, s5] = state.map(u128::from_ne_bytes);
    (u128::from_ne_bytes(data) ^ s1 ^ s4 ^ s5 ^ (s2 & s3)).to_ne_bytes()
  }

  #[inline(always)]
  fn update(&self, state: &mut [Block; 6], message: Block) {
    super::aes_fixslice_round::aegis256_update(state, &message);
  }
}

/// Seals or opens one message, and returns the tag over its plaintext.
///
/// No block goes through a library call such as `memcpy`: a call could save the registers that hold the
/// state on the stack.
#[inline(always)]
fn crypt<B: Backend, const OPEN: bool>(
  backend: &B,
  key: &[u8; KEY_SIZE],
  nonce: &[u8; NONCE_SIZE],
  aad: &[u8],
  payload: Payload<'_>,
) -> Aegis256Tag {
  let [key, nonce] = [key, nonce].map(|bytes| bytes.as_chunks::<BLOCK_SIZE>().0);
  let (k0, k1) = (backend.load(&key[0]), backend.load(&key[1]));
  let (c0, c1) = (backend.load(&C0), backend.load(&C1));
  let k0_n0 = backend.xor(k0, backend.load(&nonce[0]));
  let k1_n1 = backend.xor(k1, backend.load(&nonce[1]));
  let mut state = [k0_n0, k1_n1, c1, c0, backend.xor(k0, c0), backend.xor(k1, c1)];
  for _ in 0..4 {
    backend.update(&mut state, k0);
    backend.update(&mut state, k1);
    backend.update(&mut state, k0_n0);
    backend.update(&mut state, k1_n1);
  }

  let (blocks, tail) = aad.as_chunks::<BLOCK_SIZE>();
  let (fours, rest) = blocks.as_chunks::<4>();
  for four in fours {
    for block in four {
      backend.update(&mut state, backend.load(block));
    }
  }
  for block in rest {
    backend.update(&mut state, backend.load(block));
  }
  if !tail.is_empty() {
    backend.update(&mut state, backend.load(&super::padded_block(tail).to_be_bytes()));
  }

  let lengths = super::AeadByteLengths::from_usize(aad.len(), payload.len()).to_le_bits_block();
  payload.transform_blocks(
    #[inline(always)]
    |input, used| {
      let data = backend.load(&input);
      let mut output = backend.transform(&state, data);
      if OPEN && used != BLOCK_SIZE {
        // Zero bytes pad the last plaintext block.
        let keep = u128::MAX >> 128usize.strict_sub(used.strict_mul(8));
        output = backend.load(&(u128::from_le_bytes(backend.store(output)) & keep).to_le_bytes());
      }
      backend.update(&mut state, if OPEN { output } else { data });
      backend.store(output)
    },
  );

  let message = backend.xor(state[3], backend.load(&lengths));
  for _ in 0..7 {
    backend.update(&mut state, message);
  }
  let [s0, s1, s2, s3, s4, s5] = state;
  let first = backend.xor(backend.xor(s0, s1), backend.xor(s2, s3));
  Aegis256Tag::from_bytes(backend.store(backend.xor(first, backend.xor(s4, s5))))
}

#[cfg(target_arch = "aarch64")]
#[path = "aegis256/aarch64_ce.rs"]
mod ce;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "aegis256/x86_64_ni.rs"]
mod ni;
#[cfg(all(
  target_arch = "powerpc64",
  feature = "nightly",
  not(feature = "portable-only"),
  target_endian = "little"
))]
#[path = "aegis256/powerpc64_ppc.rs"]
mod ppc;
#[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
#[path = "aegis256/riscv64_zkne.rs"]
mod rv_zkne;
#[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
#[path = "aegis256/riscv64_zvkned.rs"]
mod rv_zvkned;
#[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
#[path = "aegis256/s390x_vperm.rs"]
mod s390x_vperm;
#[cfg(any(
  all(target_arch = "x86_64", target_feature = "sse2"),
  target_arch = "aarch64",
  all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ),
  all(target_arch = "riscv64", not(feature = "portable-only")),
  all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
))]
#[inline]
fn resolve_backend() -> AeadBackend {
  select_backend(
    AeadPrimitive::Aegis256,
    crate::platform::Arch::current(),
    crate::platform::caps(),
  )
}

// Key

define_aead_key_type!(Aegis256Key, KEY_SIZE, "AEGIS-256 256-bit secret key.");

// Tag

define_aead_tag_type!(Aegis256Tag, TAG_SIZE, "AEGIS-256 128-bit authentication tag.");

// AEAD

/// AEGIS-256 authenticated encryption with associated data.
///
/// AES-round-based AEAD with a 256-bit key, 256-bit nonce, and 128-bit
/// authentication tag.
///
/// # Security
///
/// On x86_64 (AES-NI), aarch64 (AES-CE), and POWER (vcipher), AES rounds use
/// dedicated hardware instructions. On RISC-V without hardware AES extensions
/// (Zkne / Zvkned), the implementation falls back to a fixed-work portable
/// source implementation without secret-indexed lookup tables. These source
/// and ISA properties are necessary, not sufficient: generated-code timing
/// claims are configuration- and release-evidence-bound; see `ct.toml`.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "os-entropy")]
/// # {
/// use rscrypto::{Aead, Aegis256, Aegis256Key};
///
/// let key = Aegis256Key::from_bytes([0u8; 32]);
/// let aead = Aegis256::new(&key);
///
/// let mut buf = *b"hello";
/// let (nonce, tag) = aead.seal_random_in_place(b"", &mut buf)?;
/// aead.decrypt_in_place(&nonce, b"", &mut buf, &tag)?;
/// assert_eq!(&buf, b"hello");
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Tampering is reported as an opaque verification failure.
///
/// ```
/// # #[cfg(feature = "os-entropy")]
/// # {
/// use rscrypto::{Aead, Aegis256, Aegis256Key, aead::OpenError};
///
/// let key = Aegis256Key::from_bytes([0u8; 32]);
/// let aead = Aegis256::new(&key);
///
/// let mut sealed = [0u8; 5 + Aegis256::TAG_SIZE];
/// let nonce = aead.seal_random(b"", b"hello", &mut sealed)?;
/// sealed[0] ^= 1;
///
/// let mut opened = [0u8; 5];
/// assert_eq!(
///   aead.decrypt(&nonce, b"", &sealed, &mut opened),
///   Err(OpenError::verification())
/// );
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Aegis256 {
  key: Aegis256Key,
  #[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(
      target_arch = "powerpc64",
      feature = "nightly",
      not(feature = "portable-only"),
      target_endian = "little"
    ),
    all(target_arch = "riscv64", not(feature = "portable-only")),
    all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
  ))]
  backend: AeadBackend,
}

impl fmt::Debug for Aegis256 {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Aegis256").finish_non_exhaustive()
  }
}

impl Aegis256 {
  /// Key length in bytes.
  pub const KEY_SIZE: usize = KEY_SIZE;

  /// Nonce length in bytes.
  pub const NONCE_SIZE: usize = NONCE_SIZE;

  /// Tag length in bytes.
  pub const TAG_SIZE: usize = TAG_SIZE;

  /// Construct a new AEGIS-256 instance from `key`.
  #[inline]
  #[must_use]
  pub fn new(key: &Aegis256Key) -> Self {
    <Self as Aead>::new(key)
  }

  /// Rebuild a typed tag from raw tag bytes.
  #[inline]
  pub fn tag_from_slice(bytes: &[u8]) -> Result<Aegis256Tag, AeadBufferError> {
    <Self as Aead>::tag_from_slice(bytes)
  }

  /// Decrypt `buffer` in place and verify the detached authentication tag.
  #[inline]
  pub fn decrypt_in_place(
    &self,
    nonce: &Nonce256,
    aad: &[u8],
    buffer: &mut [u8],
    tag: &Aegis256Tag,
  ) -> Result<(), OpenError> {
    <Self as Aead>::decrypt_in_place(self, nonce, aad, buffer, tag)
  }

  /// Decrypt a combined `ciphertext || tag` into `out`.
  #[inline]
  pub fn decrypt(
    &self,
    nonce: &Nonce256,
    aad: &[u8],
    ciphertext_and_tag: &[u8],
    out: &mut [u8],
  ) -> Result<(), OpenError> {
    <Self as Aead>::decrypt(self, nonce, aad, ciphertext_and_tag, out)
  }
}

/// Calls `block` with each index below `count`, in order, four for each pass of the loop.
///
/// Each block moves the state words by one place. One pass for each block copies them back between
/// registers, and on Arm64 the copies cost up to 40% of the bulk speed.
#[inline(always)]
fn in_fours(count: usize, mut block: impl FnMut(usize)) {
  let single = count % 4;
  for i in 0..single {
    block(i);
  }
  for first in (single..count).step_by(4) {
    for i in first..first.strict_add(4) {
      block(i);
    }
  }
}

/// Both forms permit one forward transform. In-place input is read before its output is written.
enum Payload<'a> {
  InPlace(&'a mut [u8]),
  Direct(DirectBuffers<'a, 'a>),
}

impl Payload<'_> {
  fn len(&self) -> usize {
    match self {
      Self::InPlace(bytes) => bytes.len(),
      Self::Direct(buffers) => buffers.input.len(),
    }
  }

  #[inline]
  fn pointers(&mut self) -> (*const u8, *mut u8) {
    match self {
      Self::InPlace(bytes) => {
        let ptr = bytes.as_mut_ptr();
        (ptr, ptr)
      }
      Self::Direct(buffers) => (buffers.input.as_ptr(), buffers.out.as_mut_ptr().cast()),
    }
  }

  /// The final block is zero-padded. Only its original bytes go to the destination.
  ///
  /// Each caller marks its closure `#[inline(always)]`. An out-of-line closure keeps the cipher
  /// state in memory, passes each block by value, and takes `used` at run time.
  #[inline(always)]
  fn transform_blocks(mut self, mut transform: impl FnMut(Block, usize) -> Block) {
    let len = self.len();
    let (src, dst) = self.pointers();
    in_fours(
      len / BLOCK_SIZE,
      #[inline(always)]
      |i| {
        // SAFETY: both spans contain this entire block. Block has byte alignment.
        // The value load finishes before the store, including when the pointers are equal.
        unsafe {
          let block = src.cast::<Block>().add(i).read();
          dst.cast::<Block>().add(i).write(transform(block, BLOCK_SIZE));
        }
      },
    );
    let tail = len % BLOCK_SIZE;
    if tail != 0 {
      let offset = len.strict_sub(tail);
      // SAFETY: both spans have exactly `tail` bytes left. The input is read before the output is written.
      unsafe {
        let block = super::padded_block(core::slice::from_raw_parts(src.add(offset), tail));
        super::write_head(&transform(block.to_be_bytes(), tail), dst.add(offset), tail);
      }
    }
  }
}

impl Aegis256 {
  /// The kernels return the tag in its own type. A conversion here would leave a copy of a rejected tag.
  fn crypt<const OPEN: bool>(&self, nonce: &Nonce256, aad: &[u8], payload: Payload<'_>) -> Aegis256Tag {
    let key = self.key.as_bytes();
    let nonce = nonce.as_bytes();
    // The next two kernels keep each secret in a register.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self.backend == AeadBackend::X86Aesni {
      // SAFETY: backend resolution established AES-NI and AVX.
      return unsafe { ni::crypt::<OPEN>(key, nonce, aad, payload) };
    }
    #[cfg(target_arch = "aarch64")]
    if self.backend == AeadBackend::Aarch64Aes {
      // SAFETY: backend resolution established AES-CE and NEON.
      return unsafe { ce::crypt::<OPEN>(key, nonce, aad, payload) };
    }
    scrubbed::<STACK_SCRUB_WORDS, _>(true, || {
      #[cfg(all(
        target_arch = "powerpc64",
        feature = "nightly",
        not(feature = "portable-only"),
        target_endian = "little"
      ))]
      if self.backend == AeadBackend::Power8Crypto {
        // SAFETY: backend resolution established POWER8 vector crypto.
        return unsafe { ppc::crypt::<OPEN>(key, nonce, aad, payload) };
      }
      #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
      if self.backend == AeadBackend::Riscv64VectorCrypto {
        // SAFETY: backend resolution established vector AES.
        return unsafe { rv_zvkned::crypt::<OPEN>(key, nonce, aad, payload) };
      }
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      if self.backend == AeadBackend::Riscv64ScalarCrypto {
        // SAFETY: backend resolution established scalar AES.
        return unsafe { rv_zkne::crypt::<OPEN>(key, nonce, aad, payload) };
      }
      #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
      if self.backend == AeadBackend::S390xVperm {
        // SAFETY: backend resolution established the vector facility.
        return unsafe { s390x_vperm::crypt::<OPEN>(key, nonce, aad, payload) };
      }
      crypt::<_, OPEN>(&Portable, key, nonce, aad, payload)
    })
  }
}

// SAFETY: every selected kernel writes exactly the validated payload length.
// Only initialized block values enter the destination, including on a partial final block.
unsafe impl DirectKernel for Aegis256 {
  fn valid_direct_lengths(aad_len: usize, text_len: usize) -> bool {
    super::AeadByteLengths::try_new_bit_lengths(aad_len, text_len).is_ok()
  }

  fn verify_direct(computed: &mut Self::Tag, supplied: &Self::Tag) -> Result<(), OpenError> {
    super::verify(&mut computed.0, supplied.as_bytes(), &mut [])
  }

  fn transform_direct<const OPEN: bool>(
    &self,
    nonce: &Nonce256,
    aad: &[u8],
    buffers: DirectBuffers<'_, '_>,
  ) -> Aegis256Tag {
    self.crypt::<OPEN>(nonce, aad, Payload::Direct(buffers))
  }
}

impl crate::traits::RandomNonceAead for Aegis256 {}

impl Aead for Aegis256 {
  const KEY_SIZE: usize = KEY_SIZE;
  const NONCE_SIZE: usize = NONCE_SIZE;
  const TAG_SIZE: usize = TAG_SIZE;

  type Key = Aegis256Key;
  type Nonce = Nonce256;
  type Tag = Aegis256Tag;

  fn new(key: &Self::Key) -> Self {
    Self {
      // First, because a copy of the key would stay on the stack during this call.
      #[cfg(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        all(
          target_arch = "powerpc64",
          feature = "nightly",
          not(feature = "portable-only"),
          target_endian = "little"
        ),
        all(target_arch = "riscv64", not(feature = "portable-only")),
        all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
      ))]
      backend: resolve_backend(),
      key: key.duplicate_secret(),
    }
  }

  fn tag_from_slice(bytes: &[u8]) -> Result<Self::Tag, AeadBufferError> {
    if bytes.len() != TAG_SIZE {
      return Err(AeadBufferError::new());
    }
    let mut tag = [0u8; TAG_SIZE];
    tag.copy_from_slice(bytes);
    Ok(Aegis256Tag::from_bytes(tag))
  }

  fn __encrypt_in_place_with_nonce(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffer: &mut [u8],
    _token: crate::traits::aead::SealToken,
  ) -> Result<Self::Tag, SealError> {
    super::seal_bit_lengths(aad.len(), buffer.len())?;

    Ok(self.crypt::<false>(nonce, aad, Payload::InPlace(buffer)))
  }

  fn decrypt_in_place(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffer: &mut [u8],
    tag: &Self::Tag,
  ) -> Result<(), OpenError> {
    super::open_bit_lengths(aad.len(), buffer.len())?;

    let mut computed = self.crypt::<true>(nonce, aad, Payload::InPlace(buffer));
    super::verify(&mut computed.0, tag.as_bytes(), buffer)
  }
}

// Tests

#[cfg(test)]
mod tests {
  use super::*;
  use crate::aead::{
    expert::AeadWithNonce,
    test_vectors::{hex_array, hex_vec as hex},
  };

  /// AESRound of the draft on one block, through the bitsliced steps of the portable AES.
  fn portable_aes_round(block: &[u8; 16], round_key: &[u8; 16]) -> [u8; 16] {
    use super::super::aes_fixslice_round::{add_sbox_constant, mix_columns, pack, shift_rows, sub_bytes, unpack};
    let mut state = pack([block; 4]);
    sub_bytes(&mut state);
    add_sbox_constant(&mut state);
    shift_rows::<1>(&mut state);
    mix_columns::<0>(&mut state);
    Portable.xor(unpack(&state)[0], *round_key)
  }

  fn hex_block(s: &str) -> [u8; 16] {
    hex_array(s)
  }

  // -- AESRound test vector (Appendix A.1) --

  #[test]
  fn aes_round_matches_spec_vector() {
    let input = hex_block("000102030405060708090a0b0c0d0e0f");
    let rk = hex_block("101112131415161718191a1b1c1d1e1f");
    let expected = hex_block("7a7b4e5638782546a8c0477a3b813f43");

    assert_eq!(portable_aes_round(&input, &rk), expected);
  }

  // -- Update test vector (Appendix A.2) --

  #[test]
  fn update_matches_spec_vector() {
    let mut s = [
      hex_block("1fa1207ed76c86f2c4bb40e8b395b43e"),
      hex_block("b44c375e6c1e1978db64bcd12e9e332f"),
      hex_block("0dab84bfa9f0226432ff630f233d4e5b"),
      hex_block("d7ef65c9b93e8ee60c75161407b066e7"),
      hex_block("a760bb3da073fbd92bdc24734b1f56fb"),
      hex_block("a828a18d6a964497ac6e7e53c5f55c73"),
    ];
    let m = hex_block("b165617ed04ab738afb2612c6d18a1ec");

    Portable.update(&mut s, m);

    assert_eq!(s[0], hex_block("e6bc643bae82dfa3d991b1b323839dcd"));
    assert_eq!(s[1], hex_block("648578232ba0f2f0a3677f617dc052c3"));
    assert_eq!(s[2], hex_block("ea788e0e572044a46059212dd007a789"));
    assert_eq!(s[3], hex_block("2f1498ae19b80da13fba698f088a8590"));
    assert_eq!(s[4], hex_block("a54c2ee95e8c2a2c3dae2ec743ae6b86"));
    assert_eq!(s[5], hex_block("a3240fceb68e32d5d114df1b5363ab67"));
  }

  // -- Spec test vectors (Appendix A.3) --

  fn spec_key() -> Aegis256Key {
    Aegis256Key::from_bytes(hex_array(concat!(
      "10010000000000000000000000000000",
      "00000000000000000000000000000000"
    )))
  }

  fn spec_nonce() -> Nonce256 {
    let mut nonce_bytes = [0u8; 32];
    nonce_bytes[..16].copy_from_slice(&hex_block("10000200000000000000000000000000"));
    nonce_bytes[16..].copy_from_slice(&hex_block("00000000000000000000000000000000"));
    Nonce256::from_bytes(nonce_bytes)
  }

  fn verify_encrypt(msg: &[u8], aad: &[u8], expected_ct_hex: &str, expected_tag128_hex: &str) {
    let aead = Aegis256::new(&spec_key());
    let nonce = spec_nonce();
    let expected_ct = hex(expected_ct_hex);
    let expected_tag = hex(expected_tag128_hex);

    // Encrypt.
    let mut buf = msg.to_vec();
    let tag = aead
      .encrypt_in_place(&nonce, aad, &mut buf)
      .expect("AEGIS-256 specification-vector encryption must succeed");
    assert_eq!(&buf, &expected_ct, "ciphertext mismatch");
    assert_eq!(tag.as_bytes(), expected_tag.as_slice(), "tag mismatch");

    // Decrypt round-trip.
    aead
      .decrypt_in_place(&nonce, aad, &mut buf, &tag)
      .expect("AEGIS-256 specification-vector decryption must succeed");
    assert_eq!(&buf, msg, "plaintext recovery mismatch");
  }

  /// Test vector 1: 16 bytes msg, no AAD.
  #[test]
  fn spec_vector_1() {
    verify_encrypt(
      &[0u8; 16],
      b"",
      "754fc3d8c973246dcc6d741412a4b236",
      "3fe91994768b332ed7f570a19ec5896e",
    );
  }

  /// Test vector 2: empty msg, no AAD (tag-only).
  #[test]
  fn spec_vector_2() {
    verify_encrypt(b"", b"", "", "e3def978a0f054afd1e761d7553afba3");
  }

  /// Test vector 3: 32 bytes msg + 8 bytes AAD.
  #[test]
  fn spec_vector_3() {
    verify_encrypt(
      &hex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"),
      &hex("0001020304050607"),
      "f373079ed84b2709faee373584585d60accd191db310ef5d8b11833df9dec711",
      "8d86f91ee606e9ff26a01b64ccbdd91d",
    );
  }

  /// Test vector 4: 13 bytes msg + 8 bytes AAD (partial block).
  #[test]
  fn spec_vector_4() {
    verify_encrypt(
      &hex("000102030405060708090a0b0c0d"),
      &hex("0001020304050607"),
      "f373079ed84b2709faee37358458",
      "c60b9c2d33ceb058f96e6dd03c215652",
    );
  }

  /// Test vector 5: 40 bytes msg + 42 bytes AAD (multiple blocks + partial).
  #[test]
  fn spec_vector_5() {
    verify_encrypt(
      &hex("101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f3031323334353637"),
      &hex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20212223242526272829"),
      "57754a7d09963e7c787583a2e7b859bb24fa1e04d49fd550b2511a358e3bca252a9b1b8b30cc4a67",
      "ab8a7d53fd0e98d727accca94925e128",
    );
  }

  // -- Functional tests --

  #[test]
  fn buffer_zeroed_on_auth_failure() {
    let key = Aegis256Key::from_bytes([0x42; 32]);
    let nonce = Nonce256::from_bytes([0x13; 32]);
    let aead = Aegis256::new(&key);

    let mut buf = *b"zero me on failure";
    let tag = aead
      .encrypt_in_place(&nonce, b"aad", &mut buf)
      .expect("AEGIS-256 test setup encryption must succeed");

    let mut bad_tag = tag.to_bytes();
    bad_tag[0] ^= 0xFF;
    let bad_tag = Aegis256Tag::from_bytes(bad_tag);

    assert_eq!(
      aead.decrypt_in_place(&nonce, b"aad", &mut buf, &bad_tag),
      Err(OpenError::verification())
    );
    assert!(buf.iter().all(|&b| b == 0), "buffer not zeroed on auth failure");
  }

  #[test]
  fn tampered_ciphertext_fails() {
    let key = Aegis256Key::from_bytes([1; 32]);
    let nonce = Nonce256::from_bytes([2; 32]);
    let aead = Aegis256::new(&key);

    let mut buf = *b"secret";
    let tag = aead
      .encrypt_in_place(&nonce, b"", &mut buf)
      .expect("AEGIS-256 test setup encryption must succeed");

    buf[0] ^= 1;
    assert_eq!(
      aead.decrypt_in_place(&nonce, b"", &mut buf, &tag),
      Err(OpenError::verification())
    );
    assert_eq!(&buf, &[0u8; 6]);
  }

  #[test]
  fn tampered_tag_fails() {
    let key = Aegis256Key::from_bytes([3; 32]);
    let nonce = Nonce256::from_bytes([4; 32]);
    let aead = Aegis256::new(&key);

    let mut buf = *b"data";
    let tag = aead
      .encrypt_in_place(&nonce, b"aad", &mut buf)
      .expect("AEGIS-256 test setup encryption must succeed");

    let mut bad_tag_bytes = tag.to_bytes();
    bad_tag_bytes[15] ^= 1;
    let bad_tag = Aegis256Tag::from_bytes(bad_tag_bytes);

    assert_eq!(
      aead.decrypt_in_place(&nonce, b"aad", &mut buf, &bad_tag),
      Err(OpenError::verification())
    );
    assert_eq!(&buf, &[0u8; 4]);
  }

  #[test]
  fn wrong_aad_fails() {
    let key = Aegis256Key::from_bytes([5; 32]);
    let nonce = Nonce256::from_bytes([6; 32]);
    let aead = Aegis256::new(&key);

    let mut buf = *b"msg";
    let tag = aead
      .encrypt_in_place(&nonce, b"correct", &mut buf)
      .expect("AEGIS-256 test setup encryption must succeed");

    assert_eq!(
      aead.decrypt_in_place(&nonce, b"wrong", &mut buf, &tag),
      Err(OpenError::verification())
    );
  }

  #[test]
  fn wrong_nonce_fails() {
    let key = Aegis256Key::from_bytes([9; 32]);
    let nonce = Nonce256::from_bytes([10; 32]);
    let aead = Aegis256::new(&key);

    let mut buf = *b"nonce test";
    let tag = aead
      .encrypt_in_place(&nonce, b"aad", &mut buf)
      .expect("AEGIS-256 test setup encryption must succeed");

    let wrong_nonce = Nonce256::from_bytes([11; 32]);
    assert_eq!(
      aead.decrypt_in_place(&wrong_nonce, b"aad", &mut buf, &tag),
      Err(OpenError::verification())
    );
  }

  #[test]
  fn tag_from_slice_rejects_wrong_length() {
    assert_eq!(
      Aegis256::tag_from_slice(&[0u8; 15]).expect_err("short AEGIS-256 tag must be rejected"),
      AeadBufferError::new()
    );
    assert_eq!(
      Aegis256::tag_from_slice(&[0u8; 17]).expect_err("long AEGIS-256 tag must be rejected"),
      AeadBufferError::new()
    );
    let tag = Aegis256::tag_from_slice(&[0u8; 16]).expect("16-byte AEGIS-256 tag must be accepted");
    assert_eq!(tag.as_bytes(), &[0u8; 16]);
  }

  // -- vperm S-box table validation --
  //
  // Verifies the Hamburg tower-field lookup tables produce the correct AES
  // S-box output for all 256 input values. This runs on all platforms using
  // pure scalar simulation of the VPERM operations, catching transcription
  // errors in the constant tables without needing s390x hardware.

  /// Scalar simulation of vperm: table[index & 0x0F].
  fn vperm_scalar(table: &[u8; 16], index: u8) -> u8 {
    table[usize::from(index & 0x0F)]
  }

  /// Scalar simulation of vperm with PSHUFB zeroing: returns 0 when bit 7 set.
  fn vperm_z_scalar(table: &[u8; 16], index: u8) -> u8 {
    if index & 0x80 != 0 {
      0
    } else {
      table[usize::from(index & 0x0F)]
    }
  }

  // The Hamburg vperm tables of the IBM Z kernel.
  use super::super::aes_vperm::{
    VPERM_INV_HI as T_INV_HI, VPERM_INV_LO as T_INV_LO, VPERM_IPT_HI as T_IPT_HI, VPERM_IPT_LO as T_IPT_LO,
    VPERM_SBOT as T_SBOT, VPERM_SBOU as T_SBOU,
  };

  /// Compute AES S-box for one byte using the vperm tower-field tables.
  ///
  /// This mirrors the `aes_round` Phase 2-4 logic (input transform,
  /// GF(2^4) inverse, output transform) but operates on a single byte
  /// without SIMD.
  fn vperm_sbox_scalar(input: u8) -> u8 {
    let lo_nib = input & 0x0F;
    let hi_nib = input >> 4;

    // Phase 2: Input transform (AES basis → tower field)
    let ipt_l = vperm_scalar(&T_IPT_LO, lo_nib);
    let ipt_h = vperm_scalar(&T_IPT_HI, hi_nib);
    let x = ipt_l ^ ipt_h;

    // Phase 3: Nibble extraction of transformed value
    let t_lo = x & 0x0F;
    let t_hi = x >> 4;

    // Phase 4: GF(2^4) inverse (5 vperm + 5 XOR)
    // vperm_z_scalar emulates PSHUFB zeroing for indices with bit 7 set.
    let ak = vperm_scalar(&T_INV_HI, t_lo);
    let j = t_hi ^ t_lo;
    let inv_i = vperm_scalar(&T_INV_LO, t_hi);
    let iak = inv_i ^ ak;
    let inv_j = vperm_scalar(&T_INV_LO, j);
    let jak = inv_j ^ ak;
    let inv_iak = vperm_z_scalar(&T_INV_LO, iak); // zeroing for 0x80 sentinel
    let io = inv_iak ^ j; // output high nibble
    let inv_jak = vperm_z_scalar(&T_INV_LO, jak); // zeroing for 0x80 sentinel
    let jo = inv_jak ^ t_hi; // output low nibble

    // Phase 5: Output transform (SubBytes only, no MixColumns)
    // sbo tables encode the combined inverse-isomorphism + AES affine
    // WITHOUT MixColumns — giving the pure S-box output.
    // io/jo can have bit 7 set from the 0x80 sentinel, so use vperm_z.
    let su = vperm_z_scalar(&T_SBOU, io);
    let st = vperm_z_scalar(&T_SBOT, jo);
    su ^ st
  }

  #[test]
  fn vperm_sbox_tables_match_aes_sbox() {
    // The canonical AES S-box (FIPS 197, Table 4).
    #[rustfmt::skip]
    const AES_SBOX: [u8; 256] = [
      0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
      0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
      0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
      0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
      0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
      0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
      0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
      0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
      0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
      0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
      0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
      0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
      0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
      0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
      0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
      0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
    ];

    for input in u8::MIN..=u8::MAX {
      let got = vperm_sbox_scalar(input);
      // The Hamburg vperm S-box omits the AES affine constant.
      // vpaes_sbox(x) = AES_sbox(x) ^ AES_AFFINE for all x.
      use super::super::aes_vperm::AES_AFFINE;
      let expected = AES_SBOX[usize::from(input)] ^ AES_AFFINE;
      assert_eq!(got, expected, "vperm S-box mismatch at input 0x{input:02X}");
    }
  }

  // -- Full vperm AES round validation --
  //
  // Simulates the complete vperm AES round (SubBytes + ShiftRows +
  // MixColumns + AddRoundKey) using scalar operations and verifies
  // it matches the portable AES round for multiple test vectors.

  /// Full vperm AES round simulation (scalar): SubBytes → ShiftRows → MixColumns → AddRoundKey.
  fn vperm_aes_round_scalar(block: &[u8; 16], round_key: &[u8; 16]) -> [u8; 16] {
    // SubBytes via vperm tower field (includes affine constant compensation)
    use super::super::aes_vperm::{AES_AFFINE, VPERM_SR as SR};
    let mut sb = [0u8; 16];
    for (substituted, &input) in sb.iter_mut().zip(block) {
      *substituted = vperm_sbox_scalar(input) ^ AES_AFFINE;
    }

    // ShiftRows
    let mut sr = [0u8; 16];
    for (shifted, &source) in sr.iter_mut().zip(&SR) {
      *shifted = sb[usize::from(source)];
    }

    // MixColumns via xtime decomposition
    fn xtime(b: u8) -> u8 {
      let doubled = u16::from(b).strict_mul(2);
      let reduced = if doubled & 0x100 == 0 { doubled } else { doubled ^ 0x11B };
      u8::try_from(reduced).expect("AES polynomial reduction must produce one byte")
    }
    let mut mc = [0u8; 16];
    for (source, mixed) in sr.as_chunks::<4>().0.iter().zip(mc.as_chunks_mut::<4>().0) {
      let [b0, b1, b2, b3] = *source;
      *mixed = [
        xtime(b0) ^ xtime(b1) ^ b1 ^ b2 ^ b3,
        b0 ^ xtime(b1) ^ xtime(b2) ^ b2 ^ b3,
        b0 ^ b1 ^ xtime(b2) ^ xtime(b3) ^ b3,
        xtime(b0) ^ b0 ^ b1 ^ b2 ^ xtime(b3),
      ];
    }

    // AddRoundKey
    let mut result = [0u8; 16];
    for ((output, &mixed), &key_byte) in result.iter_mut().zip(&mc).zip(round_key) {
      *output = mixed ^ key_byte;
    }
    result
  }

  #[test]
  fn vperm_full_round_matches_portable() {
    let input = hex_block("000102030405060708090a0b0c0d0e0f");
    let rk = hex_block("101112131415161718191a1b1c1d1e1f");
    let expected = portable_aes_round(&input, &rk);

    let got = vperm_aes_round_scalar(&input, &rk);
    assert_eq!(got, expected, "vperm round mismatch for spec vector");

    // Test with all-zero
    let zero = [0u8; 16];
    assert_eq!(vperm_aes_round_scalar(&zero, &zero), portable_aes_round(&zero, &zero));

    // Test with all-0xFF
    let ff = [0xFFu8; 16];
    assert_eq!(vperm_aes_round_scalar(&ff, &ff), portable_aes_round(&ff, &ff));

    // Test with random-looking patterns
    let a = hex_block("deadbeefcafebabe0123456789abcdef");
    let b = hex_block("fedcba9876543210aabbccddeeff0011");
    assert_eq!(vperm_aes_round_scalar(&a, &b), portable_aes_round(&a, &b));

    // Exhaustive: test all single-byte patterns in position 0
    for val in u8::MIN..=u8::MAX {
      let mut block = [0u8; 16];
      block[0] = val;
      let key = [0u8; 16];
      let got = vperm_aes_round_scalar(&block, &key);
      let expected = portable_aes_round(&block, &key);
      assert_eq!(got, expected, "vperm round mismatch for block[0]=0x{:02X}", val,);
    }
  }
}
