//! The QUIC-LB connection-ID cipher of
//! [draft-ietf-quic-load-balancers-22](https://datatracker.ietf.org/doc/draft-ietf-quic-load-balancers-22/),
//! section 5.4.
//!
//! The cipher encrypts the server ID and nonce of a QUIC-LB connection ID with AES-128: one block
//! when they total 16 octets, and a four-pass Feistel network for every other total. The first
//! octet, the configuration rotation, and the nonce choice are protocol-layer concerns.

use core::fmt;

use super::aes;
use crate::{backend::stack::scrubbed, traits::ct};

/// Length of the QUIC-LB key in octets.
const KEY_LEN: usize = 16;
/// Largest server-ID and nonce total (section 5.3), and the length of every cipher buffer.
const MAX_LEN: usize = 19;
/// Total that selects the single-pass form (section 5.4.1).
const SINGLE_PASS_LEN: usize = 16;
/// Eight-byte words of dead stack that [`QuicLbCipher::new`] overwrites.
const NEW_SCRUB_WORDS: usize = cfg_select! {
  all(target_arch = "x86_64", any(windows, target_os = "uefi")) => 272,
  any(target_arch = "x86_64", target_arch = "aarch64") => 256,
  _ => 544,
};

/// A 128-bit QUIC-LB connection-ID key.
///
/// The key clears on drop. It is neither `Clone` nor `Copy`, and its `Debug` output names only the
/// type.
pub struct QuicLbKey([u8; KEY_LEN]);

impl QuicLbKey {
  /// Key length in bytes.
  pub const LENGTH: usize = KEY_LEN;

  /// Construct a key from the configuration's 16 octets.
  #[inline]
  #[must_use]
  pub const fn from_bytes(bytes: [u8; KEY_LEN]) -> Self {
    Self(bytes)
  }
}

impl fmt::Debug for QuicLbKey {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("QuicLbKey(****)")
  }
}

impl Drop for QuicLbKey {
  #[inline]
  fn drop(&mut self) {
    ct::zeroize(&mut self.0);
  }
}

/// The QUIC-LB cipher for one server-ID length and nonce length.
///
/// The plaintext is the server ID followed by the nonce, `server_id_len + nonce_len` octets in
/// all, at the start of a buffer of [`Self::MAX_PLAINTEXT_LEN`] octets:
///
/// - [`Self::encrypt`] replaces that plaintext prefix with its ciphertext. The octets after it are
///   unchanged, and the output does not depend on them.
/// - [`Self::decrypt_server_id`] leaves the server ID in the first `server_id_len` octets and sets
///   every later octet of the buffer to zero. The output does not depend on the octets after the
///   ciphertext prefix.
///
/// Neither operation allocates or fails. No branch or memory index depends on the key, the
/// plaintext, or the ciphertext. The number of AES passes and the masks depend only on the
/// lengths. Decryption needs three AES passes when the server ID is no longer than the nonce, and
/// four otherwise (section 5.5.2).
///
/// The context owns expanded AES-128 schedules, which clear on drop. It is neither `Clone` nor
/// `Copy`. Without AES hardware, the schedules are the bitsliced fixslice schedules. Construction
/// allocates them on the targets that have a hardware schedule, when `alloc` is enabled; other
/// builds store them inline.
pub struct QuicLbCipher {
  encrypt: aes::Aes128EncKey,
  /// The inverse cipher schedule, present only for the single-pass form.
  decrypt: Option<aes::Aes128DecKey>,
  layout: Layout,
  server_id_len: u8,
  nonce_len: u8,
}

impl fmt::Debug for QuicLbCipher {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("QuicLbCipher")
      .field("server_id_len", &self.server_id_len)
      .field("nonce_len", &self.nonce_len)
      .finish_non_exhaustive()
  }
}

impl QuicLbCipher {
  /// Shortest server ID in octets (section 5.3).
  pub const MIN_SERVER_ID_LEN: usize = 1;
  /// Shortest nonce in octets (section 5.3).
  pub const MIN_NONCE_LEN: usize = 4;
  /// Largest server-ID and nonce total in octets, and the length of every cipher buffer.
  pub const MAX_PLAINTEXT_LEN: usize = MAX_LEN;

  /// Construct the cipher for `key`, `server_id_len`, and `nonce_len`.
  ///
  /// Returns `None` unless the server ID is at least [`Self::MIN_SERVER_ID_LEN`] octets, the nonce
  /// is at least [`Self::MIN_NONCE_LEN`] octets, and their total is at most
  /// [`Self::MAX_PLAINTEXT_LEN`] octets.
  #[must_use]
  pub fn new(key: &QuicLbKey, server_id_len: usize, nonce_len: usize) -> Option<Self> {
    if server_id_len < Self::MIN_SERVER_ID_LEN
      || nonce_len < Self::MIN_NONCE_LEN
      || server_id_len.checked_add(nonce_len)? > MAX_LEN
    {
      return None;
    }
    let len = server_id_len.strict_add(nonce_len);
    // The schedules move into the result, and leave a copy below the scrub.
    scrubbed::<NEW_SCRUB_WORDS, _>(true, || {
      Some(Self {
        encrypt: aes::Aes128EncKey::expand(&key.0),
        decrypt: (len == SINGLE_PASS_LEN).then(|| aes::aes128_expand_decrypt_key(&key.0)),
        layout: Layout::new(len),
        server_id_len: u8::try_from(server_id_len).ok()?,
        nonce_len: u8::try_from(nonce_len).ok()?,
      })
    })
  }

  /// Server-ID length in octets.
  #[inline]
  #[must_use]
  pub const fn server_id_len(&self) -> usize {
    self.server_id_len as usize
  }

  /// Nonce length in octets.
  #[inline]
  #[must_use]
  pub const fn nonce_len(&self) -> usize {
    self.nonce_len as usize
  }

  /// Plaintext length: the server-ID length plus the nonce length.
  #[inline]
  const fn len(&self) -> usize {
    self.server_id_len().strict_add(self.nonce_len())
  }

  /// Encrypt the server ID and nonce at the start of `block` in place.
  ///
  /// The octets after `server_id_len + nonce_len` are unchanged, and the output does not depend on
  /// them.
  pub fn encrypt(&self, block: &mut [u8; MAX_LEN]) {
    if self.len() == SINGLE_PASS_LEN {
      let (head, _) = block
        .split_first_chunk_mut::<SINGLE_PASS_LEN>()
        .expect("a 19-octet buffer");
      let _scrub = self.encrypt.scrub();
      aes::aes128_serial(&self.encrypt, OneBlock(head));
    } else {
      self.passes(block, 1, 4);
    }
  }

  /// Decrypt the ciphertext at the start of `block` and leave the server ID in its first
  /// `server_id_len` octets.
  ///
  /// The output does not depend on the octets after `server_id_len + nonce_len`. Every octet after
  /// the server ID is set to zero.
  pub fn decrypt_server_id(&self, block: &mut [u8; MAX_LEN]) {
    if let Some(decrypt) = &self.decrypt {
      let _scrub = decrypt.scrub();
      let (head, _) = block
        .split_first_chunk_mut::<SINGLE_PASS_LEN>()
        .expect("a 19-octet buffer");
      aes::aes128_decrypt_block(decrypt, head);
    } else {
      // When the server ID fits in the left half, pass 1 recovers only nonce octets.
      let last = if self.server_id_len > self.nonce_len { 1 } else { 2 };
      self.passes(block, 4, last);
    }
    ct::zeroize(&mut block[self.server_id_len()..]);
  }

  /// Run the Feistel passes from `first` to `last` over `block`, in either direction, as one
  /// sequence of dependent AES blocks.
  #[inline]
  fn passes(&self, block: &mut [u8; MAX_LEN], first: u8, last: u8) {
    let _scrub = self.encrypt.scrub();
    aes::aes128_serial(
      &self.encrypt,
      Feistel {
        block,
        layout: &self.layout,
        first,
        last,
      },
    );
  }
}

/// The single pass of section 5.4.1: one AES block in place.
struct OneBlock<'a>(&'a mut [u8; SINGLE_PASS_LEN]);

impl aes::Aes128Serial for OneBlock<'_> {
  type Output = ();

  #[inline(always)]
  fn run(self, mut encrypt: impl FnMut([u8; 16], [u8; 16]) -> [u8; 16]) {
    *self.0 = encrypt(*self.0, [0; 16]);
  }
}

/// The Feistel passes of section 5.4.2.3 over the two halves of `block`, from pass `first` to pass
/// `last`.
struct Feistel<'a> {
  block: &'a mut [u8; MAX_LEN],
  layout: &'a Layout,
  first: u8,
  last: u8,
}

impl aes::Aes128Serial for Feistel<'_> {
  type Output = ();

  /// Each pass expands one half, encrypts it with `encrypt`, truncates the result to the half
  /// length, and XORs it into the other half. Odd passes read the left half and write the right.
  /// The halves, the masks, the expanded block, and its encryption are local values, which the
  /// fused backends keep in registers from the read of `block` to its write.
  #[inline(always)]
  fn run(self, mut encrypt: impl FnMut([u8; 16], [u8; 16]) -> [u8; 16]) {
    let Self {
      block,
      layout,
      first,
      last,
    } = self;
    let before = layout.split(block);
    let [mut left, mut right] = before;
    let (left_mask, right_mask) = (half(layout.left_mask), half(layout.right_mask));
    let len = layout.len;
    let mut pass = first;
    loop {
      if pass % 2 == 1 {
        right = feistel_pass(right, left, right_mask, len, pass, &mut encrypt);
      } else {
        left = feistel_pass(left, right, left_mask, len, pass, &mut encrypt);
      }
      if pass == last {
        break;
      }
      pass = if first < last {
        pass.strict_add(1)
      } else {
        pass.strict_sub(1)
      };
    }
    // Read the block again. The compiler otherwise keeps its plaintext on the stack during the passes.
    let block = core::hint::black_box(block);
    layout.apply([xor(left, before[0]), xor(right, before[1])], block);
  }
}

/// `target ^ (AES(expand(len, pass, source)) & mask)`: one pass of section 5.4.2.3.
///
/// expand places the half, then zero padding, then the length and the pass number. A half is zero
/// after its first `len / 2` octets, rounded up, and so after octet 10, so XOR with a block that
/// holds only the length and the pass number writes them in place.
#[inline(always)]
fn feistel_pass(
  target: Half,
  source: Half,
  mask: Half,
  len: u8,
  pass: u8,
  encrypt: &mut impl FnMut([u8; 16], [u8; 16]) -> [u8; 16],
) -> Half {
  let mut tweak = [0u8; 16];
  tweak[14] = len;
  tweak[15] = pass;
  let source = (u128::from(source[1]) << 64) | u128::from(source[0]);
  let output = half(encrypt(source.to_le_bytes(), tweak));
  xor(target, core::array::from_fn(|i| output[i] & mask[i]))
}

/// One Feistel half: the little-endian words of a 16-octet block, which holds the half in its
/// first `len / 2` octets (rounded up) and then zeros. The compiler keeps two words in one vector
/// register. It moves single octets through general registers and spills them.
type Half = [u64; 2];

#[inline(always)]
fn xor(a: Half, b: Half) -> Half {
  core::array::from_fn(|i| a[i] ^ b[i])
}

#[inline(always)]
fn half(block: [u8; 16]) -> Half {
  let (words, _) = block.as_chunks();
  [u64::from_le_bytes(words[0]), u64::from_le_bytes(words[1])]
}

/// Where the halves sit in the 19-octet buffer, fixed by the plaintext length at construction.
///
/// The buffer is read and written only through its two 16-octet windows, octets 0..16 and 3..19,
/// so every access has a fixed length and no runtime copy length exists. The right half starts at
/// octet `len - half`, which is at most 9, and ends before octet `len`, which is at most 19, so
/// it lies inside one window.
///
/// Each field is made of bytes, so the value has no padding. A move copies padding, which can hold key bytes of an
/// earlier call.
struct Layout {
  /// Ones over the left half, without the low four bits of its last octet for odd lengths.
  left_mask: [u8; 16],
  /// Ones over the right half, without the high four bits of its first octet for odd lengths.
  right_mask: [u8; 16],
  /// Whether the right half lies in the window at octet 3 (otherwise the window at octet 0).
  right_in_tail: bool,
  /// Bit offset of the right half inside its window.
  right_shift: u8,
  /// Bit offset of the right half from the start of the buffer.
  right_start: u8,
  /// Left and right shifts that move the right half from bit 0 to its place in the window at
  /// octet 3. One of the two is zero.
  tail_shifts: (u8, u8),
  /// Plaintext length, the `length` argument of expand (section 5.4.2.2).
  len: u8,
}

/// The 16-octet window at octet 0 of the buffer, as a little-endian integer.
#[inline(always)]
fn head(block: &[u8; MAX_LEN]) -> u128 {
  // Octets 0..16 of the 19-octet buffer.
  u128::from_le_bytes(*block.first_chunk::<16>().expect("a 19-octet buffer"))
}

/// The 16-octet window at octet 3 of the buffer, as a little-endian integer.
#[inline(always)]
fn tail(block: &[u8; MAX_LEN]) -> u128 {
  // Octets 3..19 of the 19-octet buffer.
  u128::from_le_bytes(*block.last_chunk::<16>().expect("a 19-octet buffer"))
}

impl Layout {
  /// The layout of a `len`-octet plaintext, 5 to 19 octets, other than 16: halves of `len / 2`
  /// octets, rounded up (section 5.4.2.3, step 2). For odd lengths, the halves share the middle
  /// octet: the left half keeps its high four bits and the right half its low four bits.
  fn new(len: usize) -> Self {
    let half = len.div_ceil(2);
    let start = len.strict_sub(half);
    let odd = len % 2 == 1;
    let mut left_mask = [0u8; 16];
    let mut right_mask = [0u8; 16];
    left_mask[..half].fill(0xff);
    right_mask[..half].fill(0xff);
    if odd {
      left_mask[half.strict_sub(1)] = 0xf0;
      right_mask[0] = 0x0f;
    }
    let right_in_tail = start >= 3;
    let window = if right_in_tail { 3 } else { 0 };
    Self {
      left_mask,
      right_mask,
      right_in_tail,
      right_shift: u8::try_from(start.strict_sub(window).strict_mul(8)).expect("small shift"),
      right_start: u8::try_from(start.strict_mul(8)).expect("small shift"),
      tail_shifts: if right_in_tail {
        (u8::try_from(start.strict_sub(3).strict_mul(8)).expect("small shift"), 0)
      } else {
        (
          0,
          u8::try_from(3usize.strict_sub(start).strict_mul(8)).expect("small shift"),
        )
      },
      len: u8::try_from(len).expect("QUIC-LB length fits one octet"),
    }
  }

  /// Split the plaintext or ciphertext at the start of `block` into its left and right halves.
  #[inline(always)]
  fn split(&self, block: &[u8; MAX_LEN]) -> [Half; 2] {
    let head = head(block);
    let window = if self.right_in_tail { tail(block) } else { head };
    [
      half((head & u128::from_le_bytes(self.left_mask)).to_le_bytes()),
      half(((window >> self.right_shift) & u128::from_le_bytes(self.right_mask)).to_le_bytes()),
    ]
  }

  /// XOR the `change` of the left and of the right half into `block` (section 5.4.2.3, step 12).
  /// For odd lengths, the left half holds the high bits of the shared middle octet and the right
  /// half its low bits. A change is zero outside its half, so the octets from `len` on keep their
  /// values.
  #[inline(always)]
  fn apply(&self, change: [Half; 2], block: &mut [u8; MAX_LEN]) {
    let [left, right] = change.map(|half| (u128::from(half[1]) << 64) | u128::from(half[0]));
    // The right half shifted to its place in each window: octet `start` of the buffer is octet
    // `start` of the head window and octet `start - 3` of the tail window.
    let head_new = head(block) ^ left ^ (right << self.right_start);
    let tail_new = tail(block) ^ (left >> 24) ^ ((right << self.tail_shifts.0) >> self.tail_shifts.1);
    // Octets 0..16, then octets 3..19. The windows agree on octets 3..16.
    *block.first_chunk_mut::<16>().expect("a 19-octet buffer") = head_new.to_le_bytes();
    *block.last_chunk_mut::<16>().expect("a 19-octet buffer") = tail_new.to_le_bytes();
  }
}
