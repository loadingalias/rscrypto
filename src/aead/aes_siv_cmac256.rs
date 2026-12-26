//! AES-SIV-CMAC-256 nonce-based authenticated encryption (RFC 5297).
//!
//! This module implements only the registered 32-byte-key RFC 5116 profile. It does not expose
//! deterministic SIV, CMAC, S2V, raw AES, or a vector-of-associated-data interface.

use core::fmt;

use super::{AeadBufferError, OpenError, SealError, aes};
use crate::{backend::stack::scrubbed, traits::ct};

const BLOCK_SIZE: usize = 16;
const KEY_SIZE: usize = 32;
const TAG_SIZE: usize = 16;
/// Eight-byte words of dead stack that [`AesSivCmac256::new`] overwrites.
const NEW_SCRUB_WORDS: usize = cfg_select! {
  any(target_arch = "x86_64", target_arch = "aarch64") => 256,
  _ => 384,
};

define_aead_key_type!(AesSivCmac256Key, KEY_SIZE, "AES-SIV-CMAC-256 secret key (32 bytes).");

define_aead_tag_type!(
  AesSivCmac256Tag,
  TAG_SIZE,
  "AES-SIV-CMAC-256 synthetic-IV authentication tag (16 bytes)."
);

define_unit_error! {
  /// Empty nonce supplied to the AES-SIV-CMAC-256 nonce-based profile.
  pub struct AesSivCmac256NonceError;
  "AES-SIV-CMAC-256 nonce must not be empty"
}

/// Borrowed non-empty nonce for the AES-SIV-CMAC-256 RFC 5116 profile.
///
/// RFC 5297 permits any nonce length of at least one byte. The nonce is the final S2V
/// associated-data component immediately before the plaintext.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct AesSivCmac256Nonce<'a>(&'a [u8]);

impl<'a> AesSivCmac256Nonce<'a> {
  /// Borrow the nonce bytes.
  #[inline]
  #[must_use]
  pub const fn as_bytes(self) -> &'a [u8] {
    self.0
  }
}

impl<'a> TryFrom<&'a [u8]> for AesSivCmac256Nonce<'a> {
  type Error = AesSivCmac256NonceError;

  #[inline]
  fn try_from(bytes: &'a [u8]) -> Result<Self, Self::Error> {
    if bytes.is_empty() {
      Err(AesSivCmac256NonceError::new())
    } else {
      Ok(Self(bytes))
    }
  }
}

impl AsRef<[u8]> for AesSivCmac256Nonce<'_> {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.0
  }
}

impl fmt::Debug for AesSivCmac256Nonce<'_> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("AesSivCmac256Nonce(")?;
    crate::hex::fmt_hex_lower(self.0, f)?;
    f.write_str(")")
  }
}

/// AES-SIV-CMAC-256 nonce-based authenticated encryption (RFC 5297 section 6.1).
///
/// The 32-byte key is split into independent AES-128 CMAC/S2V and CTR keys. The public profile
/// accepts one RFC 5116 associated-data string and a distinct non-empty variable-length nonce.
/// Detached operations return or accept the 16-byte synthetic IV as a typed tag. Combined
/// operations use the RFC-defined `synthetic_iv || ciphertext` layout.
///
/// Authentication failure is opaque and clears the complete unauthenticated plaintext buffer
/// before returning. The context is intentionally neither `Clone` nor `Copy`.
///
/// # Security
///
/// SIV preserves authenticity under nonce reuse, while repeated key/nonce/AAD/plaintext tuples
/// reveal equality. Applications should still issue unique nonces. Constant-time claims remain
/// compiler-, target-, feature-, and release-evidence-bound; see `ct.toml`.
pub struct AesSivCmac256 {
  cmac_key: aes::Aes128EncKey,
  ctr_key: aes::Aes128EncKey,
  /// K1 and K2, for a complete and for a padded last block (NIST SP 800-38B section 6.1).
  subkeys: [[u8; BLOCK_SIZE]; 2],
  /// The CMAC of the zero block, which starts each S2V (RFC 5297 section 2.4).
  zero_mac: [u8; BLOCK_SIZE],
}

impl fmt::Debug for AesSivCmac256 {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("AesSivCmac256").finish_non_exhaustive()
  }
}

impl Drop for AesSivCmac256 {
  fn drop(&mut self) {
    ct::zeroize_no_fence(self.subkeys.as_flattened_mut());
    ct::zeroize_no_fence(&mut self.zero_mac);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl AesSivCmac256 {
  /// Key length in bytes.
  pub const KEY_SIZE: usize = KEY_SIZE;

  /// Minimum nonce length in bytes.
  pub const MIN_NONCE_SIZE: usize = 1;

  /// Synthetic-IV tag length in bytes.
  pub const TAG_SIZE: usize = TAG_SIZE;

  /// Construct an AES-SIV-CMAC-256 context.
  #[must_use]
  pub fn new(key: &AesSivCmac256Key) -> Self {
    let (cmac_key_bytes, ctr_key_bytes) = key
      .as_bytes()
      .split_first_chunk::<16>()
      .expect("AES-SIV-CMAC-256 key has two fixed 16-byte halves");
    let ctr_key_bytes = ctr_key_bytes
      .first_chunk::<16>()
      .expect("AES-SIV-CMAC-256 key has two fixed 16-byte halves");
    // The parts move into the result, and leave a copy below the scrub.
    scrubbed::<NEW_SCRUB_WORDS, _>(true, || {
      let mut cipher = Self {
        cmac_key: aes::Aes128EncKey::expand(cmac_key_bytes),
        ctr_key: aes::Aes128EncKey::expand(ctr_key_bytes),
        subkeys: [[0; BLOCK_SIZE]; 2],
        zero_mac: [0; BLOCK_SIZE],
      };
      cipher.init();
      cipher
    })
  }

  /// Compute the values that depend only on the CMAC key.
  #[inline]
  fn init(&mut self) {
    let _scrub = self.cmac_key.scrub();
    let constants = Constants {
      subkeys: &mut self.subkeys,
      zero_mac: &mut self.zero_mac,
    };
    aes::aes128_serial(&self.cmac_key, constants);
  }

  /// Rebuild a typed synthetic-IV tag from raw bytes.
  #[inline]
  pub fn tag_from_slice(bytes: &[u8]) -> Result<AesSivCmac256Tag, AeadBufferError> {
    if bytes.len() != TAG_SIZE {
      return Err(AeadBufferError::new());
    }
    let mut tag = [0u8; TAG_SIZE];
    tag.copy_from_slice(bytes);
    Ok(AesSivCmac256Tag::from_bytes(tag))
  }

  /// Encrypt `buffer` in place and return its detached synthetic-IV tag.
  #[must_use]
  pub fn seal_in_place(&self, nonce: AesSivCmac256Nonce<'_>, aad: &[u8], buffer: &mut [u8]) -> AesSivCmac256Tag {
    let _scrub = self.cmac_key.scrub();
    let tag = self.s2v(&[aad, nonce.as_bytes()], buffer);
    self.ctr_xor(&tag, buffer);
    AesSivCmac256Tag::from_bytes(tag)
  }

  /// Decrypt `buffer` in place and authenticate its detached synthetic-IV tag.
  ///
  /// On authentication failure the entire buffer is cleared before one opaque verification error
  /// is returned.
  pub fn open_in_place(
    &self,
    nonce: AesSivCmac256Nonce<'_>,
    aad: &[u8],
    buffer: &mut [u8],
    tag: &AesSivCmac256Tag,
  ) -> Result<(), OpenError> {
    let _scrub = self.cmac_key.scrub();
    self.ctr_xor(tag.as_bytes(), buffer);
    super::verify(&mut self.s2v(&[aad, nonce.as_bytes()], buffer), tag.as_bytes(), buffer)
  }

  /// Encrypt `plaintext` into `out` as `synthetic_iv || ciphertext`.
  ///
  /// `out` must be exactly 16 bytes longer than `plaintext`.
  pub fn seal(
    &self,
    nonce: AesSivCmac256Nonce<'_>,
    aad: &[u8],
    plaintext: &[u8],
    out: &mut [u8],
  ) -> Result<(), SealError> {
    let expected = plaintext.len().checked_add(TAG_SIZE).ok_or_else(SealError::too_large)?;
    if out.len() != expected {
      return Err(SealError::buffer());
    }

    let (tag_out, ciphertext) = out.split_at_mut(TAG_SIZE);
    ciphertext.copy_from_slice(plaintext);
    let tag = self.seal_in_place(nonce, aad, ciphertext);
    tag_out.copy_from_slice(tag.as_bytes());
    Ok(())
  }

  /// Decrypt RFC-layout `synthetic_iv || ciphertext` into `out`.
  ///
  /// `out` must be exactly 16 bytes shorter than `tag_and_ciphertext`. On authentication failure
  /// every byte of `out` is cleared before one opaque verification error is returned.
  pub fn open(
    &self,
    nonce: AesSivCmac256Nonce<'_>,
    aad: &[u8],
    tag_and_ciphertext: &[u8],
    out: &mut [u8],
  ) -> Result<(), OpenError> {
    if tag_and_ciphertext.len() < TAG_SIZE {
      return Err(OpenError::buffer());
    }
    let plaintext_len = tag_and_ciphertext.len().strict_sub(TAG_SIZE);
    if out.len() != plaintext_len {
      return Err(OpenError::buffer());
    }

    let (tag_bytes, ciphertext) = tag_and_ciphertext.split_at(TAG_SIZE);
    let mut raw_tag = [0u8; TAG_SIZE];
    raw_tag.copy_from_slice(tag_bytes);
    let tag = AesSivCmac256Tag::from_bytes(raw_tag);
    out.copy_from_slice(ciphertext);
    self.open_in_place(nonce, aad, out, &tag)
  }

  /// The synthetic IV of `components` and `plaintext` (RFC 5297 section 2.4).
  #[inline]
  fn s2v(&self, components: &[&[u8]], plaintext: &[u8]) -> [u8; BLOCK_SIZE] {
    aes::aes128_serial(
      &self.cmac_key,
      S2v {
        subkeys: &self.subkeys,
        zero_mac: &self.zero_mac,
        components,
        plaintext,
      },
    )
  }

  /// XOR the counter stream of `tag` into `data` (RFC 5297 section 2.5).
  #[inline]
  fn ctr_xor(&self, tag: &[u8; TAG_SIZE], data: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 16 * BLOCK_SIZE && crate::platform::caps().has(crate::platform::caps::x86::VAES_READY) {
      return self.ctr_xor_batches::<16>(tag, data);
    }
    self.ctr_xor_batches::<8>(tag, data);
  }

  /// [`Self::ctr_xor`] with `BATCH` blocks in each call of the cipher.
  ///
  /// Out of line, as a worker of the caller's scrub.
  #[inline(never)]
  fn ctr_xor_batches<const BATCH: usize>(&self, tag: &[u8; TAG_SIZE], data: &mut [u8]) {
    let mut initial = *tag;
    initial[8] &= 0x7f;
    initial[12] &= 0x7f;
    let mut counter = u128::from_be_bytes(initial);
    let mut keystream = [[0u8; BLOCK_SIZE]; BATCH];
    for chunk in data.chunks_mut(BATCH.strict_mul(BLOCK_SIZE)) {
      let blocks = &mut keystream[..chunk.len().div_ceil(BLOCK_SIZE)];
      for block in blocks.iter_mut() {
        *block = counter.to_be_bytes();
        counter = counter.wrapping_add(1);
      }
      self.ctr_key.encrypt_blocks_ecb(blocks);
      for (byte, mask) in chunk.iter_mut().zip(blocks.as_flattened()) {
        *byte ^= *mask;
      }
    }
    ct::zeroize(keystream.as_flattened_mut());
  }
}

/// The values that depend only on the CMAC key.
struct Constants<'a> {
  subkeys: &'a mut [[u8; BLOCK_SIZE]; 2],
  zero_mac: &'a mut [u8; BLOCK_SIZE],
}

impl aes::Aes128Serial for Constants<'_> {
  type Output = ();

  #[inline(always)]
  fn run(self, mut encrypt: impl FnMut([u8; BLOCK_SIZE], [u8; BLOCK_SIZE]) -> [u8; BLOCK_SIZE]) {
    const ZERO: [u8; BLOCK_SIZE] = [0; BLOCK_SIZE];
    let k1 = double(u128::from_be_bytes(encrypt(ZERO, ZERO)));
    *self.subkeys = [k1.to_be_bytes(), double(k1).to_be_bytes()];
    // The zero block is complete, so its CMAC input is K1.
    *self.zero_mac = encrypt(ZERO, k1.to_be_bytes());
  }
}

/// S2V over `components`, and then over `plaintext` as the last one.
struct S2v<'a> {
  subkeys: &'a [[u8; BLOCK_SIZE]; 2],
  zero_mac: &'a [u8; BLOCK_SIZE],
  components: &'a [&'a [u8]],
  plaintext: &'a [u8],
}

impl aes::Aes128Serial for S2v<'_> {
  type Output = [u8; BLOCK_SIZE];

  #[inline(always)]
  fn run(self, mut encrypt: impl FnMut([u8; BLOCK_SIZE], [u8; BLOCK_SIZE]) -> [u8; BLOCK_SIZE]) -> [u8; BLOCK_SIZE] {
    let mut d = u128::from_be_bytes(*self.zero_mac);
    for component in self.components {
      d = double(d) ^ u128::from_be_bytes(cmac(self.subkeys, component, 0, &mut encrypt));
    }
    if self.plaintext.len() >= BLOCK_SIZE {
      cmac(self.subkeys, self.plaintext, d, &mut encrypt)
    } else {
      let last = super::padded_block(self.plaintext) ^ padding(self.plaintext.len());
      encrypt((double(d) ^ last).to_be_bytes(), self.subkeys[0])
    }
  }
}

/// CMAC (NIST SP 800-38B section 6.2) of `message` after an XOR of `end` into its last 16 bytes. A
/// shorter message needs a zero `end`. `encrypt` encrypts the XOR of two blocks.
#[inline(always)]
fn cmac(
  subkeys: &[[u8; BLOCK_SIZE]; 2],
  message: &[u8],
  end: u128,
  encrypt: &mut impl FnMut([u8; BLOCK_SIZE], [u8; BLOCK_SIZE]) -> [u8; BLOCK_SIZE],
) -> [u8; BLOCK_SIZE] {
  // The last block has 1 to 16 bytes, or none for an empty message.
  let whole = message.len().saturating_sub(1).strict_div(BLOCK_SIZE);
  let (blocks, last) = message.split_at(whole.strict_mul(BLOCK_SIZE));
  let last_bits = u32::try_from(last.len().strict_mul(8)).expect("a block has at most 128 bits");

  let mut state = [0u8; BLOCK_SIZE];
  if let Some((before_last, blocks)) = blocks.as_chunks::<BLOCK_SIZE>().0.split_last() {
    for block in blocks {
      state = encrypt(state, *block);
    }
    let end = end.checked_shr(last_bits).unwrap_or(0);
    state = encrypt(state, (u128::from_be_bytes(*before_last) ^ end).to_be_bytes());
  }
  let end = end.checked_shl(128u32.strict_sub(last_bits)).unwrap_or(0);
  let (subkey, padding) = if last.len() == BLOCK_SIZE {
    (subkeys[0], 0)
  } else {
    (subkeys[1], padding(last.len()))
  };
  let input = super::padded_block(last) ^ padding ^ end ^ u128::from_be_bytes(subkey);
  encrypt(state, input.to_be_bytes())
}

/// The padding of a block after its first `len` bytes: a one bit and then zeros.
#[inline(always)]
const fn padding(len: usize) -> u128 {
  (1 << 127) >> len.strict_mul(8)
}

/// Multiplication by x in GF(2^128) (RFC 5297 section 2.3).
#[inline(always)]
const fn double(block: u128) -> u128 {
  (block << 1) ^ (0x87 & (block >> 127).wrapping_neg())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::aead::test_vectors::{hex_vec, hex16, hex32};

  fn context(key_hex: &str) -> AesSivCmac256 {
    AesSivCmac256::new(&AesSivCmac256Key::from_bytes(hex32(key_hex)))
  }

  #[test]
  fn rfc5297_appendix_a1_deterministic_construction() {
    let cipher = context("fffefdfcfbfaf9f8f7f6f5f4f3f2f1f0f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff");
    let aad = hex_vec("101112131415161718191a1b1c1d1e1f2021222324252627");
    let mut plaintext = hex_vec("112233445566778899aabbccddee");
    let expected = hex_vec("85632d07c6e8f37f950acd320a2ecc9340c02b9690c4dc04daef7f6afe5c");

    let tag = cipher.s2v(&[&aad], &plaintext);
    assert_eq!(tag, expected[..TAG_SIZE]);
    cipher.ctr_xor(&tag, &mut plaintext);
    assert_eq!(plaintext, expected[TAG_SIZE..]);
  }

  #[test]
  fn rfc5297_appendix_a2_nonce_based_construction() {
    let cipher = context("7f7e7d7c7b7a79787776757473727170404142434445464748494a4b4c4d4e4f");
    let aad1 = hex_vec("00112233445566778899aabbccddeeffdeaddadadeaddadaffeeddccbbaa99887766554433221100");
    let aad2 = hex_vec("102030405060708090a0");
    let nonce = hex_vec("09f911029d74e35bd84156c5635688c0");
    let mut plaintext =
      hex_vec("7468697320697320736f6d6520706c61696e7465787420746f20656e6372797074207573696e67205349562d414553");
    let expected = hex_vec(
      "7bdb6e3b432667eb06f4d14bff2fbd0fcb900f2fddbe404326601965c889bf17dba77ceb094fa663b7a3f748ba8af829ea64ad544a272e9c485b62a3fd5c0d",
    );

    let tag = cipher.s2v(&[&aad1, &aad2, &nonce], &plaintext);
    assert_eq!(tag, expected[..TAG_SIZE]);
    cipher.ctr_xor(&tag, &mut plaintext);
    assert_eq!(plaintext, expected[TAG_SIZE..]);
  }

  #[test]
  fn ctr_uses_full_big_endian_counter_and_clears_required_bits() {
    use ::aes::cipher::{Array, BlockCipherEncrypt as _, KeyInit as _};

    let key = hex32("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
    let cipher = AesSivCmac256::new(&AesSivCmac256Key::from_bytes(key));
    let tag = hex16("fffffffffffffffffffffffffffffffe");
    let mut actual = [0u8; 48];
    cipher.ctr_xor(&tag, &mut actual);

    let ctr_key: [u8; 16] = key[16..].try_into().expect("CTR key half has fixed length");
    let aes = ::aes::Aes128::new(&Array::from(ctr_key));
    let mut counter_bytes = tag;
    counter_bytes[8] &= 0x7f;
    counter_bytes[12] &= 0x7f;
    let counter = u128::from_be_bytes(counter_bytes);
    let mut expected = [0u8; 48];
    for (index, chunk) in expected.as_chunks_mut::<16>().0.iter_mut().enumerate() {
      let mut block = Array::from(counter.wrapping_add(index as u128).to_be_bytes());
      aes.encrypt_block(&mut block);
      chunk.copy_from_slice(&block);
    }
    assert_eq!(actual, expected);
  }
}

#[cfg(all(
  test,
  feature = "full",
  feature = "parallel",
  feature = "os-entropy",
  any(unix, windows),
  not(miri)
))]
pub(crate) mod ct_tests;
