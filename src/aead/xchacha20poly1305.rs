//! XChaCha20-Poly1305 public AEAD surface.

use core::{fmt, mem::DropGuard};

use super::{AeadBufferError, Nonce192, OpenError, SealError, poly1305, targets::AeadPrimitive};
use crate::traits::{
  Aead,
  aead::{DirectBuffers, DirectKernel},
  ct,
};
use crate::{backend::chacha20, secret::ZeroizingBytes};

const KEY_SIZE: usize = chacha20::KEY_SIZE;
const TAG_SIZE: usize = 16;
const NONCE_SIZE: usize = Nonce192::LENGTH;
const MAX_PLAINTEXT_LEN: u64 = (u32::MAX as u64) * (chacha20::BLOCK_SIZE as u64);

define_aead_key_type!(XChaCha20Poly1305Key, KEY_SIZE, "XChaCha20-Poly1305 secret key bytes.");

define_aead_tag_type!(
  XChaCha20Poly1305Tag,
  TAG_SIZE,
  "XChaCha20-Poly1305 authentication tag bytes."
);

/// Portable XChaCha20-Poly1305 AEAD.
///
/// With independent, uniformly random 192-bit nonces, the collision probability
/// after 2^64 messages under one key is less than 2^-65.
/// At 2^96 messages it is about 39%.
/// See the [XChaCha draft, section 2.1](https://datatracker.ietf.org/doc/html/draft-irtf-cfrg-xchacha-03#section-2.1).
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "os-entropy")]
/// # {
/// use rscrypto::{Aead, XChaCha20Poly1305, XChaCha20Poly1305Key};
///
/// let key = XChaCha20Poly1305Key::from_bytes([0x42; 32]);
/// let cipher = XChaCha20Poly1305::new(&key);
///
/// let mut buf = *b"hello";
/// let (nonce, tag) = cipher.seal_random_in_place(b"", &mut buf)?;
/// cipher.decrypt_in_place(&nonce, b"", &mut buf, &tag)?;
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
/// use rscrypto::{Aead, XChaCha20Poly1305, XChaCha20Poly1305Key, aead::OpenError};
///
/// let key = XChaCha20Poly1305Key::from_bytes([0x42; 32]);
/// let cipher = XChaCha20Poly1305::new(&key);
///
/// let mut sealed = [0u8; 5 + XChaCha20Poly1305::TAG_SIZE];
/// let nonce = cipher.seal_random(b"", b"hello", &mut sealed)?;
/// sealed[0] ^= 1;
///
/// let mut opened = [0u8; 5];
/// assert_eq!(
///   cipher.decrypt(&nonce, b"", &sealed, &mut opened),
///   Err(OpenError::verification())
/// );
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct XChaCha20Poly1305 {
  key: XChaCha20Poly1305Key,
}

impl fmt::Debug for XChaCha20Poly1305 {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("XChaCha20Poly1305").finish_non_exhaustive()
  }
}

impl XChaCha20Poly1305 {
  /// Key length in bytes.
  pub const KEY_SIZE: usize = KEY_SIZE;

  /// Nonce length in bytes.
  pub const NONCE_SIZE: usize = NONCE_SIZE;

  /// Tag length in bytes.
  pub const TAG_SIZE: usize = TAG_SIZE;

  /// Construct a new XChaCha20-Poly1305 instance from `key`.
  #[inline]
  #[must_use]
  pub fn new(key: &XChaCha20Poly1305Key) -> Self {
    <Self as Aead>::new(key)
  }

  /// Rebuild a typed tag from raw tag bytes.
  #[inline]
  pub fn tag_from_slice(bytes: &[u8]) -> Result<XChaCha20Poly1305Tag, AeadBufferError> {
    <Self as Aead>::tag_from_slice(bytes)
  }

  /// Decrypt `buffer` in place and verify the detached authentication tag.
  #[inline]
  pub fn decrypt_in_place(
    &self,
    nonce: &Nonce192,
    aad: &[u8],
    buffer: &mut [u8],
    tag: &XChaCha20Poly1305Tag,
  ) -> Result<(), OpenError> {
    <Self as Aead>::decrypt_in_place(self, nonce, aad, buffer, tag)
  }

  /// Decrypt a combined `ciphertext || tag` into `out`.
  #[inline]
  pub fn decrypt(
    &self,
    nonce: &Nonce192,
    aad: &[u8],
    ciphertext_and_tag: &[u8],
    out: &mut [u8],
  ) -> Result<(), OpenError> {
    <Self as Aead>::decrypt(self, nonce, aad, ciphertext_and_tag, out)
  }

  /// Write the HChaCha20 subkey into `subkey`, which the caller clears, and return the IETF nonce.
  fn derive_subkey_and_nonce(&self, nonce: &Nonce192, subkey: &mut [u8; KEY_SIZE]) -> [u8; chacha20::NONCE_SIZE] {
    let mut h_nonce = [0u8; chacha20::HCHACHA_NONCE_SIZE];
    h_nonce.copy_from_slice(&nonce.as_bytes()[..chacha20::HCHACHA_NONCE_SIZE]);

    chacha20::hchacha20(self.key.as_bytes(), &h_nonce, subkey);
    let mut ietf_nonce = [0u8; chacha20::NONCE_SIZE];
    ietf_nonce[4..].copy_from_slice(&nonce.as_bytes()[chacha20::HCHACHA_NONCE_SIZE..]);
    ietf_nonce
  }
}

struct DirectText<'a, 'input, 'out, const OPEN: bool> {
  key: &'a [u8; KEY_SIZE],
  nonce: &'a [u8; chacha20::NONCE_SIZE],
  buffers: DirectBuffers<'input, 'out>,
}

impl<const OPEN: bool> poly1305::WithAeadMac for DirectText<'_, '_, '_, OPEN> {
  type Output = XChaCha20Poly1305Tag;

  fn run<K: poly1305::AeadKernel>(self, mut mac: poly1305::AeadMac<'_, K>) -> Self::Output {
    // Eight blocks fill the AVX2 kernel and two four-block NEON groups.
    const BLOCKS: usize = 8;
    const BYTES: usize = BLOCKS * chacha20::BLOCK_SIZE;
    let kernel = chacha20::Kernel::current();
    let (input, out, first_counter) = (self.buffers.input, self.buffers.out, 1u32);
    #[cfg(target_arch = "aarch64")]
    let (input, out, first_counter) = if kernel == chacha20::Kernel::Aarch64Neon && input.len() >= BYTES {
      let (full_input, tail_input) = input.as_chunks::<BYTES>();
      let (full_out, tail_out) = out.as_chunks_mut::<BYTES>();
      // SAFETY: current() selected NEON. Preflight covers every counter of these paired batches.
      let next = unsafe {
        chacha20::xor_direct_batches::<OPEN>(self.key, self.nonce, full_input, full_out, |ct| mac.update(ct))
      };
      (tail_input, tail_out, next)
    } else {
      (input, out, first_counter)
    };
    if input.is_empty() {
      return XChaCha20Poly1305Tag::from_bytes(mac.finish());
    }
    let mut scratch = ZeroizingBytes::<BYTES>::zeroed();
    for (batch, (input, output)) in input.chunks(BYTES).zip(out.chunks_mut(BYTES)).enumerate() {
      let delta = u32::try_from(batch.strict_mul(BLOCKS)).expect("validated XChaCha20 block counter");
      let counter = first_counter.strict_add(delta);
      let text = &mut scratch.as_mut_array()[..input.len()];
      text.fill(0);
      // SAFETY: current() established CPU support. Public preflight bounds the last block
      // of the complete payload by u32::MAX, including this batch and a partial tail.
      unsafe { kernel.xor_keystream(self.key, counter, self.nonce, text) };
      for ((&source, byte), dest) in input.iter().zip(text.iter_mut()).zip(output) {
        let transformed = source ^ *byte;
        dest.write(transformed);
        *byte = if OPEN { source } else { transformed };
      }
      // Only ciphertext enters Poly1305. Every nonfinal batch contains whole MAC blocks.
      mac.update(text);
    }
    XChaCha20Poly1305Tag::from_bytes(mac.finish())
  }
}

// SAFETY: equal-length chunks cover both spans. Each iteration initializes one output byte,
// and no path deinitializes storage.
unsafe impl DirectKernel for XChaCha20Poly1305 {
  fn valid_direct_lengths(aad_len: usize, text_len: usize) -> bool {
    super::try_length_as_u64(aad_len).is_ok() && super::try_bounded_length_as_u64(text_len, MAX_PLAINTEXT_LEN).is_ok()
  }

  fn direct_tags_equal(computed: &Self::Tag, supplied: &Self::Tag) -> ct::CtDecision {
    computed.ct_eq(supplied)
  }

  fn transform_direct<const OPEN: bool>(
    &self,
    nonce: &Nonce192,
    aad: &[u8],
    buffers: DirectBuffers<'_, '_>,
  ) -> Self::Tag {
    let mut subkey = ZeroizingBytes::<KEY_SIZE>::zeroed();
    let ietf_nonce = self.derive_subkey_and_nonce(nonce, subkey.as_mut_array());
    let mut poly_key = chacha20::poly1305_key_gen(subkey.as_array(), &ietf_nonce);
    let poly_key = DropGuard::new(&mut poly_key, |key| ct::zeroize(key));
    poly1305::with_aead_mac(
      AeadPrimitive::XChaCha20Poly1305,
      &poly_key,
      aad,
      buffers.input.len(),
      DirectText::<OPEN> {
        key: subkey.as_array(),
        nonce: &ietf_nonce,
        buffers,
      },
    )
  }
}

impl crate::traits::RandomNonceAead for XChaCha20Poly1305 {}

impl Aead for XChaCha20Poly1305 {
  const KEY_SIZE: usize = KEY_SIZE;
  const NONCE_SIZE: usize = NONCE_SIZE;
  const TAG_SIZE: usize = TAG_SIZE;

  type Key = XChaCha20Poly1305Key;
  type Nonce = Nonce192;
  type Tag = XChaCha20Poly1305Tag;

  fn new(key: &Self::Key) -> Self {
    Self {
      key: key.duplicate_secret(),
    }
  }

  fn tag_from_slice(bytes: &[u8]) -> Result<Self::Tag, AeadBufferError> {
    if bytes.len() != TAG_SIZE {
      return Err(AeadBufferError::new());
    }

    let mut tag = [0u8; TAG_SIZE];
    tag.copy_from_slice(bytes);
    Ok(XChaCha20Poly1305Tag::from_bytes(tag))
  }

  fn __encrypt_in_place_with_nonce(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffer: &mut [u8],
    _token: crate::traits::aead::SealToken,
  ) -> Result<Self::Tag, SealError> {
    super::seal_bounded_length_as_u64(buffer.len(), MAX_PLAINTEXT_LEN)?;

    let mut subkey = [0u8; KEY_SIZE];
    let ietf_nonce = self.derive_subkey_and_nonce(nonce, &mut subkey);
    // Every exit clears the subkey, the error exit included.
    let sealed = chacha20::xor_keystream(&subkey, 1, &ietf_nonce, buffer).map(|()| {
      let mut poly_key = chacha20::poly1305_key_gen(&subkey, &ietf_nonce);
      let tag = poly1305::authenticate_aead(AeadPrimitive::XChaCha20Poly1305, aad, buffer, &poly_key);
      ct::zeroize(&mut poly_key);
      XChaCha20Poly1305Tag::from_bytes(tag)
    });
    ct::zeroize(&mut subkey);
    sealed.map_err(|_| SealError::too_large())
  }

  fn decrypt_in_place(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffer: &mut [u8],
    tag: &Self::Tag,
  ) -> Result<(), OpenError> {
    super::open_bounded_length_as_u64(buffer.len(), MAX_PLAINTEXT_LEN)?;

    // Derive subkey once and reuse for both tag verification and decryption.
    let mut subkey = [0u8; KEY_SIZE];
    let ietf_nonce = self.derive_subkey_and_nonce(nonce, &mut subkey);
    let mut poly_key = chacha20::poly1305_key_gen(&subkey, &ietf_nonce);
    let expected = poly1305::authenticate_aead(AeadPrimitive::XChaCha20Poly1305, aad, buffer, &poly_key);
    ct::zeroize(&mut poly_key);

    if !ct::fixed_eq(&expected, tag.as_bytes()).declassify() {
      ct::zeroize(buffer);
      ct::zeroize(&mut subkey);
      return Err(OpenError::verification());
    }

    let opened = chacha20::xor_keystream(&subkey, 1, &ietf_nonce, buffer);
    ct::zeroize(&mut subkey);
    opened.map_err(|_| OpenError::too_large())
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::aead::expert::AeadWithNonce;

  #[test]
  fn wrong_nonce_rejected() {
    let key = XChaCha20Poly1305Key::from_bytes([0x42u8; 32]);
    let nonce = Nonce192::from_bytes([0x07u8; 24]);
    let cipher = XChaCha20Poly1305::new(&key);

    let mut buf = *b"nonce test";
    let tag = cipher
      .encrypt_in_place(&nonce, b"aad", &mut buf)
      .expect("XChaCha20-Poly1305 test setup encryption must succeed");

    let wrong_nonce = Nonce192::from_bytes([0x08u8; 24]);
    assert_eq!(
      cipher.decrypt_in_place(&wrong_nonce, b"aad", &mut buf, &tag),
      Err(OpenError::verification())
    );
  }

  #[test]
  fn buffer_zeroed_on_auth_failure() {
    let key = XChaCha20Poly1305Key::from_bytes([0x42u8; 32]);
    let nonce = Nonce192::from_bytes([0x07u8; 24]);
    let cipher = XChaCha20Poly1305::new(&key);

    let mut buf = *b"zero me on failure";
    let tag = cipher
      .encrypt_in_place(&nonce, b"aad", &mut buf)
      .expect("XChaCha20-Poly1305 test setup encryption must succeed");

    let mut bad_tag = tag.to_bytes();
    bad_tag[0] ^= 0xFF;
    let bad_tag = XChaCha20Poly1305Tag::from_bytes(bad_tag);

    assert_eq!(
      cipher.decrypt_in_place(&nonce, b"aad", &mut buf, &bad_tag),
      Err(OpenError::verification())
    );
    assert!(buf.iter().all(|&b| b == 0), "buffer not zeroed on auth failure");
  }

  #[test]
  fn wrong_aad_rejected() {
    let key = XChaCha20Poly1305Key::from_bytes([0x42u8; 32]);
    let nonce = Nonce192::from_bytes([0x07u8; 24]);
    let cipher = XChaCha20Poly1305::new(&key);

    let mut buf = *b"aad test";
    let tag = cipher
      .encrypt_in_place(&nonce, b"correct", &mut buf)
      .expect("XChaCha20-Poly1305 test setup encryption must succeed");

    assert_eq!(
      cipher.decrypt_in_place(&nonce, b"wrong", &mut buf, &tag),
      Err(OpenError::verification())
    );
  }
}
