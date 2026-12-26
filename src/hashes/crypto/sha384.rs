//! SHA-384 (FIPS 180-4).
//!
//! SHA-384 is identical to SHA-512 except for initial hash values (H0) and
//! output truncation (48 bytes / 6 words). The compression function is shared.

use self::kernels::Sha512KernelId;
use super::{Sha2Word, sha512::Sha512};
use crate::traits::Digest;

#[doc(hidden)]
pub(crate) mod dispatch;
#[cfg(test)]
pub(crate) mod kernel_test;
pub(crate) mod kernels;

const BLOCK_LEN: usize = 128;

// SHA-384 initial hash value (FIPS 180-4 SS5.3.4).
pub(crate) const H0: [u64; 8] = [
  0xcbbb_9d5d_c105_9ed8,
  0x629a_292a_367c_d507,
  0x9159_015a_3070_dd17,
  0x152f_ecd8_f70e_5939,
  0x6733_2667_ffc0_0b31,
  0x8eb4_4a87_6858_1511,
  0xdb0c_2e0d_64f9_8fa7,
  0x47b5_481d_befa_4fa4,
];

/// SHA-384 digest state.
///
/// Standardized in FIPS 180-4.
///
/// # Panics
///
/// [`Digest::update`] and its vectored variants panic before absorbing an
/// update that would make the cumulative input exceed the FIPS 180-4 maximum
/// of 2^125 − 1 bytes.
///
/// # Examples
///
/// ```
/// use rscrypto::{Digest, Sha384};
///
/// let mut hasher = Sha384::new();
/// hasher.update(b"abc");
///
/// assert_eq!(hasher.finalize(), Sha384::digest(b"abc"));
/// ```
#[derive(Clone)]
pub struct Sha384 {
  state: [u64; 8],
  block: [u8; BLOCK_LEN],
  block_len: usize,
  bytes_hashed: u128,
  compress_blocks: Sha512KernelId,
  // True also preserves an explicitly supplied compression backend.
  dispatch_initialized: bool,
}

impl Sha384 {
  /// Compute the digest of `data` in one shot.
  ///
  /// This selects the best available kernel for the current platform (cached after first use).
  #[inline]
  #[must_use]
  pub fn digest(data: &[u8]) -> [u8; 48] {
    dispatch::digest(data)
  }
}

impl core::fmt::Debug for Sha384 {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("Sha384").finish_non_exhaustive()
  }
}

impl Default for Sha384 {
  #[inline]
  fn default() -> Self {
    Self {
      state: H0,
      block: [0u8; BLOCK_LEN],
      block_len: 0,
      bytes_hashed: 0,
      compress_blocks: kernels::Sha384KernelId::Portable,
      dispatch_initialized: false,
    }
  }
}

impl Sha384 {
  #[inline]
  fn select_compress(&mut self) -> Sha512KernelId {
    if !self.dispatch_initialized {
      self.compress_blocks = dispatch::compress_dispatch();
      self.dispatch_initialized = true;
    }
    self.compress_blocks
  }

  super::sha512::impl_sha512_update!();

  #[cfg(feature = "hmac")]
  impl_sha2_secret!(Sha512, u64, u128, Sha512KernelId, 48, |state| state.compress_blocks);
}

impl Drop for Sha384 {
  fn drop(&mut self) {
    for word in self.state.iter_mut() {
      // SAFETY: word is a valid, aligned, dereferenceable pointer to initialized memory.
      unsafe { core::ptr::write_volatile(word, 0) };
    }
    crate::traits::ct::zeroize(&mut self.block);
    // SAFETY: field is a valid, aligned, dereferenceable pointer to initialized memory.
    unsafe { core::ptr::write_volatile(&raw mut self.bytes_hashed, 0) };
    // SAFETY: field is a valid, aligned, dereferenceable pointer to initialized memory.
    unsafe { core::ptr::write_volatile(&raw mut self.block_len, 0) };
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl Digest for Sha384 {
  const OUTPUT_SIZE: usize = 48;
  type Output = [u8; 48];

  #[inline]
  fn new() -> Self {
    Self::default()
  }

  #[inline]
  fn update(&mut self, data: &[u8]) {
    if data.is_empty() {
      return;
    }
    let compress = self.select_compress();
    self.update_with(data, compress);
  }

  #[inline]
  fn finalize(&self) -> Self::Output {
    let total_len = self.bytes_hashed.strict_add(self.block_len as u128);
    let state = Sha512::finalize_state_words(self.state, self.block, self.block_len, total_len, self.compress_blocks);

    let mut out = [0u8; 48];
    Sha2Word::write_digest(&state, &mut out);
    out
  }

  #[inline]
  fn reset(&mut self) {
    *self = Self::default();
  }

  #[inline]
  fn digest(data: &[u8]) -> Self::Output {
    dispatch::digest(data)
  }
}

impl_std_io_write_for_digest!(Sha384);
