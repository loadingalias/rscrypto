//! HKDF-SHA2 family (RFC 5869).

use core::fmt;

use super::hmac::{HmacSha256, HmacSha384, HmacSha512, hmac_states};
use crate::{
  hashes::crypto::{
    Sha256, Sha384, Sha512,
    sha256::{H0 as SHA256_H0, dispatch as sha256_dispatch, kernels::Sha256KernelId},
    sha384::{H0 as SHA384_H0, dispatch as sha384_dispatch, kernels::Sha384KernelId},
    sha512::{H0 as SHA512_H0, dispatch as sha512_dispatch, kernels::Sha512KernelId},
  },
  secret::ZeroizingBytes,
  traits::ct,
};

const SHA256_OUTPUT_SIZE: usize = 32;
const SHA256_MAX_OUTPUT_SIZE: usize = 255 * SHA256_OUTPUT_SIZE;
const SHA384_OUTPUT_SIZE: usize = 48;
const SHA384_MAX_OUTPUT_SIZE: usize = 255 * SHA384_OUTPUT_SIZE;
const SHA512_OUTPUT_SIZE: usize = 64;
const SHA512_MAX_OUTPUT_SIZE: usize = 255 * SHA512_OUTPUT_SIZE;

/// Implement the parts that HKDF shares over the SHA-2 hashes.
///
/// Callers of the functions that take a kernel scrub what that kernel left on the stack.
macro_rules! impl_hkdf {
  ($hkdf:ident, $hash:ident, $hmac:ident, $kernel:ty, $h0:ident, $output_size:ident) => {
    impl $hkdf {
      /// An all-zero state that hashes with `kernel`. Its user fills it in place.
      #[inline(always)]
      fn zeroed(kernel: $kernel) -> Self {
        Self {
          prk: [0; $output_size],
          inner_init: [0; 8],
          outer_init: [0; 8],
          compress: kernel,
        }
      }

      /// Extract from the concatenation of `input_key_material` with `kernel`.
      ///
      /// HMAC pads a short key with zero bytes, so an empty salt is the all-zero salt of RFC 5869.
      #[inline(always)]
      fn extract_with(kernel: $kernel, salt: &[u8], input_key_material: &[&[u8]]) -> Self {
        let mut hkdf = Self::zeroed(kernel);
        $hmac::mac_with_kernel(kernel, salt, input_key_material, &mut hkdf.prk);
        hkdf.schedule_prk();
        hkdf.duplicate()
      }

      /// Run the HMAC key schedule of the stored pseudorandom key in place.
      #[inline(always)]
      fn schedule_prk(&mut self) {
        let kernel = self.compress;
        let mut block = [0u8; $hmac::BLOCK_SIZE];
        block[..$output_size].copy_from_slice(&self.prk);
        let compress = |state: &mut _, blocks: &[u8]| kernel.call(state, blocks);
        hmac_states(&mut block, $h0, compress, &mut self.inner_init, &mut self.outer_init);
        kernel.scrub();
      }

      /// Copy the state to the caller's memory.
      ///
      /// A constructor ends with this call, and its local state then clears itself. A returned local
      /// state would leave its moved-from copy on the stack.
      #[inline(always)]
      fn duplicate(&self) -> Self {
        Self {
          prk: self.prk,
          inner_init: self.inner_init,
          outer_init: self.outer_init,
          compress: self.compress,
        }
      }

      /// Expand into `okm`, which is not longer than 255 digests.
      fn expand_blocks(&self, info: &[&[u8]], okm: &mut [u8]) {
        let mut mac = $hash::after_pad(self.compress, &self.inner_init);
        for (number, start) in (1u8..=u8::MAX).zip((0..okm.len()).step_by($output_size)) {
          let (done, rest) = okm.split_at_mut(start);
          if let Some(previous) = done.last_chunk::<$output_size>() {
            mac.restart(&self.inner_init);
            mac.absorb(previous);
          }
          for part in info {
            mac.absorb(part);
          }
          mac.absorb(&[number]);
          if let Some(block) = rest.first_chunk_mut::<$output_size>() {
            mac.finish_hmac(&self.outer_init, block);
          } else {
            let mut block = [0u8; $output_size];
            mac.finish_hmac(&self.outer_init, &mut block);
            rest.copy_from_slice(&block[..rest.len()]);
            ct::zeroize(&mut block);
          }
        }
        mac.scrub();
      }
    }

    impl fmt::Debug for $hkdf {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(stringify!($hkdf)).finish_non_exhaustive()
      }
    }

    impl Drop for $hkdf {
      fn drop(&mut self) {
        ct::zeroize_no_fence(&mut self.prk);
        ct::zeroize_words_no_fence(&mut self.inner_init);
        ct::zeroize_words(&mut self.outer_init);
      }
    }
  };
}

impl_hkdf!(
  HkdfSha256,
  Sha256,
  HmacSha256,
  Sha256KernelId,
  SHA256_H0,
  SHA256_OUTPUT_SIZE
);
impl_hkdf!(
  HkdfSha384,
  Sha384,
  HmacSha384,
  Sha384KernelId,
  SHA384_H0,
  SHA384_OUTPUT_SIZE
);
impl_hkdf!(
  HkdfSha512,
  Sha512,
  HmacSha512,
  Sha512KernelId,
  SHA512_H0,
  SHA512_OUTPUT_SIZE
);

define_unit_error! {
  /// HKDF requested more output than RFC 5869 allows for a single expansion.
  pub struct HkdfOutputLengthError;
  "requested HKDF output exceeds the algorithm maximum"
}

/// HKDF-SHA256 pseudorandom key state.
///
/// `new()` and `extract()` perform HKDF-Extract and store the pseudorandom key
/// for later `expand()` calls.
///
/// # Examples
///
/// ```rust
/// use rscrypto::HkdfSha256;
///
/// let hkdf = HkdfSha256::new(b"salt", b"input key material");
///
/// let mut okm = [0u8; 42];
/// hkdf.expand(b"context", &mut okm)?;
///
/// let oneshot = HkdfSha256::derive_array::<42>(b"salt", b"input key material", b"context")?;
/// assert_eq!(okm, oneshot);
/// # Ok::<(), rscrypto::auth::HkdfOutputLengthError>(())
/// ```
pub struct HkdfSha256 {
  prk: [u8; SHA256_OUTPUT_SIZE],
  inner_init: [u32; 8],
  outer_init: [u32; 8],
  compress: Sha256KernelId,
}

impl HkdfSha256 {
  /// HKDF-SHA256 pseudorandom key size in bytes.
  pub const OUTPUT_SIZE: usize = SHA256_OUTPUT_SIZE;

  /// Maximum RFC 5869 expand output size in bytes.
  pub const MAX_OUTPUT_SIZE: usize = SHA256_MAX_OUTPUT_SIZE;

  /// Perform HKDF-Extract with `salt` and `input_key_material`.
  #[inline]
  #[must_use]
  pub fn new(salt: &[u8], input_key_material: &[u8]) -> Self {
    Self::extract(salt, input_key_material)
  }

  /// Perform HKDF-Extract with `salt` and `input_key_material`.
  #[must_use]
  pub fn extract(salt: &[u8], input_key_material: &[u8]) -> Self {
    Self::extract_with(sha256_dispatch::compress_dispatch(), salt, &[input_key_material])
  }

  /// HKDF-Extract over the concatenation of `input_key_material`, without
  /// building that concatenation. HPKE labels its key material this way.
  #[cfg(all(
    feature = "hpke",
    any(
      all(feature = "x25519", feature = "aes-gcm"),
      all(feature = "x-wing", feature = "chacha20poly1305")
    )
  ))]
  pub(crate) fn extract_vectored(salt: &[u8], input_key_material: &[&[u8]]) -> Self {
    Self::extract_with(sha256_dispatch::compress_dispatch(), salt, input_key_material)
  }

  /// Build the expansion state from an existing pseudorandom key.
  ///
  /// `prk` must already be pseudorandom: an HKDF-Extract output or an earlier
  /// HKDF-Expand block, such as a TLS 1.3 secret. Pass raw input key material
  /// to [`new`](Self::new) instead. The state copies `prk`; the caller keeps
  /// responsibility for clearing its own copy.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use rscrypto::HkdfSha256;
  ///
  /// let extracted = HkdfSha256::new(b"salt", b"input key material");
  /// let imported = HkdfSha256::from_prk(extracted.prk());
  ///
  /// assert_eq!(
  ///   imported.expand_array::<32>(b"context")?,
  ///   extracted.expand_array::<32>(b"context")?
  /// );
  /// # Ok::<(), rscrypto::auth::HkdfOutputLengthError>(())
  /// ```
  #[must_use]
  pub fn from_prk(prk: &[u8; SHA256_OUTPUT_SIZE]) -> Self {
    let mut hkdf = Self::zeroed(sha256_dispatch::compress_dispatch());
    hkdf.prk = *prk;
    hkdf.schedule_prk();
    hkdf.duplicate()
  }

  /// An all-zero state that [`Self::set_prk`] fills in place before any use.
  #[cfg(all(
    feature = "hpke",
    any(
      all(feature = "x25519", feature = "aes-gcm"),
      all(feature = "x-wing", feature = "chacha20poly1305")
    )
  ))]
  pub(crate) fn unkeyed() -> Self {
    Self::zeroed(sha256_dispatch::compress_dispatch())
  }

  /// Replace the pseudorandom key and its HMAC states in place, so that no
  /// moved-from copy of the state remains.
  #[cfg(all(
    feature = "hpke",
    any(
      all(feature = "x25519", feature = "aes-gcm"),
      all(feature = "x-wing", feature = "chacha20poly1305")
    )
  ))]
  pub(crate) fn set_prk(&mut self, prk: &[u8; SHA256_OUTPUT_SIZE]) {
    self.prk = *prk;
    self.schedule_prk();
  }

  /// Expand the stored pseudorandom key into `okm`.
  #[inline]
  pub fn expand(&self, info: &[u8], okm: &mut [u8]) -> Result<(), HkdfOutputLengthError> {
    self.expand_vectored(core::slice::from_ref(&info), okm)
  }

  /// Expand the stored pseudorandom key into `okm`, with `info` given in parts.
  ///
  /// The output equals [`expand`](Self::expand) over the concatenation of the
  /// parts, without building that concatenation. A TLS 1.3 `HkdfLabel` is one
  /// such `info`.
  ///
  /// # Errors
  ///
  /// Returns [`HkdfOutputLengthError`] without writing `okm` when `okm` is
  /// longer than [`MAX_OUTPUT_SIZE`](Self::MAX_OUTPUT_SIZE).
  ///
  /// # Examples
  ///
  /// ```rust
  /// use rscrypto::HkdfSha256;
  ///
  /// let hkdf = HkdfSha256::new(b"salt", b"input key material");
  ///
  /// let mut okm = [0u8; 32];
  /// hkdf.expand_vectored(&[b"con", b"", b"text"], &mut okm)?;
  /// assert_eq!(okm, hkdf.expand_array::<32>(b"context")?);
  /// # Ok::<(), rscrypto::auth::HkdfOutputLengthError>(())
  /// ```
  #[inline]
  pub fn expand_vectored(&self, info: &[&[u8]], okm: &mut [u8]) -> Result<(), HkdfOutputLengthError> {
    if okm.len() > SHA256_MAX_OUTPUT_SIZE {
      return Err(HkdfOutputLengthError::new());
    }
    self.expand_blocks(info, okm);
    Ok(())
  }

  /// Expand into a fixed-size array.
  pub fn expand_array<const N: usize>(&self, info: &[u8]) -> Result<[u8; N], HkdfOutputLengthError> {
    let mut out = ZeroizingBytes::<N>::zeroed();
    self.expand(info, out.as_mut_array())?;
    Ok(*out.as_array())
  }

  /// Perform HKDF-Extract and HKDF-Expand in one shot.
  #[inline]
  pub fn derive(
    salt: &[u8],
    input_key_material: &[u8],
    info: &[u8],
    okm: &mut [u8],
  ) -> Result<(), HkdfOutputLengthError> {
    Self::new(salt, input_key_material).expand(info, okm)
  }

  /// Perform HKDF-Extract and HKDF-Expand into a fixed-size array.
  #[inline]
  pub fn derive_array<const N: usize>(
    salt: &[u8],
    input_key_material: &[u8],
    info: &[u8],
  ) -> Result<[u8; N], HkdfOutputLengthError> {
    Self::new(salt, input_key_material).expand_array(info)
  }

  /// Return the extracted pseudorandom key bytes.
  #[inline]
  #[must_use]
  pub fn prk(&self) -> &[u8; SHA256_OUTPUT_SIZE] {
    &self.prk
  }
}

/// HKDF-SHA384 pseudorandom key state.
///
/// `new()` and `extract()` perform HKDF-Extract and store the pseudorandom key
/// for later `expand()` calls.
///
/// # Examples
///
/// ```rust
/// use rscrypto::HkdfSha384;
///
/// let hkdf = HkdfSha384::new(b"salt", b"input key material");
///
/// let mut okm = [0u8; 48];
/// hkdf.expand(b"context", &mut okm)?;
///
/// let oneshot = HkdfSha384::derive_array::<48>(b"salt", b"input key material", b"context")?;
/// assert_eq!(okm, oneshot);
/// # Ok::<(), rscrypto::auth::HkdfOutputLengthError>(())
/// ```
pub struct HkdfSha384 {
  prk: [u8; SHA384_OUTPUT_SIZE],
  inner_init: [u64; 8],
  outer_init: [u64; 8],
  compress: Sha384KernelId,
}

impl HkdfSha384 {
  /// HKDF-SHA384 pseudorandom key size in bytes.
  pub const OUTPUT_SIZE: usize = SHA384_OUTPUT_SIZE;

  /// Maximum RFC 5869 expand output size in bytes.
  pub const MAX_OUTPUT_SIZE: usize = SHA384_MAX_OUTPUT_SIZE;

  /// Perform HKDF-Extract with `salt` and `input_key_material`.
  #[inline]
  #[must_use]
  pub fn new(salt: &[u8], input_key_material: &[u8]) -> Self {
    Self::extract(salt, input_key_material)
  }

  /// Perform HKDF-Extract with `salt` and `input_key_material`.
  #[must_use]
  pub fn extract(salt: &[u8], input_key_material: &[u8]) -> Self {
    Self::extract_with(sha384_dispatch::compress_dispatch(), salt, &[input_key_material])
  }

  /// Build the expansion state from an existing pseudorandom key.
  ///
  /// `prk` must already be pseudorandom: an HKDF-Extract output or an earlier
  /// HKDF-Expand block, such as a TLS 1.3 secret. Pass raw input key material
  /// to [`new`](Self::new) instead. The state copies `prk`; the caller keeps
  /// responsibility for clearing its own copy.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use rscrypto::HkdfSha384;
  ///
  /// let extracted = HkdfSha384::new(b"salt", b"input key material");
  /// let imported = HkdfSha384::from_prk(extracted.prk());
  ///
  /// assert_eq!(
  ///   imported.expand_array::<48>(b"context")?,
  ///   extracted.expand_array::<48>(b"context")?
  /// );
  /// # Ok::<(), rscrypto::auth::HkdfOutputLengthError>(())
  /// ```
  #[must_use]
  pub fn from_prk(prk: &[u8; SHA384_OUTPUT_SIZE]) -> Self {
    let mut hkdf = Self::zeroed(sha384_dispatch::compress_dispatch());
    hkdf.prk = *prk;
    hkdf.schedule_prk();
    hkdf.duplicate()
  }

  /// Expand the stored pseudorandom key into `okm`.
  #[inline]
  pub fn expand(&self, info: &[u8], okm: &mut [u8]) -> Result<(), HkdfOutputLengthError> {
    self.expand_vectored(core::slice::from_ref(&info), okm)
  }

  /// Expand the stored pseudorandom key into `okm`, with `info` given in parts.
  ///
  /// The output equals [`expand`](Self::expand) over the concatenation of the
  /// parts, without building that concatenation. A TLS 1.3 `HkdfLabel` is one
  /// such `info`.
  ///
  /// # Errors
  ///
  /// Returns [`HkdfOutputLengthError`] without writing `okm` when `okm` is
  /// longer than [`MAX_OUTPUT_SIZE`](Self::MAX_OUTPUT_SIZE).
  ///
  /// # Examples
  ///
  /// ```rust
  /// use rscrypto::HkdfSha384;
  ///
  /// let hkdf = HkdfSha384::new(b"salt", b"input key material");
  ///
  /// let mut okm = [0u8; 48];
  /// hkdf.expand_vectored(&[b"con", b"", b"text"], &mut okm)?;
  /// assert_eq!(okm, hkdf.expand_array::<48>(b"context")?);
  /// # Ok::<(), rscrypto::auth::HkdfOutputLengthError>(())
  /// ```
  #[inline]
  pub fn expand_vectored(&self, info: &[&[u8]], okm: &mut [u8]) -> Result<(), HkdfOutputLengthError> {
    if okm.len() > SHA384_MAX_OUTPUT_SIZE {
      return Err(HkdfOutputLengthError::new());
    }
    self.expand_blocks(info, okm);
    Ok(())
  }

  /// Expand into a fixed-size array.
  pub fn expand_array<const N: usize>(&self, info: &[u8]) -> Result<[u8; N], HkdfOutputLengthError> {
    let mut out = ZeroizingBytes::<N>::zeroed();
    self.expand(info, out.as_mut_array())?;
    Ok(*out.as_array())
  }

  /// Perform HKDF-Extract and HKDF-Expand in one shot.
  #[inline]
  pub fn derive(
    salt: &[u8],
    input_key_material: &[u8],
    info: &[u8],
    okm: &mut [u8],
  ) -> Result<(), HkdfOutputLengthError> {
    Self::new(salt, input_key_material).expand(info, okm)
  }

  /// Perform HKDF-Extract and HKDF-Expand into a fixed-size array.
  #[inline]
  pub fn derive_array<const N: usize>(
    salt: &[u8],
    input_key_material: &[u8],
    info: &[u8],
  ) -> Result<[u8; N], HkdfOutputLengthError> {
    Self::new(salt, input_key_material).expand_array(info)
  }

  /// Return the extracted pseudorandom key bytes.
  #[inline]
  #[must_use]
  pub fn prk(&self) -> &[u8; SHA384_OUTPUT_SIZE] {
    &self.prk
  }
}

/// HKDF-SHA512 pseudorandom key state.
///
/// `new()` and `extract()` perform HKDF-Extract and store the pseudorandom key
/// for later `expand()` calls.
pub struct HkdfSha512 {
  prk: [u8; SHA512_OUTPUT_SIZE],
  inner_init: [u64; 8],
  outer_init: [u64; 8],
  compress: Sha512KernelId,
}

impl HkdfSha512 {
  /// HKDF-SHA512 pseudorandom key size in bytes.
  pub const OUTPUT_SIZE: usize = SHA512_OUTPUT_SIZE;

  /// Maximum RFC 5869 expand output size in bytes.
  pub const MAX_OUTPUT_SIZE: usize = SHA512_MAX_OUTPUT_SIZE;

  /// Perform HKDF-Extract with `salt` and `input_key_material`.
  #[inline]
  #[must_use]
  pub fn new(salt: &[u8], input_key_material: &[u8]) -> Self {
    Self::extract(salt, input_key_material)
  }

  /// Perform HKDF-Extract with `salt` and `input_key_material`.
  #[must_use]
  pub fn extract(salt: &[u8], input_key_material: &[u8]) -> Self {
    Self::extract_with(sha512_dispatch::compress_dispatch(), salt, &[input_key_material])
  }

  /// Expand the stored pseudorandom key into `okm`.
  #[inline]
  pub fn expand(&self, info: &[u8], okm: &mut [u8]) -> Result<(), HkdfOutputLengthError> {
    if okm.len() > SHA512_MAX_OUTPUT_SIZE {
      return Err(HkdfOutputLengthError::new());
    }
    self.expand_blocks(&[info], okm);
    Ok(())
  }

  /// Expand into a fixed-size array.
  pub fn expand_array<const N: usize>(&self, info: &[u8]) -> Result<[u8; N], HkdfOutputLengthError> {
    let mut out = ZeroizingBytes::<N>::zeroed();
    self.expand(info, out.as_mut_array())?;
    Ok(*out.as_array())
  }

  /// Perform HKDF-Extract and HKDF-Expand in one shot.
  #[inline]
  pub fn derive(
    salt: &[u8],
    input_key_material: &[u8],
    info: &[u8],
    okm: &mut [u8],
  ) -> Result<(), HkdfOutputLengthError> {
    Self::new(salt, input_key_material).expand(info, okm)
  }

  /// Perform HKDF-Extract and HKDF-Expand into a fixed-size array.
  #[inline]
  pub fn derive_array<const N: usize>(
    salt: &[u8],
    input_key_material: &[u8],
    info: &[u8],
  ) -> Result<[u8; N], HkdfOutputLengthError> {
    Self::new(salt, input_key_material).expand_array(info)
  }

  /// Return the extracted pseudorandom key bytes.
  #[inline]
  #[must_use]
  pub fn prk(&self) -> &[u8; SHA512_OUTPUT_SIZE] {
    &self.prk
  }
}

#[cfg(test)]
mod tests {
  use alloc::{vec, vec::Vec};

  use hkdf::Hkdf as RustCryptoHkdf;

  use super::*;
  use crate::hashes::crypto::{
    sha256::{kernel_test::ALL as SHA256_KERNELS, kernels::required_caps as sha256_required_caps},
    sha512::{kernel_test::ALL as SHA512_KERNELS, kernels::required_caps as sha512_required_caps},
  };

  fn pattern(len: usize, mul: u8, add: u8) -> Vec<u8> {
    (0..len)
      .map(|i| {
        i.to_le_bytes()[0]
          .wrapping_mul(mul)
          .wrapping_add((i >> 2).to_le_bytes()[0].wrapping_add(add))
      })
      .collect()
  }

  /// Check each available kernel against RustCrypto. The info lengths surround each padding edge of
  /// two blocks, with and without a previous output block. The key material and the info come in
  /// parts, which must hash like their concatenation.
  macro_rules! kernel_test {
    ($name:ident, $hkdf:ident, $hmac:ident, $oracle:ty, $kernels:ident, $required_caps:ident) => {
      #[test]
      fn $name() {
        let caps = crate::platform::caps();
        for &kernel in $kernels
          .iter()
          .filter(|&&kernel| caps.has($required_caps(kernel)))
        {
          for (salt_len, ikm_len) in [(0, 0), (13, 22), ($hmac::BLOCK_SIZE + 1, 300)] {
            let salt = pattern(salt_len, 11, 3);
            let ikm = pattern(ikm_len, 17, 7);
            let (head, tail) = ikm.split_at(ikm_len / 3);
            let hkdf = $hkdf::extract_with(kernel, &salt, &[head, &[], tail]);
            let (prk, oracle) = RustCryptoHkdf::<$oracle>::extract(Some(&salt), &ikm);
            assert_eq!(
              hkdf.prk()[..],
              prk[..],
              "prk {kernel:?} salt={salt_len} ikm={ikm_len}"
            );

            let info_lens = if salt_len == 0 {
              0..=2 * $hmac::BLOCK_SIZE + 3
            } else {
              10..=10
            };
            for info_len in info_lens {
              let info = pattern(info_len, 29, 13);
              let mut expected = vec![0u8; 2 * $hkdf::OUTPUT_SIZE + 1];
              oracle
                .expand(&info, &mut expected)
                .expect("test output length should be within the HKDF limit");
              let (head, tail) = info.split_at(info_len / 3);
              let mut okm = vec![0u8; expected.len()];
              hkdf.expand_blocks(&[head, &[], tail], &mut okm);
              assert_eq!(okm, expected, "okm {kernel:?} salt={salt_len} info={info_len}");
            }
          }
        }
      }
    };
  }

  kernel_test!(
    hkdf_sha256_kernels_match_oracle,
    HkdfSha256,
    HmacSha256,
    sha2::Sha256,
    SHA256_KERNELS,
    sha256_required_caps
  );
  kernel_test!(
    hkdf_sha384_kernels_match_oracle,
    HkdfSha384,
    HmacSha384,
    sha2::Sha384,
    SHA512_KERNELS,
    sha512_required_caps
  );
  kernel_test!(
    hkdf_sha512_kernels_match_oracle,
    HkdfSha512,
    HmacSha512,
    sha2::Sha512,
    SHA512_KERNELS,
    sha512_required_caps
  );
}
