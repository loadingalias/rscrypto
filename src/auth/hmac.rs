//! HMAC-SHA2 family (RFC 2104, FIPS 198-1).

use super::{hmac_tag::define_hmac_tag_type, verify_computed};
use crate::{
  hashes::crypto::{
    Sha2Word, Sha256, Sha384, Sha512,
    sha256::{H0 as SHA256_H0, dispatch as sha256_dispatch, kernels::Sha256KernelId},
    sha384::{H0 as SHA384_H0, dispatch as sha384_dispatch, kernels::Sha384KernelId},
    sha512::{H0 as SHA512_H0, dispatch as sha512_dispatch, kernels::Sha512KernelId},
  },
  traits::{Mac, VerificationError, ct},
};

const SHA256_BLOCK_SIZE: usize = 64;
const SHA256_TAG_SIZE: usize = 32;
const SHA512_FAMILY_BLOCK_SIZE: usize = 128;
const SHA384_TAG_SIZE: usize = 48;
const SHA512_TAG_SIZE: usize = 64;
const IPAD: u8 = 0x36;
const OPAD: u8 = 0x5c;

/// The longest message that a one-shot HMAC hashes in one kernel call with the inner pad.
const FUSED_DATA_MAX: usize = 256;

define_hmac_tag_type!(HmacSha256Tag, SHA256_TAG_SIZE, "HMAC-SHA256 authentication tag.");
define_hmac_tag_type!(HmacSha384Tag, SHA384_TAG_SIZE, "HMAC-SHA384 authentication tag.");
define_hmac_tag_type!(HmacSha512Tag, SHA512_TAG_SIZE, "HMAC-SHA512 authentication tag.");

/// Write the HMAC states after the inner and the outer pad of `block`, a key padded with zero bytes.
///
/// `block` becomes both pads in place, and this clears it. The states are the caller's owner, so no
/// other copy of a key word has to exist.
#[inline(always)]
pub(crate) fn hmac_states<W: Copy, const BLOCK: usize>(
  block: &mut [u8; BLOCK],
  h0: [W; 8],
  compress: impl Fn(&mut [W; 8], &[u8]),
  inner_init: &mut [W; 8],
  outer_init: &mut [W; 8],
) {
  for byte in block.iter_mut() {
    *byte ^= IPAD;
  }
  *inner_init = h0;
  compress(inner_init, block);

  // The opaque reference makes the compiler read the pad from `block` again, so it keeps no copy
  // across the first compression.
  for byte in core::hint::black_box(&mut *block) {
    *byte ^= IPAD ^ OPAD;
  }
  *outer_init = h0;
  compress(outer_init, block);
  ct::zeroize(block);
}

/// Finish `block`, which starts with a digest of `DIGEST` bytes, as the message that follows one pad
/// block.
#[inline(always)]
pub(crate) fn pad_digest_block<const BLOCK: usize, const DIGEST: usize>(block: &mut [u8; BLOCK]) {
  block[DIGEST] = 0x80;
  let bits = (BLOCK.strict_add(DIGEST) as u64).strict_mul(8);
  block[BLOCK.strict_sub(8)..].copy_from_slice(&bits.to_be_bytes());
}

/// Hash the inner pad, the concatenation of `data`, and the padding, which fill `BLOCKS` blocks.
#[inline(always)]
fn hash_fused<W, const BLOCK: usize, const BLOCKS: usize>(
  state: &mut [W; 8],
  compress: impl Fn(&mut [W; 8], &[u8]),
  pad: &[u8; BLOCK],
  data: &[&[u8]],
) {
  let mut message = [[0u8; BLOCK]; BLOCKS];
  message[0] = *pad;
  let message = message.as_flattened_mut();
  let mut end = BLOCK;
  for part in data {
    let start = end;
    end = start.strict_add(part.len());
    message[start..end].copy_from_slice(part);
  }
  message[end] = 0x80;
  let length_at = message.len().strict_sub(8);
  message[length_at..].copy_from_slice(&(end as u64).strict_mul(8).to_be_bytes());
  compress(state, message);
  ct::zeroize_no_fence(message);
}

/// Write the HMAC tag of the concatenation of `data`, at most [`FUSED_DATA_MAX`] bytes, to `tag`.
///
/// `block` is the key padded with zero bytes, which this clears. The inner message takes one kernel
/// call and the outer message another, so a short message does not pay for a call for each block.
#[inline(always)]
fn mac_fused<W: Sha2Word + ct::WordZero, const BLOCK: usize, const TAG: usize>(
  block: &mut [u8; BLOCK],
  h0: [W; 8],
  compress: impl Fn(&mut [W; 8], &[u8]),
  data: &[&[u8]],
  data_len: usize,
  tag: &mut [u8; TAG],
) {
  for byte in block.iter_mut() {
    *byte ^= IPAD;
  }
  let mut state = h0;
  // The padding takes one byte and a length field of an eighth of a block.
  match data_len.strict_add(BLOCK / 8).strict_div(BLOCK) {
    0 => hash_fused::<W, BLOCK, 2>(&mut state, &compress, block, data),
    1 => hash_fused::<W, BLOCK, 3>(&mut state, &compress, block, data),
    2 => hash_fused::<W, BLOCK, 4>(&mut state, &compress, block, data),
    3 => hash_fused::<W, BLOCK, 5>(&mut state, &compress, block, data),
    _ => hash_fused::<W, BLOCK, 6>(&mut state, &compress, block, data),
  }

  let mut outer = [[0u8; BLOCK]; 2];
  // As in `hmac_states`, the opaque reference keeps no copy of the pad across the inner hash.
  for (out, byte) in outer[0].iter_mut().zip(core::hint::black_box(&*block)) {
    *out = byte ^ (IPAD ^ OPAD);
  }
  W::write_digest::<TAG>(&state, &mut outer[1].as_chunks_mut::<TAG>().0[0]);
  pad_digest_block::<BLOCK, TAG>(&mut outer[1]);
  state = h0;
  compress(&mut state, outer.as_flattened());
  W::write_digest(&state, tag);

  ct::zeroize_no_fence(block);
  ct::zeroize_no_fence(outer.as_flattened_mut());
  ct::zeroize_words(&mut state);
}

/// Implement the parts that HMAC shares over the SHA-2 hashes.
///
/// Each operation selects its kernel first and ends with one scrub of what that kernel left on the
/// stack. Callers of the functions that take a kernel scrub it themselves.
macro_rules! impl_hmac_sha2 {
  ($mac:ident, $hash:ident, $dispatch:ident, $kernel:ty, $h0:ident, $tag:ident, $tag_size:ident, $block_size:ident) => {
    impl $mac {
      /// A MAC that hashes with `kernel` and has no key yet.
      #[inline(always)]
      fn unkeyed(kernel: $kernel) -> Self {
        Self {
          inner: $hash::with_kernel(kernel),
          inner_init: [0; 8],
          outer_init: [0; 8],
        }
      }

      /// Run the HMAC key schedule in place with `kernel`.
      #[inline(always)]
      fn load_key(&mut self, kernel: $kernel, key: &[u8]) {
        let mut block = [0u8; $block_size];
        $hash::load_hmac_key(kernel, key, &mut block);
        let compress = |state: &mut _, blocks: &[u8]| kernel.call(state, blocks);
        hmac_states(&mut block, $h0, compress, &mut self.inner_init, &mut self.outer_init);
        self.inner.restart(&self.inner_init);
      }

      /// A MAC under `key` that hashes with `kernel`.
      #[inline(always)]
      fn with_kernel(kernel: $kernel, key: &[u8]) -> Self {
        let mut mac = Self::unkeyed(kernel);
        mac.load_key(kernel, key);
        kernel.scrub();
        // The tail expression writes the caller's memory, and `mac` then clears itself. A returned
        // `mac` would leave its moved-from copy on the stack.
        Self {
          inner: mac.inner.clone(),
          inner_init: mac.inner_init,
          outer_init: mac.outer_init,
        }
      }

      /// Write the tag of the concatenation of `data` to `tag` with `kernel`.
      #[inline]
      pub(crate) fn mac_with_kernel(kernel: $kernel, key: &[u8], data: &[&[u8]], tag: &mut [u8; $tag_size]) {
        let data_len = data.iter().fold(0usize, |len, part| len.saturating_add(part.len()));
        if data_len <= FUSED_DATA_MAX {
          let mut block = [0u8; $block_size];
          $hash::load_hmac_key(kernel, key, &mut block);
          let compress = |state: &mut _, blocks: &[u8]| kernel.call(state, blocks);
          mac_fused(&mut block, $h0, compress, data, data_len, tag);
        } else {
          let mut mac = Self::unkeyed(kernel);
          mac.load_key(kernel, key);
          for part in data {
            mac.inner.absorb(part);
          }
          mac.inner.finish_hmac(&mac.outer_init, tag);
        }
        kernel.scrub();
      }

      /// Write the current tag to `tag`.
      #[inline]
      fn write_tag(&self, tag: &mut [u8; $tag_size]) {
        let mut inner = self.inner.clone();
        inner.finish_hmac(&self.outer_init, tag);
        inner.scrub();
      }

      /// Write the one-shot tag of `data` to `tag`.
      #[inline]
      fn mac_into(key: &[u8], data: &[u8], tag: &mut [u8; $tag_size]) {
        Self::mac_with_kernel($dispatch::compress_dispatch(), key, &[data], tag);
      }
    }

    impl core::fmt::Debug for $mac {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct(stringify!($mac)).finish_non_exhaustive()
      }
    }

    impl Mac for $mac {
      const TAG_SIZE: usize = $tag_size;
      type Tag = $tag;

      fn new(key: &[u8]) -> Self {
        Self::with_kernel($dispatch::compress_dispatch(), key)
      }

      #[inline]
      fn update(&mut self, data: &[u8]) {
        if self.inner.absorb(data) {
          self.inner.scrub();
        }
      }

      #[inline]
      fn finalize(&self) -> Self::Tag {
        let mut tag = $tag::default();
        self.write_tag(&mut tag.0);
        tag
      }

      #[inline]
      fn reset(&mut self) {
        self.inner.restart(&self.inner_init);
      }

      #[inline]
      fn mac(key: &[u8], data: &[u8]) -> Self::Tag {
        let mut tag = $tag::default();
        Self::mac_into(key, data, &mut tag.0);
        tag
      }

      #[inline]
      fn verify(&self, expected: &Self::Tag) -> Result<(), VerificationError> {
        verify_computed(&expected.0, |tag| self.write_tag(tag))
      }

      #[inline]
      fn verify_tag(key: &[u8], data: &[u8], expected: &Self::Tag) -> Result<(), VerificationError> {
        verify_computed(&expected.0, |tag| Self::mac_into(key, data, tag))
      }
    }

    impl Drop for $mac {
      // `inner` clears itself.
      fn drop(&mut self) {
        ct::zeroize_words_no_fence(&mut self.inner_init);
        ct::zeroize_words(&mut self.outer_init);
      }
    }
  };
}

/// HMAC-SHA256 authentication state.
///
/// # Examples
///
/// ```rust
/// use rscrypto::{HmacSha256, Mac};
///
/// let key = b"shared-secret";
/// let data = b"auth message";
///
/// let tag = HmacSha256::mac(key, data);
///
/// let mut mac = HmacSha256::new(key);
/// mac.update(b"auth ");
/// mac.update(b"message");
/// assert!(mac.verify(&tag).is_ok());
/// ```
pub struct HmacSha256 {
  inner: Sha256,
  inner_init: [u32; 8],
  outer_init: [u32; 8],
}

impl HmacSha256 {
  /// Write the current tag into `output` without consuming or resetting the state.
  ///
  /// The caller owns the output, including its cleanup if it is used as secret
  /// key material. This path avoids constructing a copyable public tag value.
  #[inline]
  pub fn finalize_into(&self, output: &mut [u8; SHA256_TAG_SIZE]) {
    self.write_tag(output);
  }

  /// HMAC-SHA256 block size in bytes.
  pub const BLOCK_SIZE: usize = SHA256_BLOCK_SIZE;

  /// HMAC-SHA256 tag size in bytes.
  pub const TAG_SIZE: usize = SHA256_TAG_SIZE;

  /// Compute the HMAC tag of `data` in one shot.
  #[inline]
  #[must_use]
  pub fn mac(key: &[u8], data: &[u8]) -> HmacSha256Tag {
    <Self as Mac>::mac(key, data)
  }

  /// Verify `expected` through the tag owner's sealed comparison decision.
  ///
  /// Generated-code timing claims are configuration- and release-evidence-bound;
  /// see `ct.toml`.
  #[inline]
  #[must_use = "HMAC verification must be checked; a dropped Result silently accepts a forged tag"]
  pub fn verify_tag(key: &[u8], data: &[u8], expected: &HmacSha256Tag) -> Result<(), VerificationError> {
    <Self as Mac>::verify_tag(key, data, expected)
  }

  /// Verify the leading 64 bits of the HMAC-SHA256 tag of `data`.
  ///
  /// Use this only when an existing protocol fixes an eight-byte truncated
  /// tag and independently bounds failed forgery attempts. Prefer
  /// [`Self::verify_tag`] for new protocols.
  ///
  /// Generated-code timing claims are configuration- and release-evidence-bound;
  /// see `ct.toml`.
  #[inline]
  #[must_use = "HMAC verification must be checked; a dropped Result silently accepts a forged tag"]
  pub fn verify_truncated_tag_64(key: &[u8], data: &[u8], expected: &[u8; 8]) -> Result<(), VerificationError> {
    verify_computed(expected, |truncated| {
      let mut tag = [0u8; SHA256_TAG_SIZE];
      Self::mac_into(key, data, &mut tag);
      truncated.copy_from_slice(&tag[..8]);
      ct::zeroize(&mut tag);
    })
  }
}

impl_hmac_sha2!(
  HmacSha256,
  Sha256,
  sha256_dispatch,
  Sha256KernelId,
  SHA256_H0,
  HmacSha256Tag,
  SHA256_TAG_SIZE,
  SHA256_BLOCK_SIZE
);

/// HMAC-SHA384 authentication state.
///
/// # Examples
///
/// ```rust
/// use rscrypto::{HmacSha384, Mac};
///
/// let key = b"shared-secret";
/// let data = b"auth message";
///
/// let tag = HmacSha384::mac(key, data);
///
/// let mut mac = HmacSha384::new(key);
/// mac.update(b"auth ");
/// mac.update(b"message");
/// assert!(mac.verify(&tag).is_ok());
/// assert!(HmacSha384::verify_tag(key, data, &tag).is_ok());
/// ```
pub struct HmacSha384 {
  inner: Sha384,
  inner_init: [u64; 8],
  outer_init: [u64; 8],
}

impl HmacSha384 {
  /// Write the current tag into `output` without consuming or resetting the state.
  ///
  /// The caller owns the output, including its cleanup if it is used as secret
  /// key material. This path avoids constructing a copyable public tag value.
  #[inline]
  pub fn finalize_into(&self, output: &mut [u8; SHA384_TAG_SIZE]) {
    self.write_tag(output);
  }

  /// HMAC-SHA384 block size in bytes.
  pub const BLOCK_SIZE: usize = SHA512_FAMILY_BLOCK_SIZE;

  /// HMAC-SHA384 tag size in bytes.
  pub const TAG_SIZE: usize = SHA384_TAG_SIZE;

  /// Compute the HMAC tag of `data` in one shot.
  #[inline]
  #[must_use]
  pub fn mac(key: &[u8], data: &[u8]) -> HmacSha384Tag {
    <Self as Mac>::mac(key, data)
  }

  /// Verify `expected` through the tag owner's sealed comparison decision.
  ///
  /// Generated-code timing claims are configuration- and release-evidence-bound;
  /// see `ct.toml`.
  #[inline]
  #[must_use = "HMAC verification must be checked; a dropped Result silently accepts a forged tag"]
  pub fn verify_tag(key: &[u8], data: &[u8], expected: &HmacSha384Tag) -> Result<(), VerificationError> {
    <Self as Mac>::verify_tag(key, data, expected)
  }
}

impl_hmac_sha2!(
  HmacSha384,
  Sha384,
  sha384_dispatch,
  Sha384KernelId,
  SHA384_H0,
  HmacSha384Tag,
  SHA384_TAG_SIZE,
  SHA512_FAMILY_BLOCK_SIZE
);

/// HMAC-SHA512 authentication state.
///
/// # Examples
///
/// ```rust
/// use rscrypto::{HmacSha512, Mac};
///
/// let key = b"shared-secret";
/// let data = b"auth message";
///
/// let tag = HmacSha512::mac(key, data);
///
/// let mut mac = HmacSha512::new(key);
/// mac.update(b"auth ");
/// mac.update(b"message");
/// assert!(mac.verify(&tag).is_ok());
/// assert!(HmacSha512::verify_tag(key, data, &tag).is_ok());
/// ```
pub struct HmacSha512 {
  inner: Sha512,
  inner_init: [u64; 8],
  outer_init: [u64; 8],
}

impl HmacSha512 {
  /// HMAC-SHA512 block size in bytes.
  pub const BLOCK_SIZE: usize = SHA512_FAMILY_BLOCK_SIZE;

  /// HMAC-SHA512 tag size in bytes.
  pub const TAG_SIZE: usize = SHA512_TAG_SIZE;

  /// Compute the HMAC tag of `data` in one shot.
  #[inline]
  #[must_use]
  pub fn mac(key: &[u8], data: &[u8]) -> HmacSha512Tag {
    <Self as Mac>::mac(key, data)
  }

  /// Verify `expected` through the tag owner's sealed comparison decision.
  ///
  /// Generated-code timing claims are configuration- and release-evidence-bound;
  /// see `ct.toml`.
  #[inline]
  #[must_use = "HMAC verification must be checked; a dropped Result silently accepts a forged tag"]
  pub fn verify_tag(key: &[u8], data: &[u8], expected: &HmacSha512Tag) -> Result<(), VerificationError> {
    <Self as Mac>::verify_tag(key, data, expected)
  }
}

impl_hmac_sha2!(
  HmacSha512,
  Sha512,
  sha512_dispatch,
  Sha512KernelId,
  SHA512_H0,
  HmacSha512Tag,
  SHA512_TAG_SIZE,
  SHA512_FAMILY_BLOCK_SIZE
);

#[cfg(test)]
mod tests {
  use alloc::vec::Vec;

  use hmac::{Hmac, Mac as _, digest::KeyInit};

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
          .wrapping_add((i >> 3).to_le_bytes()[0].wrapping_add(add))
      })
      .collect()
  }

  /// Check the one-shot and the streaming tags of each available kernel against RustCrypto. The data
  /// lengths surround each block count of the fused one-shot path and its limit.
  macro_rules! kernel_test {
    ($name:ident, $mac:ident, $oracle:ty, $kernels:ident, $required_caps:ident) => {
      #[test]
      fn $name() {
        let caps = crate::platform::caps();
        for &kernel in $kernels
          .iter()
          .filter(|&&kernel| caps.has($required_caps(kernel)))
        {
          for key_len in [0, 32, $mac::BLOCK_SIZE, $mac::BLOCK_SIZE + 1] {
            let key = pattern(key_len, 17, 3);
            for data_len in [
              0, 1, 55, 56, 64, 111, 112, 119, 120, 128, 183, 184, 239, 240, 247, 248, 256, 257, 1024,
            ] {
              let data = pattern(data_len, 29, 11);
              let mut oracle = Hmac::<$oracle>::new_from_slice(&key).expect("HMAC accepts keys of any length");
              oracle.update(&data);
              let expected = oracle.finalize().into_bytes();
              let (head, tail) = data.split_at(data_len / 3);

              let mut tag = [0u8; $mac::TAG_SIZE];
              $mac::mac_with_kernel(kernel, &key, &[head, tail], &mut tag);
              assert_eq!(
                tag[..],
                expected[..],
                "one-shot {kernel:?} key={key_len} data={data_len}"
              );

              let mut mac = $mac::with_kernel(kernel, &key);
              for use_number in 1..=2 {
                mac.update(head);
                mac.update(tail);
                assert_eq!(
                  mac.finalize().as_bytes()[..],
                  expected[..],
                  "streaming use {use_number} {kernel:?} key={key_len} data={data_len}"
                );
                mac.reset();
              }
            }
          }
        }
      }
    };
  }

  kernel_test!(
    hmac_sha256_kernels_match_oracle,
    HmacSha256,
    sha2::Sha256,
    SHA256_KERNELS,
    sha256_required_caps
  );
  kernel_test!(
    hmac_sha384_kernels_match_oracle,
    HmacSha384,
    sha2::Sha384,
    SHA512_KERNELS,
    sha512_required_caps
  );
  kernel_test!(
    hmac_sha512_kernels_match_oracle,
    HmacSha512,
    sha2::Sha512,
    SHA512_KERNELS,
    sha512_required_caps
  );
}
