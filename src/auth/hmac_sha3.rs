//! HMAC-SHA3 family (RFC 2104, FIPS 198-1, FIPS 202).

use super::{hmac_tag::define_hmac_tag_type, verify_computed};
use crate::{
  backend::stack::scrubbed,
  hashes::crypto::keccak::KeccakCore,
  traits::{Mac, VerificationError, ct},
};

const SHA3_224_RATE: usize = 144;
const SHA3_224_TAG_SIZE: usize = 28;
const SHA3_256_RATE: usize = 136;
const SHA3_256_TAG_SIZE: usize = 32;
const SHA3_384_RATE: usize = 104;
const SHA3_384_TAG_SIZE: usize = 48;
const SHA3_512_RATE: usize = 72;
const SHA3_512_TAG_SIZE: usize = 64;
const SHA3_PAD: u8 = 0x06;
const IPAD: u8 = 0x36;
const OPAD: u8 = 0x5c;
/// Eight-byte words that one operation can use below its caller.
const STACK_SCRUB_WORDS: usize = cfg_select! {
  any(target_arch = "x86_64", target_arch = "powerpc64") => 256,
  _ => 224,
};

define_hmac_tag_type!(HmacSha3_224Tag, SHA3_224_TAG_SIZE, "HMAC-SHA3-224 authentication tag.");
define_hmac_tag_type!(HmacSha3_256Tag, SHA3_256_TAG_SIZE, "HMAC-SHA3-256 authentication tag.");
define_hmac_tag_type!(HmacSha3_384Tag, SHA3_384_TAG_SIZE, "HMAC-SHA3-384 authentication tag.");
define_hmac_tag_type!(HmacSha3_512Tag, SHA3_512_TAG_SIZE, "HMAC-SHA3-512 authentication tag.");

/// Absorb the inner pad of `key` into `inner` and the outer pad into `outer`, which are empty.
#[inline(always)]
fn absorb_pads<const RATE: usize, const TAG: usize>(
  key: &[u8],
  inner: &mut KeccakCore<RATE>,
  outer: &mut KeccakCore<RATE>,
) {
  let mut block = [0u8; RATE];
  if key.len() > RATE {
    let digest = block
      .first_chunk_mut::<TAG>()
      .expect("a SHA-3 digest is shorter than its block");
    let mut hash = KeccakCore::<RATE>::default();
    hash.update(key);
    hash.finalize_into_fixed(SHA3_PAD, digest);
  } else {
    block[..key.len()].copy_from_slice(key);
  }
  for byte in &mut block {
    *byte ^= IPAD;
  }
  inner.update(&block);
  for byte in &mut block {
    *byte ^= IPAD ^ OPAD;
  }
  outer.update(&block);
  ct::zeroize(&mut block);
}

/// Write the tag to `tag` from the inner and the outer sponge. `tag` holds the inner hash in between.
#[inline(always)]
fn finish<const RATE: usize, const TAG: usize>(
  inner: &KeccakCore<RATE>,
  outer: &mut KeccakCore<RATE>,
  tag: &mut [u8; TAG],
) {
  inner.finalize_into_fixed(SHA3_PAD, tag);
  outer.update(tag);
  outer.finalize_into_fixed(SHA3_PAD, tag);
}

macro_rules! define_hmac_sha3 {
  ($name:ident, $tag:ident, $rate:expr, $tag_size:expr, $label:literal) => {
    #[doc = concat!("HMAC-", $label, " authentication state.")]
    pub struct $name {
      inner: KeccakCore<$rate>,
      inner_init: KeccakCore<$rate>,
      outer_init: KeccakCore<$rate>,
    }

    impl core::fmt::Debug for $name {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct(stringify!($name)).finish_non_exhaustive()
      }
    }

    impl $name {
      #[doc = concat!("HMAC-", $label, " block size in bytes.")]
      pub const BLOCK_SIZE: usize = $rate;

      #[doc = concat!("HMAC-", $label, " tag size in bytes.")]
      pub const TAG_SIZE: usize = $tag_size;

      /// Compute the HMAC tag of `data` in one shot.
      #[inline]
      #[must_use]
      pub fn mac(key: &[u8], data: &[u8]) -> $tag {
        <Self as Mac>::mac(key, data)
      }

      /// Verify `expected` through the tag owner's sealed comparison decision.
      ///
      /// Generated-code timing claims are configuration- and release-evidence-bound;
      /// see `ct.toml`.
      #[inline]
      #[must_use = "HMAC verification must be checked; a dropped Result silently accepts a forged tag"]
      pub fn verify_tag(key: &[u8], data: &[u8], expected: &$tag) -> Result<(), VerificationError> {
        <Self as Mac>::verify_tag(key, data, expected)
      }

      /// Write the current tag to `tag`.
      #[inline]
      fn write_tag(&self, tag: &mut [u8; $tag_size]) {
        scrubbed::<STACK_SCRUB_WORDS, _>(true, || finish(&self.inner, &mut self.outer_init.clone(), tag));
      }

      /// Write the one-shot tag of `data` to `tag`.
      #[inline]
      fn mac_into(key: &[u8], data: &[u8], tag: &mut [u8; $tag_size]) {
        scrubbed::<STACK_SCRUB_WORDS, _>(true, || {
          let mut inner = KeccakCore::default();
          let mut outer = KeccakCore::default();
          absorb_pads::<$rate, $tag_size>(key, &mut inner, &mut outer);
          inner.update(data);
          finish(&inner, &mut outer, tag);
        });
      }
    }

    impl Mac for $name {
      const TAG_SIZE: usize = $tag_size;
      type Tag = $tag;

      fn new(key: &[u8]) -> Self {
        // The struct expression writes the caller's memory, and the worker's own copies go with its stack.
        scrubbed::<STACK_SCRUB_WORDS, _>(true, || {
          let mut inner_init = KeccakCore::default();
          let mut outer_init = KeccakCore::default();
          absorb_pads::<$rate, $tag_size>(key, &mut inner_init, &mut outer_init);
          Self {
            inner: inner_init.clone(),
            inner_init,
            outer_init,
          }
        })
      }

      #[inline]
      fn update(&mut self, data: &[u8]) {
        scrubbed::<STACK_SCRUB_WORDS, _>(self.inner.permutes(data.len()), || self.inner.update(data));
      }

      #[inline]
      fn finalize(&self) -> Self::Tag {
        let mut tag = $tag::default();
        self.write_tag(&mut tag.0);
        tag
      }

      #[inline]
      fn reset(&mut self) {
        self.inner.clone_from(&self.inner_init);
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
  };
}

define_hmac_sha3!(
  HmacSha3_224,
  HmacSha3_224Tag,
  SHA3_224_RATE,
  SHA3_224_TAG_SIZE,
  "SHA3-224"
);

define_hmac_sha3!(
  HmacSha3_256,
  HmacSha3_256Tag,
  SHA3_256_RATE,
  SHA3_256_TAG_SIZE,
  "SHA3-256"
);
define_hmac_sha3!(
  HmacSha3_384,
  HmacSha3_384Tag,
  SHA3_384_RATE,
  SHA3_384_TAG_SIZE,
  "SHA3-384"
);
define_hmac_sha3!(
  HmacSha3_512,
  HmacSha3_512Tag,
  SHA3_512_RATE,
  SHA3_512_TAG_SIZE,
  "SHA3-512"
);
