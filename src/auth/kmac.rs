//! KMAC128 and KMAC256 (SP 800-185).

use core::fmt;

use crate::{
  backend::stack::scrubbed,
  hashes::crypto::{
    keccak::KeccakCore,
    sp800185::{CSHAKE_PAD, RATE_128, RATE_256, absorb_bytepad, absorb_cshake_prefix, left_encode, right_encode},
  },
  traits::{VerificationError, ct},
};

/// Eight-byte words that one operation can use below its caller.
const STACK_SCRUB_WORDS: usize = cfg_select! {
  all(target_arch = "x86_64", any(windows, target_os = "uefi")) => 232,
  _ => 216,
};

macro_rules! define_kmac {
  ($name:ident, $rate:expr, $bits:literal, $min_auth_tag_size:literal) => {
    #[doc = concat!("KMAC", $bits, " keyed state.")]
    /// KMAC is a variable-output MAC/PRF. It intentionally does not implement
    /// [`crate::traits::Mac`], which assumes a fixed-size tag.
    pub struct $name {
      state: KeccakCore<$rate>,
      initial_state: KeccakCore<$rate>,
    }

    impl fmt::Debug for $name {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(stringify!($name)).finish_non_exhaustive()
      }
    }

    impl $name {
      /// Minimum tag length accepted by the authentication verification APIs.
      ///
      /// This preserves the effective security strength named by the KMAC
      /// variant. Protocol primitives that deliberately use shorter outputs
      /// must call [`Self::verify_primitive`] or
      /// [`Self::verify_tag_primitive`] and enforce their own forgery-attempt
      /// limit.
      pub const MIN_AUTH_TAG_SIZE: usize = $min_auth_tag_size;

      /// Construct a new KMAC state keyed by `key` and domain-separated by
      /// `customization`.
      #[must_use]
      pub fn new(key: &[u8], customization: &[u8]) -> Self {
        // The struct expression writes the caller's memory, and the worker's own copies go with its stack.
        scrubbed::<STACK_SCRUB_WORDS, _>(true, || {
          let mut initial_state = KeccakCore::default();
          Self::absorb_key(&mut initial_state, key, customization);
          Self {
            state: initial_state.clone(),
            initial_state,
          }
        })
      }

      /// Absorbs the `KMAC` cSHAKE prefix and the padded key into `state`, a
      /// new empty sponge. Its padding byte is [`CSHAKE_PAD`].
      #[inline]
      fn absorb_key(state: &mut KeccakCore<$rate>, key: &[u8], customization: &[u8]) {
        absorb_cshake_prefix::<$rate>(state, b"KMAC", customization);
        let (key_prefix, key_prefix_len) = left_encode(crate::bytes_to_bits(key.len()));
        let payload_len = key_prefix_len.strict_add(key.len());
        absorb_bytepad::<$rate>(state, &[&key_prefix[..key_prefix_len], key], payload_len);
      }

      /// Finalizes a copy of `state` for `output_len` bytes and passes its
      /// reader to `squeeze`.
      #[inline]
      fn with_reader<R>(
        state: &KeccakCore<$rate>,
        output_len: usize,
        squeeze: impl FnOnce(&mut crate::hashes::crypto::keccak::KeccakXof<$rate>) -> R,
      ) -> R {
        let (suffix, suffix_len) = right_encode(crate::bytes_to_bits(output_len));
        scrubbed::<STACK_SCRUB_WORDS, _>(true, || {
          state.with_suffixed_xof(&suffix[..suffix_len], CSHAKE_PAD, squeeze)
        })
      }

      /// Absorb more message bytes.
      #[inline]
      pub fn update(&mut self, data: &[u8]) {
        scrubbed::<STACK_SCRUB_WORDS, _>(self.state.permutes(data.len()), || self.state.update(data));
      }

      /// Finalize into `out`.
      #[inline]
      pub fn finalize_into(&self, out: &mut [u8]) {
        Self::with_reader(&self.state, out.len(), |reader| reader.squeeze_into(out));
      }

      /// Reset back to the keyed initial state.
      #[inline]
      pub fn reset(&mut self) {
        self.state.clone_from(&self.initial_state);
      }

      #[doc = concat!("Compute a one-shot KMAC", $bits, " output into `out`.")]
      #[inline]
      pub fn mac_into(key: &[u8], customization: &[u8], data: &[u8], out: &mut [u8]) {
        let (suffix, suffix_len) = right_encode(crate::bytes_to_bits(out.len()));
        scrubbed::<STACK_SCRUB_WORDS, _>(true, || {
          KeccakCore::<$rate>::oneshot_xof_into(
            |state| {
              Self::absorb_key(state, key, customization);
              state.update(data);
              CSHAKE_PAD
            },
            &suffix[..suffix_len],
            out,
          );
        });
      }

      #[doc = concat!("Compute a one-shot KMAC", $bits, " output into a fixed-size array.")]
      pub fn mac_array<const N: usize>(key: &[u8], customization: &[u8], data: &[u8]) -> [u8; N] {
        let mut out = [0u8; N];
        Self::mac_into(key, customization, data, &mut out);
        out
      }

      /// Verify an authentication tag after traversing its public-length
      /// contents.
      ///
      /// Tags shorter than [`Self::MIN_AUTH_TAG_SIZE`] are rejected before
      /// KMAC computation. Use [`Self::verify_tag_primitive`] only when a
      /// protocol deliberately specifies a shorter output and independently
      /// bounds failed verification attempts.
      ///
      /// This is the one-shot helper. Use [`Self::verify`] for an
      /// already-accumulated state.
      /// Generated-code timing claims are configuration- and release-evidence-bound;
      /// see `ct.toml`.
      #[must_use = "MAC verification must be checked; a dropped Result silently accepts a forged tag"]
      pub fn verify_tag(
        key: &[u8],
        customization: &[u8],
        data: &[u8],
        expected: &[u8],
      ) -> Result<(), VerificationError> {
        let mut state = Self::new(key, customization);
        state.update(data);
        state.verify(expected)
      }

      /// Verify an arbitrary nonempty protocol-defined KMAC output.
      ///
      /// This primitive does not enforce [`Self::MIN_AUTH_TAG_SIZE`].
      /// Authentication protocols using shorter values must set an explicit
      /// forgery budget and bound failed verification attempts.
      #[must_use = "MAC verification must be checked; a dropped Result silently accepts a forged tag"]
      pub fn verify_tag_primitive(
        key: &[u8],
        customization: &[u8],
        data: &[u8],
        expected: &[u8],
      ) -> Result<(), VerificationError> {
        let mut state = Self::new(key, customization);
        state.update(data);
        state.verify_primitive(expected)
      }

      #[doc = concat!("Verify an authentication tag against the current KMAC", $bits, " output after a full public-length comparison.")]
      /// This checks the MAC for the bytes already absorbed into `self`; it does
      /// not recompute from `(key, customization, data)` like [`Self::verify_tag`].
      /// Tags shorter than [`Self::MIN_AUTH_TAG_SIZE`] are rejected before
      /// KMAC computation.
      /// Generated-code timing claims are configuration- and release-evidence-bound;
      /// see `ct.toml`.
      #[must_use = "MAC verification must be checked; a dropped Result silently accepts a forged tag"]
      pub fn verify(&self, expected: &[u8]) -> Result<(), VerificationError> {
        if expected.len() < Self::MIN_AUTH_TAG_SIZE {
          return Err(VerificationError::new());
        }
        self.verify_primitive(expected)
      }

      /// Verify an arbitrary nonempty protocol-defined output against the
      /// current KMAC state.
      ///
      /// This primitive does not enforce [`Self::MIN_AUTH_TAG_SIZE`].
      /// Authentication protocols using shorter values must set an explicit
      /// forgery budget and bound failed verification attempts.
      #[must_use = "MAC verification must be checked; a dropped Result silently accepts a forged tag"]
      pub fn verify_primitive(&self, expected: &[u8]) -> Result<(), VerificationError> {
        if expected.is_empty() {
          return Err(VerificationError::new());
        }
        let mut diff = 0u8;
        let mut block = [0u8; 64];

        Self::with_reader(&self.state, expected.len(), |reader| {
          for chunk in expected.chunks(block.len()) {
            reader.squeeze_into(&mut block[..chunk.len()]);
            diff |= (!ct::public_len_eq(&block[..chunk.len()], chunk)).into_u8();
          }
        });

        ct::zeroize(&mut block);
        if ct::opaque(diff) == 0 {
          Ok(())
        } else {
          Err(VerificationError::new())
        }
      }
    }
  };
}

define_kmac!(Kmac128, RATE_128, "128", 16);
define_kmac!(Kmac256, RATE_256, "256", 32);

#[cfg(test)]
mod tests {
  use super::{Kmac128, Kmac256};
  use crate::traits::VerificationError;

  #[test]
  fn reset_restores_keyed_state() {
    let mut kmac = Kmac256::new(b"key", b"custom");
    kmac.update(b"abc");
    let expected = Kmac256::mac_array::<32>(b"key", b"custom", b"abc");

    let mut actual = [0u8; 32];
    kmac.finalize_into(&mut actual);
    assert_eq!(actual, expected);

    kmac.reset();
    kmac.update(b"abc");
    kmac.finalize_into(&mut actual);
    assert_eq!(actual, expected);

    let mut kmac128 = Kmac128::new(b"key", b"custom");
    kmac128.update(b"abc");
    let expected128 = Kmac128::mac_array::<32>(b"key", b"custom", b"abc");
    kmac128.finalize_into(&mut actual);
    assert_eq!(actual, expected128);
  }

  #[test]
  fn authentication_verification_enforces_variant_strength() {
    const KEY: &[u8] = b"authentication-policy-key";
    const CUSTOMIZATION: &[u8] = b"protocol=v1";
    const MESSAGE: &[u8] = b"authenticated message";

    for len in [
      Kmac128::MIN_AUTH_TAG_SIZE - 1,
      Kmac128::MIN_AUTH_TAG_SIZE,
      Kmac128::MIN_AUTH_TAG_SIZE + 1,
    ] {
      let mut tag = [0u8; Kmac128::MIN_AUTH_TAG_SIZE + 1];
      Kmac128::mac_into(KEY, CUSTOMIZATION, MESSAGE, &mut tag[..len]);
      let expected = if len >= Kmac128::MIN_AUTH_TAG_SIZE {
        Ok(())
      } else {
        Err(VerificationError::new())
      };
      assert_eq!(Kmac128::verify_tag(KEY, CUSTOMIZATION, MESSAGE, &tag[..len]), expected);
      assert_eq!(
        Kmac128::verify_tag_primitive(KEY, CUSTOMIZATION, MESSAGE, &tag[..len]),
        Ok(())
      );
    }

    for len in [
      Kmac256::MIN_AUTH_TAG_SIZE - 1,
      Kmac256::MIN_AUTH_TAG_SIZE,
      Kmac256::MIN_AUTH_TAG_SIZE + 1,
    ] {
      let mut tag = [0u8; Kmac256::MIN_AUTH_TAG_SIZE + 1];
      Kmac256::mac_into(KEY, CUSTOMIZATION, MESSAGE, &mut tag[..len]);
      let expected = if len >= Kmac256::MIN_AUTH_TAG_SIZE {
        Ok(())
      } else {
        Err(VerificationError::new())
      };
      assert_eq!(Kmac256::verify_tag(KEY, CUSTOMIZATION, MESSAGE, &tag[..len]), expected);
      assert_eq!(
        Kmac256::verify_tag_primitive(KEY, CUSTOMIZATION, MESSAGE, &tag[..len]),
        Ok(())
      );
    }
  }
}
