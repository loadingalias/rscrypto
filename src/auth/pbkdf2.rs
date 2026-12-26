//! PBKDF2-HMAC-SHA2 key derivation (RFC 2898, NIST SP 800-132).
//!
//! Derives cryptographic keys from passwords using iterated HMAC-SHA256 or
//! HMAC-SHA512. Each iteration runs directly against the cached SHA compression
//! kernel with pre-computed HMAC prefix states — no per-iteration struct
//! creation, dispatch, or `Drop` overhead.
//!
//! # Examples
//!
//! ```rust
//! use rscrypto::Pbkdf2Sha256;
//!
//! let password = b"correct horse battery staple";
//! let salt = b"random-salt-value";
//!
//! let key = Pbkdf2Sha256::derive_key_array::<32>(password, salt, 600_000)?;
//! assert_ne!(key, [0u8; 32]);
//!
//! assert!(Pbkdf2Sha256::verify_password(password, salt, 600_000, &key).is_ok());
//! assert!(Pbkdf2Sha256::verify_password(b"wrong", salt, 600_000, &key).is_err());
//! # Ok::<(), rscrypto::auth::Pbkdf2Error>(())
//! ```
//!
//! # Security
//!
//! For NIST SP 800-132 / OWASP Password Storage Cheat Sheet compliance baselines, pair
//! type-specific minimums are:
//!
//! - `Pbkdf2Sha256`: at least `600_000` iterations
//! - `Pbkdf2Sha512`: at least `220_000` iterations
//! - salt length: at least `16` bytes (128 bits) for both types
//!
//! The one-shot password helpers enforce these minima by default. Use the
//! explicit primitive APIs only for RFC test vectors, protocol compatibility,
//! or migration code that has its own policy boundary.

use core::{fmt, num::NonZeroU32, ops::BitXorAssign};

use super::hmac::{hmac_states, pad_digest_block};
use crate::{
  hashes::crypto::{
    Sha2Word, Sha256, Sha512,
    sha256::{H0 as SHA256_H0, dispatch as sha256_dispatch, kernels::Sha256KernelId},
    sha512::{H0 as SHA512_H0, dispatch as sha512_dispatch, kernels::Sha512KernelId},
  },
  secret::ZeroizingBytes,
  traits::{VerificationError, ct},
};

const SHA256_OUTPUT_SIZE: usize = 32;
const SHA256_BLOCK_SIZE: usize = 64;
const SHA512_OUTPUT_SIZE: usize = 64;
const SHA512_BLOCK_SIZE: usize = 128;

// ─── Error ──────────────────────────────────────────────────────────────────

/// Invalid PBKDF2 parameters.
///
/// Returned when the iteration count is zero or the derived key length exceeds
/// the RFC 2898 maximum of `(2^32 − 1) × hLen`.
///
/// # Examples
///
/// ```rust
/// use rscrypto::{Pbkdf2Sha256, auth::Pbkdf2Error};
///
/// let err = Pbkdf2Sha256::derive_key_primitive(b"pw", b"salt", 0, &mut [0u8; 32]);
/// assert_eq!(err, Err(Pbkdf2Error::InvalidIterations));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Pbkdf2Error {
  /// The iteration count must be at least 1. NIST/OWASP policy minima are documented on
  /// `Pbkdf2Sha256::MIN_RECOMMENDED_ITERATIONS` and
  /// `Pbkdf2Sha512::MIN_RECOMMENDED_ITERATIONS`.
  InvalidIterations,
  /// The iteration count is below the selected password-hashing policy.
  WeakIterations,
  /// The salt is shorter than the selected password-hashing policy allows.
  SaltTooShort,
  /// The requested output length exceeds `(2^32 − 1) × hLen`.
  OutputTooLong,
  /// The iteration count exceeds the selected password-verification work limit.
  ExcessiveIterations,
}

impl fmt::Display for Pbkdf2Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidIterations => f.write_str("PBKDF2 iteration count must be at least 1"),
      Self::WeakIterations => f.write_str("PBKDF2 iteration count is below the password policy minimum"),
      Self::ExcessiveIterations => f.write_str("PBKDF2 iteration count exceeds the password policy maximum"),
      Self::SaltTooShort => f.write_str("PBKDF2 salt is below the password policy minimum"),
      Self::OutputTooLong => f.write_str("PBKDF2 output length exceeds algorithm maximum"),
    }
  }
}

impl core::error::Error for Pbkdf2Error {}

/// PBKDF2 password-hashing parameters.
///
/// `Pbkdf2Params` carries the salt and a nonzero iteration count. Use the
/// algorithm-specific `params` constructors for password storage so the
/// default policy is enforced. Use [`new_primitive`](Self::new_primitive) only
/// for RFC test vectors, protocol compatibility, or migration code that has
/// its own policy boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pbkdf2Params<'a> {
  salt: &'a [u8],
  iterations: NonZeroU32,
}

impl<'a> Pbkdf2Params<'a> {
  /// Build raw PBKDF2 parameters after only the RFC-level nonzero iteration
  /// check.
  ///
  /// This is the primitive/test-vector constructor. Application password
  /// storage should prefer `Pbkdf2Sha256::params` or `Pbkdf2Sha512::params`.
  ///
  /// # Errors
  ///
  /// Returns [`Pbkdf2Error::InvalidIterations`] when `iterations == 0`.
  pub fn new_primitive(salt: &'a [u8], iterations: u32) -> Result<Self, Pbkdf2Error> {
    let iterations = NonZeroU32::new(iterations).ok_or(Pbkdf2Error::InvalidIterations)?;
    Ok(Self { salt, iterations })
  }

  /// Borrow the salt.
  #[must_use]
  pub const fn salt(&self) -> &'a [u8] {
    self.salt
  }

  /// Return the iteration count.
  #[must_use]
  pub const fn iterations(&self) -> u32 {
    self.iterations.get()
  }
}

/// Policy minimums for PBKDF2 password verification and storage.
///
/// PBKDF2 has legitimate low-iteration test vectors, but password storage
/// should reject those values. The default one-shot password APIs use the
/// type-specific policy constants and a type-specific verification work limit.
/// Use explicit lower-bound policies only for migrations or deployments with
/// stricter local requirements; use the bounded policy methods when an
/// attacker can select the stored iteration count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pbkdf2VerifyPolicy {
  /// Minimum accepted iteration count.
  pub min_iterations: u32,
  /// Minimum accepted salt length in bytes.
  pub min_salt_len: usize,
}

impl Pbkdf2VerifyPolicy {
  /// Build a policy from explicit lower bounds.
  #[must_use]
  pub const fn new(min_iterations: u32, min_salt_len: usize) -> Self {
    Self {
      min_iterations,
      min_salt_len,
    }
  }

  /// Return `true` when `params` satisfies this policy.
  #[must_use]
  pub const fn allows(&self, params: &Pbkdf2Params<'_>) -> bool {
    params.iterations() >= self.min_iterations && params.salt().len() >= self.min_salt_len
  }

  /// Return `true` when `params` satisfies this policy and the explicit
  /// verification work limit for a single-block output.
  ///
  /// Bounded verification also counts output blocks; see
  /// [`Pbkdf2Sha256::MAX_VERIFY_ITERATIONS`].
  #[must_use]
  pub const fn allows_bounded(&self, params: &Pbkdf2Params<'_>, max_iterations: u32) -> bool {
    self.allows(params) && params.iterations() <= max_iterations
  }

  fn check(&self, params: &Pbkdf2Params<'_>) -> Result<(), Pbkdf2Error> {
    if params.iterations() < self.min_iterations {
      return Err(Pbkdf2Error::WeakIterations);
    }
    if params.salt().len() < self.min_salt_len {
      return Err(Pbkdf2Error::SaltTooShort);
    }
    Ok(())
  }

  fn check_bounded(&self, params: &Pbkdf2Params<'_>, max_iterations: u32) -> Result<(), Pbkdf2Error> {
    self.check(params)?;
    if params.iterations() > max_iterations {
      return Err(Pbkdf2Error::ExcessiveIterations);
    }
    Ok(())
  }
}

macro_rules! define_pbkdf2_sha2 {
  (
    $(#[$struct_meta:meta])*
    $name:ident {
      output_size_const: $output_size_const:ident,
      block_size_const: $block_size_const:ident,
      compress_ty: $compress_ty:ty,
      digest_ty: $digest_ty:ident,
      h0: $h0:path,
      dispatch: $dispatch:ident,
      word_ty: $word_ty:ty,
      recommended_iterations: $recommended_iterations:expr,
    }
  ) => {
    $(#[$struct_meta])*
    pub struct $name {
      inner_init: [$word_ty; 8],
      outer_init: [$word_ty; 8],
      compress: $compress_ty,
    }

    impl fmt::Debug for $name {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(stringify!($name)).finish_non_exhaustive()
      }
    }

    impl $name {
      /// Digest output size in bytes.
      pub const OUTPUT_SIZE: usize = $output_size_const;
      /// Minimum iteration count recommended for compliance-sensitive deployments.
      pub const MIN_RECOMMENDED_ITERATIONS: u32 = $recommended_iterations;
      /// Maximum verification work accepted by default password-verification APIs.
      ///
      /// Work is `iterations * expected.len().div_ceil(OUTPUT_SIZE)`, because
      /// each output block runs its own PRF chain. Raw PBKDF2 derivation and
      /// primitive verification remain unbounded for protocol compatibility.
      /// Stored-password verification rejects larger attacker-controlled work
      /// before constructing HMAC state.
      pub const MAX_VERIFY_ITERATIONS: u32 = $recommended_iterations * 10;
      /// Minimum salt length (bytes) recommended for compliance-sensitive deployments.
      pub const MIN_SALT_LEN: usize = 16;
      /// Default password-hashing verification policy for this PBKDF2 variant.
      pub const DEFAULT_VERIFY_POLICY: Pbkdf2VerifyPolicy =
        Pbkdf2VerifyPolicy::new(Self::MIN_RECOMMENDED_ITERATIONS, Self::MIN_SALT_LEN);

      /// Build default-policy PBKDF2 password parameters.
      ///
      /// # Errors
      ///
      /// Returns [`Pbkdf2Error`] when the iteration count is zero, below the
      /// default policy minimum, or the salt is too short.
      pub fn params(salt: &[u8], iterations: u32) -> Result<Pbkdf2Params<'_>, Pbkdf2Error> {
        Self::params_with_policy(salt, iterations, &Self::DEFAULT_VERIFY_POLICY)
      }

      /// Build PBKDF2 password parameters under an explicit lower-bound policy.
      ///
      /// This constructor does not impose an upper work limit. Use
      /// [`params_with_policy_bounded`](Self::params_with_policy_bounded) when
      /// the iteration count comes from an untrusted password record.
      ///
      /// # Errors
      ///
      /// Returns [`Pbkdf2Error`] when the iteration count is zero or the
      /// supplied policy rejects the parameters.
      pub fn params_with_policy<'a>(
        salt: &'a [u8],
        iterations: u32,
        policy: &Pbkdf2VerifyPolicy,
      ) -> Result<Pbkdf2Params<'a>, Pbkdf2Error> {
        let params = Pbkdf2Params::new_primitive(salt, iterations)?;
        policy.check(&params)?;
        Ok(params)
      }

      /// Build PBKDF2 password parameters under an explicit lower-bound policy
      /// and verification work limit.
      ///
      /// # Errors
      ///
      /// Returns [`Pbkdf2Error`] when the iteration count is zero, the supplied
      /// policy rejects the parameters, or `iterations > max_iterations`.
      pub fn params_with_policy_bounded<'a>(
        salt: &'a [u8],
        iterations: u32,
        policy: &Pbkdf2VerifyPolicy,
        max_iterations: u32,
      ) -> Result<Pbkdf2Params<'a>, Pbkdf2Error> {
        let params = Pbkdf2Params::new_primitive(salt, iterations)?;
        policy.check_bounded(&params, max_iterations)?;
        Ok(params)
      }

      /// Pre-compute the HMAC states of `password`.
      #[must_use]
      pub fn new(password: &[u8]) -> Self {
        Self::with_kernel($dispatch::compress_dispatch(), password)
      }

      /// Run the HMAC key schedule with `kernel`.
      #[inline(always)]
      fn with_kernel(kernel: $compress_ty, password: &[u8]) -> Self {
        let mut state = Self {
          inner_init: [0; 8],
          outer_init: [0; 8],
          compress: kernel,
        };
        let mut block = [0u8; $block_size_const];
        $digest_ty::load_hmac_key(kernel, password, &mut block);
        let compress = |state: &mut _, blocks: &[u8]| kernel.call(state, blocks);
        hmac_states(&mut block, $h0, compress, &mut state.inner_init, &mut state.outer_init);
        kernel.scrub();
        // The tail expression writes the caller's memory, and `state` then clears itself. A returned
        // `state` would leave its moved-from copy on the stack.
        Self { ..state }
      }

      /// Derive the output block for each item of `chunks`, and pass both to `sink`.
      #[inline(always)]
      fn derive_blocks<C>(
        &self,
        salt: &[u8],
        iterations: u32,
        chunks: impl Iterator<Item = C>,
        sink: impl FnMut(C, &[u8; $output_size_const]),
      ) {
        let kernel = self.compress;
        let compress = |state: &mut _, blocks: &[u8]| kernel.call(state, blocks);
        derive_blocks::<_, $block_size_const, $output_size_const, _>(
          (&self.inner_init, &self.outer_init),
          compress,
          salt,
          iterations,
          chunks,
          sink,
        );
        kernel.scrub();
      }

      /// Derive a key into `okm`.
      #[inline]
      pub fn derive(&self, salt: &[u8], iterations: u32, okm: &mut [u8]) -> Result<(), Pbkdf2Error> {
        crate::traits::ct::with_data_independent_timing(|| {
          if iterations == 0 {
            return Err(Pbkdf2Error::InvalidIterations);
          }
          if u32::try_from(okm.len().div_ceil($output_size_const)).is_err() {
            return Err(Pbkdf2Error::OutputTooLong);
          }
          self.derive_blocks(salt, iterations, okm.chunks_mut($output_size_const), |chunk, block| {
            if let Some(chunk) = chunk.as_mut_array() {
              *chunk = *block;
            } else {
              chunk.copy_from_slice(&block[..chunk.len()]);
            }
          });
          Ok(())
        })
      }

      /// Derive a key into `okm` using validated password parameters.
      #[inline]
      pub fn derive_with_params(&self, params: Pbkdf2Params<'_>, okm: &mut [u8]) -> Result<(), Pbkdf2Error> {
        self.derive(params.salt(), params.iterations(), okm)
      }

      /// Derive a key into a fixed-size array.
      pub fn derive_array<const N: usize>(&self, salt: &[u8], iterations: u32) -> Result<[u8; N], Pbkdf2Error> {
        let mut out = ZeroizingBytes::<N>::zeroed();
        self.derive(salt, iterations, out.as_mut_array())?;
        Ok(*out.as_array())
      }

      /// Derive a key into a fixed-size array using validated password
      /// parameters.
      pub fn derive_array_with_params<const N: usize>(&self, params: Pbkdf2Params<'_>) -> Result<[u8; N], Pbkdf2Error> {
        let mut out = ZeroizingBytes::<N>::zeroed();
        self.derive_with_params(params, out.as_mut_array())?;
        Ok(*out.as_array())
      }

      /// Verify `expected` after a full public-length comparison using the
      /// default password policy.
      ///
      /// Generated-code timing claims are configuration- and release-evidence-bound;
      /// see `ct.toml`.
      #[must_use = "password verification must be checked; a dropped Result silently accepts the wrong password"]
      pub fn verify(&self, salt: &[u8], iterations: u32, expected: &[u8]) -> Result<(), VerificationError> {
        self.verify_with_policy_bounded(
          salt,
          iterations,
          expected,
          &Self::DEFAULT_VERIFY_POLICY,
          Self::MAX_VERIFY_ITERATIONS,
        )
      }

      /// Verify `expected` under an explicit lower-bound policy and
      /// caller-selected verification work limit.
      ///
      /// Verification fails before derivation when
      /// `iterations * expected.len().div_ceil(OUTPUT_SIZE)` exceeds
      /// `max_iterations`.
      #[must_use = "password verification must be checked; a dropped Result silently accepts the wrong password"]
      pub fn verify_with_policy_bounded(
        &self,
        salt: &[u8],
        iterations: u32,
        expected: &[u8],
        policy: &Pbkdf2VerifyPolicy,
        max_iterations: u32,
      ) -> Result<(), VerificationError> {
        let params = Self::verification_params_bounded(salt, iterations, expected, policy, max_iterations)?;
        self.verify_primitive(params.salt(), params.iterations(), expected)
      }

      /// Validate stored-password parameters and bound total verification work.
      ///
      /// Each output block runs an `iterations`-long PRF chain, so the limit
      /// applies to `iterations * blocks`. The checked multiply avoids a
      /// variable-latency division in the verification path.
      fn verification_params_bounded<'a>(
        salt: &'a [u8],
        iterations: u32,
        expected: &[u8],
        policy: &Pbkdf2VerifyPolicy,
        max_iterations: u32,
      ) -> Result<Pbkdf2Params<'a>, VerificationError> {
        let params = Self::params_with_policy_bounded(salt, iterations, policy, max_iterations)
          .map_err(|_| VerificationError::new())?;
        let work = u64::try_from(expected.len().div_ceil($output_size_const))
          .ok()
          .and_then(|blocks| blocks.checked_mul(u64::from(params.iterations())));
        if work.is_some_and(|work| work <= u64::from(max_iterations)) {
          Ok(params)
        } else {
          Err(VerificationError::new())
        }
      }

      /// Verify `expected` against the derived key without password policy checks.
      ///
      /// This is the primitive/test-vector verification path. Stored password
      /// verification should use [`verify`](Self::verify),
      /// [`verify_with_policy_bounded`](Self::verify_with_policy_bounded), or
      /// [`verify_password`](Self::verify_password).
      #[must_use = "password verification must be checked; a dropped Result silently accepts the wrong password"]
      pub fn verify_primitive(&self, salt: &[u8], iterations: u32, expected: &[u8]) -> Result<(), VerificationError> {
        crate::traits::ct::with_data_independent_timing(|| {
          self.verify_primitive_unguarded(salt, iterations, expected)
        })
      }

      /// [`verify_primitive`](Self::verify_primitive) without the Arm DIT mode switch,
      /// so bounded proofs analyze only the verification arithmetic.
      fn verify_primitive_unguarded(&self, salt: &[u8], iterations: u32, expected: &[u8]) -> Result<(), VerificationError> {
        if iterations == 0 || expected.is_empty() {
          return Err(VerificationError::new());
        }
        if u32::try_from(expected.len().div_ceil($output_size_const)).is_err() {
          return Err(VerificationError::new());
        }

        let mut acc = 0u8;
        self.derive_blocks(salt, iterations, expected.chunks($output_size_const), |chunk, block| {
          for (a, b) in block.iter().zip(chunk) {
            acc |= a ^ b;
          }
        });

        if ct::opaque(acc) == 0 {
          Ok(())
        } else {
          Err(VerificationError::new())
        }
      }

      /// Derive a password key in one shot using the default password policy.
      ///
      /// Use [`derive_key_primitive`](Self::derive_key_primitive) for RFC test
      /// vectors, low-iteration protocol compatibility, or non-password PBKDF2
      /// primitive use.
      #[inline]
      pub fn derive_key(password: &[u8], salt: &[u8], iterations: u32, okm: &mut [u8]) -> Result<(), Pbkdf2Error> {
        let params = Self::params(salt, iterations)?;
        Self::derive_key_with_params(password, params, okm)
      }

      /// Derive a password key in one shot using validated parameters.
      #[inline]
      pub fn derive_key_with_params(
        password: &[u8],
        params: Pbkdf2Params<'_>,
        okm: &mut [u8],
      ) -> Result<(), Pbkdf2Error> {
        Self::derive_key_primitive(password, params.salt(), params.iterations(), okm)
      }

      /// Derive a key in one shot without password policy checks.
      ///
      /// This is the PBKDF2 primitive/test-vector path. Application password
      /// storage should use [`derive_key`](Self::derive_key) or
      /// [`derive_key_with_params`](Self::derive_key_with_params).
      #[inline]
      pub fn derive_key_primitive(password: &[u8], salt: &[u8], iterations: u32, okm: &mut [u8]) -> Result<(), Pbkdf2Error> {
        crate::traits::ct::with_data_independent_timing(|| {
          Self::new(password).derive(salt, iterations, okm)
        })
      }

      /// Derive a password key into a fixed-size array in one shot using the
      /// default password policy.
      #[inline]
      pub fn derive_key_array<const N: usize>(
        password: &[u8],
        salt: &[u8],
        iterations: u32,
      ) -> Result<[u8; N], Pbkdf2Error> {
        let params = Self::params(salt, iterations)?;
        Self::derive_key_array_with_params(password, params)
      }

      /// Derive a password key into a fixed-size array using validated
      /// parameters.
      #[inline]
      pub fn derive_key_array_with_params<const N: usize>(
        password: &[u8],
        params: Pbkdf2Params<'_>,
      ) -> Result<[u8; N], Pbkdf2Error> {
        Self::derive_key_array_primitive(password, params.salt(), params.iterations())
      }

      /// Derive a key into a fixed-size array in one shot without password
      /// policy checks.
      #[inline]
      pub fn derive_key_array_primitive<const N: usize>(
        password: &[u8],
        salt: &[u8],
        iterations: u32,
      ) -> Result<[u8; N], Pbkdf2Error> {
        Self::new(password).derive_array(salt, iterations)
      }

      /// Verify a password in one shot using the default password policy.
      #[inline]
      #[must_use = "password verification must be checked; a dropped Result silently accepts the wrong password"]
      pub fn verify_password(
        password: &[u8],
        salt: &[u8],
        iterations: u32,
        expected: &[u8],
      ) -> Result<(), VerificationError> {
        Self::verify_password_with_policy_bounded(
          password,
          salt,
          iterations,
          expected,
          &Self::DEFAULT_VERIFY_POLICY,
          Self::MAX_VERIFY_ITERATIONS,
        )
      }

      /// Verify a password in one shot under an explicit lower-bound policy
      /// and caller-selected verification work limit.
      ///
      /// Verification fails before derivation when
      /// `iterations * expected.len().div_ceil(OUTPUT_SIZE)` exceeds
      /// `max_iterations`.
      #[inline]
      #[must_use = "password verification must be checked; a dropped Result silently accepts the wrong password"]
      pub fn verify_password_with_policy_bounded(
        password: &[u8],
        salt: &[u8],
        iterations: u32,
        expected: &[u8],
        policy: &Pbkdf2VerifyPolicy,
        max_iterations: u32,
      ) -> Result<(), VerificationError> {
        let params = Self::verification_params_bounded(salt, iterations, expected, policy, max_iterations)?;
        Self::new(password).verify_primitive(params.salt(), params.iterations(), expected)
      }

      /// Verify a password in one shot without password policy checks.
      ///
      /// This is the primitive/test-vector verification path. Stored password
      /// verification should use [`verify_password`](Self::verify_password) or
      /// [`verify_password_with_policy_bounded`](Self::verify_password_with_policy_bounded).
      #[inline]
      #[must_use = "password verification must be checked; a dropped Result silently accepts the wrong password"]
      pub fn verify_password_primitive(
        password: &[u8],
        salt: &[u8],
        iterations: u32,
        expected: &[u8],
      ) -> Result<(), VerificationError> {
        crate::traits::ct::with_data_independent_timing(|| {
          Self::new(password).verify_primitive(salt, iterations, expected)
        })
      }

    }

    impl Drop for $name {
      fn drop(&mut self) {
        ct::zeroize_words_no_fence(&mut self.inner_init);
        ct::zeroize_words(&mut self.outer_init);
      }
    }
  };
}

// ─── PBKDF2-HMAC-SHA256 ────────────────────────────────────────────────────

define_pbkdf2_sha2! {
  /// PBKDF2-HMAC-SHA256 key derivation (RFC 2898).
  ///
  /// Pre-computes the HMAC-SHA256 prefix states from the password so that
  /// subsequent `derive` and `verify` calls run the iteration loop directly
  /// against the SHA-256 compress function with no per-iteration overhead.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use rscrypto::Pbkdf2Sha256;
  ///
  /// // Derive a 32-byte key
  /// let dk = Pbkdf2Sha256::derive_key_array::<32>(b"password", b"salt-16-bytes!!!", 600_000)?;
  ///
  /// // Re-use pre-computed state for multiple operations
  /// let state = Pbkdf2Sha256::new(b"password");
  /// let params = Pbkdf2Sha256::params(b"salt-16-bytes!!!", 600_000)?;
  /// let dk2 = state.derive_array_with_params::<32>(params)?;
  /// assert_eq!(dk, dk2);
  ///
  /// // Verify
  /// assert!(state.verify(params.salt(), params.iterations(), &dk).is_ok());
  /// # Ok::<(), rscrypto::auth::Pbkdf2Error>(())
  /// ```
  Pbkdf2Sha256 {
    output_size_const: SHA256_OUTPUT_SIZE,
    block_size_const: SHA256_BLOCK_SIZE,
    compress_ty: Sha256KernelId,
    digest_ty: Sha256,
    h0: SHA256_H0,
    dispatch: sha256_dispatch,
    word_ty: u32,
    recommended_iterations: 600_000,
  }
}

// ─── PBKDF2-HMAC-SHA512 ────────────────────────────────────────────────────

define_pbkdf2_sha2! {
  /// PBKDF2-HMAC-SHA512 key derivation (RFC 2898).
  ///
  /// Pre-computes the HMAC-SHA512 prefix states from the password so that
  /// subsequent `derive` and `verify` calls run the iteration loop directly
  /// against the SHA-512 compress function with no per-iteration overhead.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use rscrypto::Pbkdf2Sha512;
  ///
  /// let dk = Pbkdf2Sha512::derive_key_array::<64>(b"password", b"salt-16-bytes!!!", 220_000)?;
  /// assert!(Pbkdf2Sha512::verify_password(b"password", b"salt-16-bytes!!!", 220_000, &dk).is_ok());
  /// # Ok::<(), rscrypto::auth::Pbkdf2Error>(())
  /// ```
  Pbkdf2Sha512 {
    output_size_const: SHA512_OUTPUT_SIZE,
    block_size_const: SHA512_BLOCK_SIZE,
    compress_ty: Sha512KernelId,
    digest_ty: Sha512,
    h0: SHA512_H0,
    dispatch: sha512_dispatch,
    word_ty: u64,
    recommended_iterations: 220_000,
  }
}

/// Compute `F(Password, Salt, c, i)` of RFC 8018 section 5.2 for each item of `chunks`, and pass both
/// to `sink`. `inner_init` and `outer_init` are the HMAC states of the password.
#[inline(always)]
fn derive_blocks<W, const BLOCK: usize, const OUTPUT: usize, C>(
  (inner_init, outer_init): (&[W; 8], &[W; 8]),
  compress: impl Fn(&mut [W; 8], &[u8]),
  salt: &[u8],
  iterations: u32,
  chunks: impl Iterator<Item = C>,
  mut sink: impl FnMut(C, &[u8; OUTPUT]),
) where
  W: Sha2Word + ct::WordZero + BitXorAssign,
{
  // Hash the whole blocks of the salt once. `first` ends the first message: the rest of the salt, the
  // block index, and the padding. The index moves into it for each output block.
  let (salt_blocks, salt_rest) = salt.as_chunks::<BLOCK>();
  let mut salted = *inner_init;
  if !salt_blocks.is_empty() {
    compress(&mut salted, salt_blocks.as_flattened());
  }
  let index = salt_rest.len()..salt_rest.len().strict_add(4);
  let mut first = [[0u8; BLOCK]; 2];
  let first_blocks = if index.end < BLOCK.strict_sub(BLOCK / 8) { 1 } else { 2 };
  let first = first[..first_blocks].as_flattened_mut();
  first[..salt_rest.len()].copy_from_slice(salt_rest);
  first[index.end] = 0x80;
  let first_bits = (BLOCK as u64).strict_add(salt.len() as u64).strict_add(4).strict_mul(8);
  let length_at = first.len().strict_sub(8);
  first[length_at..].copy_from_slice(&first_bits.to_be_bytes());

  // The message of every later hash is one digest.
  let mut block = [0u8; BLOCK];
  pad_digest_block::<BLOCK, OUTPUT>(&mut block);

  let mut state = salted;
  let mut sum = salted;
  let mut output = [0u8; OUTPUT];
  for (number, chunk) in (1u32..=u32::MAX).zip(chunks) {
    first[index.clone()].copy_from_slice(&number.to_be_bytes());
    state = salted;
    compress(&mut state, first);
    W::write_digest::<OUTPUT>(&state, &mut block.as_chunks_mut::<OUTPUT>().0[0]);
    state = *outer_init;
    compress(&mut state, &block);
    sum = state;
    for _ in 1..iterations {
      W::write_digest::<OUTPUT>(&state, &mut block.as_chunks_mut::<OUTPUT>().0[0]);
      state = *inner_init;
      compress(&mut state, &block);
      W::write_digest::<OUTPUT>(&state, &mut block.as_chunks_mut::<OUTPUT>().0[0]);
      state = *outer_init;
      compress(&mut state, &block);
      // The opaque reference keeps the sum in its own memory, so no copy is spilled across a
      // compression.
      for (sum, word) in core::hint::black_box(&mut sum).iter_mut().zip(state) {
        *sum ^= word;
      }
    }
    W::write_digest(&sum, &mut output);
    sink(chunk, &output);
  }

  ct::zeroize_words_no_fence(&mut salted);
  ct::zeroize_words_no_fence(&mut state);
  ct::zeroize_words_no_fence(&mut sum);
  ct::zeroize_no_fence(&mut block);
  ct::zeroize(&mut output);
}

#[cfg(test)]
mod tests {
  use alloc::vec;

  use super::*;

  // ── RFC 7914 §11 PBKDF2-HMAC-SHA256 test vectors ──────────────────────

  #[test]
  fn rfc7914_sha256_vector_1() {
    let mut dk = [0u8; 64];
    Pbkdf2Sha256::derive_key_primitive(b"passwd", b"salt", 1, &mut dk).expect("RFC 7914 vector parameters are valid");
    assert_eq!(
      dk,
      [
        0x55, 0xac, 0x04, 0x6e, 0x56, 0xe3, 0x08, 0x9f, 0xec, 0x16, 0x91, 0xc2, 0x25, 0x44, 0xb6, 0x05, 0xf9, 0x41,
        0x85, 0x21, 0x6d, 0xde, 0x04, 0x65, 0xe6, 0x8b, 0x9d, 0x57, 0xc2, 0x0d, 0xac, 0xbc, 0x49, 0xca, 0x9c, 0xcc,
        0xf1, 0x79, 0xb6, 0x45, 0x99, 0x16, 0x64, 0xb3, 0x9d, 0x77, 0xef, 0x31, 0x7c, 0x71, 0xb8, 0x45, 0xb1, 0xe3,
        0x0b, 0xd5, 0x09, 0x11, 0x20, 0x41, 0xd3, 0xa1, 0x97, 0x83,
      ]
    );
  }

  #[cfg(not(miri))]
  #[test]
  fn rfc7914_sha256_vector_2() {
    let mut dk = [0u8; 64];
    Pbkdf2Sha256::derive_key_primitive(b"Password", b"NaCl", 80000, &mut dk)
      .expect("RFC 7914 vector parameters are valid");
    assert_eq!(
      dk,
      [
        0x4d, 0xdc, 0xd8, 0xf6, 0x0b, 0x98, 0xbe, 0x21, 0x83, 0x0c, 0xee, 0x5e, 0xf2, 0x27, 0x01, 0xf9, 0x64, 0x1a,
        0x44, 0x18, 0xd0, 0x4c, 0x04, 0x14, 0xae, 0xff, 0x08, 0x87, 0x6b, 0x34, 0xab, 0x56, 0xa1, 0xd4, 0x25, 0xa1,
        0x22, 0x58, 0x33, 0x54, 0x9a, 0xdb, 0x84, 0x1b, 0x51, 0xc9, 0xb3, 0x17, 0x6a, 0x27, 0x2b, 0xde, 0xbb, 0xa1,
        0xd0, 0x78, 0x47, 0x8f, 0x62, 0xb3, 0x97, 0xf3, 0x3c, 0x8d,
      ]
    );
  }

  // ── Oracle: RustCrypto PBKDF2 primitive ────────────────────────────────

  fn oracle_sha256(password: &[u8], salt: &[u8], iterations: u32, out: &mut [u8]) {
    pbkdf2::pbkdf2_hmac::<sha2::Sha256>(password, salt, iterations, out);
  }

  fn oracle_sha512(password: &[u8], salt: &[u8], iterations: u32, out: &mut [u8]) {
    pbkdf2::pbkdf2_hmac::<sha2::Sha512>(password, salt, iterations, out);
  }

  #[test]
  fn sha256_matches_oracle() {
    let cases: &[(&[u8], &[u8], u32, usize)] = cfg_select! {
      miri => &[
        (b"password", b"salt", 1, 32),
        (b"password", b"salt", 2, 32),
        (b"password", b"salt", 16, 64),
        (b"", b"", 1, 32),
        (b"p", b"s", 1, 1),
        (b"password", b"salt", 1, 96),
        (&[0xAA; 100], b"salt", 1, 32),
        (b"password", &[0xBB; 200], 1, 32),
        (&[0xCC; 128], b"salt", 1, 32),
      ],
      _ => {
        &[
          (b"password", b"salt", 1, 32),
          (b"password", b"salt", 2, 32),
          (b"password", b"salt", 4096, 32),
          (b"password", b"salt", 1, 64),
          (b"password", b"salt", 100, 64),
          (b"", b"salt", 1, 32),
          (b"password", b"", 1, 32),
          (b"", b"", 1, 32),
          (b"p", b"s", 1, 1),
          (b"password", b"salt", 1, 20),
          (b"password", b"salt", 1, 48),
          (b"password", b"salt", 1, 96),
          (b"password", b"salt", 1, 128),
          // Long salt (multi-block inner hash for U1)
          (&[0xAA; 100], b"salt", 1, 32),
          // Long salt spanning SHA-256 blocks
          (b"password", &[0xBB; 200], 1, 32),
          // Key longer than block size (hashed first)
          (&[0xCC; 128], b"salt", 1, 32),
        ]
      }
    };

    for &(password, salt, iterations, dk_len) in cases {
      let mut expected = vec![0u8; dk_len];
      oracle_sha256(password, salt, iterations, &mut expected);

      let mut actual = vec![0u8; dk_len];
      Pbkdf2Sha256::derive_key_primitive(password, salt, iterations, &mut actual)
        .expect("oracle case parameters are valid");

      assert_eq!(
        actual,
        expected,
        "SHA-256 mismatch: pw_len={} salt_len={} c={} dk_len={}",
        password.len(),
        salt.len(),
        iterations,
        dk_len,
      );
    }
  }

  #[test]
  fn sha512_matches_oracle() {
    let cases: &[(&[u8], &[u8], u32, usize)] = cfg_select! {
      miri => &[
        (b"password", b"salt", 1, 64),
        (b"password", b"salt", 2, 64),
        (b"password", b"salt", 16, 128),
        (b"", b"", 1, 64),
        (b"p", b"s", 1, 1),
        (b"password", b"salt", 1, 192),
        (b"password", &[0xBB; 200], 1, 64),
        (&[0xCC; 200], b"salt", 1, 64),
      ],
      _ => {
        &[
          (b"password", b"salt", 1, 64),
          (b"password", b"salt", 2, 64),
          (b"password", b"salt", 4096, 64),
          (b"password", b"salt", 1, 128),
          (b"password", b"salt", 100, 128),
          (b"", b"salt", 1, 64),
          (b"password", b"", 1, 64),
          (b"", b"", 1, 64),
          (b"p", b"s", 1, 1),
          (b"password", b"salt", 1, 20),
          (b"password", b"salt", 1, 48),
          (b"password", b"salt", 1, 96),
          (b"password", b"salt", 1, 192),
          // Long salt
          (b"password", &[0xBB; 200], 1, 64),
          // Key longer than block size
          (&[0xCC; 200], b"salt", 1, 64),
        ]
      }
    };

    for &(password, salt, iterations, dk_len) in cases {
      let mut expected = vec![0u8; dk_len];
      oracle_sha512(password, salt, iterations, &mut expected);

      let mut actual = vec![0u8; dk_len];
      Pbkdf2Sha512::derive_key_primitive(password, salt, iterations, &mut actual)
        .expect("oracle case parameters are valid");

      assert_eq!(
        actual,
        expected,
        "SHA-512 mismatch: pw_len={} salt_len={} c={} dk_len={}",
        password.len(),
        salt.len(),
        iterations,
        dk_len,
      );
    }
  }

  // ── Verify ────────────────────────────────────────────────────────────

  #[test]
  fn sha256_verify_correct_password() {
    let dk = Pbkdf2Sha256::derive_key_array_primitive::<32>(b"password", b"salt", 100)
      .expect("test derivation parameters are valid");
    Pbkdf2Sha256::verify_password_primitive(b"password", b"salt", 100, &dk)
      .expect("matching PBKDF2-SHA256 output must verify");
  }

  #[test]
  fn sha256_verify_wrong_password() {
    let dk = Pbkdf2Sha256::derive_key_array_primitive::<32>(b"password", b"salt", 100)
      .expect("test derivation parameters are valid");
    assert!(Pbkdf2Sha256::verify_password_primitive(b"wrong", b"salt", 100, &dk).is_err());
  }

  #[test]
  fn sha256_verify_wrong_salt() {
    let dk = Pbkdf2Sha256::derive_key_array_primitive::<32>(b"password", b"salt", 100)
      .expect("test derivation parameters are valid");
    assert!(Pbkdf2Sha256::verify_password_primitive(b"password", b"wrong", 100, &dk).is_err());
  }

  #[test]
  fn sha256_verify_wrong_iterations() {
    let dk = Pbkdf2Sha256::derive_key_array_primitive::<32>(b"password", b"salt", 100)
      .expect("test derivation parameters are valid");
    assert!(Pbkdf2Sha256::verify_password_primitive(b"password", b"salt", 101, &dk).is_err());
  }

  #[test]
  fn sha512_verify_correct_password() {
    let dk = Pbkdf2Sha512::derive_key_array_primitive::<64>(b"password", b"salt", 100)
      .expect("test derivation parameters are valid");
    Pbkdf2Sha512::verify_password_primitive(b"password", b"salt", 100, &dk)
      .expect("matching PBKDF2-SHA512 output must verify");
  }

  #[test]
  fn sha512_verify_wrong_password() {
    let dk = Pbkdf2Sha512::derive_key_array_primitive::<64>(b"password", b"salt", 100)
      .expect("test derivation parameters are valid");
    assert!(Pbkdf2Sha512::verify_password_primitive(b"wrong", b"salt", 100, &dk).is_err());
  }

  // ── Error paths ───────────────────────────────────────────────────────

  #[test]
  fn sha256_zero_iterations_error() {
    let mut dk = [0u8; 32];
    assert_eq!(
      Pbkdf2Sha256::derive_key_primitive(b"pw", b"salt", 0, &mut dk),
      Err(Pbkdf2Error::InvalidIterations)
    );
  }

  #[test]
  fn sha256_default_password_policy_rejects_weak_params() {
    let strong_salt = [0xA5; Pbkdf2Sha256::MIN_SALT_LEN];
    let mut empty = [];

    assert_eq!(
      Pbkdf2Sha256::derive_key(
        b"pw",
        &strong_salt,
        Pbkdf2Sha256::MIN_RECOMMENDED_ITERATIONS.strict_sub(1),
        &mut empty,
      ),
      Err(Pbkdf2Error::WeakIterations)
    );
    assert_eq!(
      Pbkdf2Sha256::derive_key(
        b"pw",
        &strong_salt[..Pbkdf2Sha256::MIN_SALT_LEN.strict_sub(1)],
        Pbkdf2Sha256::MIN_RECOMMENDED_ITERATIONS,
        &mut empty,
      ),
      Err(Pbkdf2Error::SaltTooShort)
    );
    Pbkdf2Sha256::derive_key(
      b"pw",
      &strong_salt,
      Pbkdf2Sha256::MIN_RECOMMENDED_ITERATIONS,
      &mut empty,
    )
    .expect("the default PBKDF2-SHA256 policy must accept its minimums");
    assert!(
      Pbkdf2Sha256::verify_password(
        b"pw",
        &strong_salt,
        Pbkdf2Sha256::MIN_RECOMMENDED_ITERATIONS.strict_sub(1),
        &[0u8; 32],
      )
      .is_err()
    );
  }

  #[test]
  fn pbkdf2_params_can_use_explicit_policy_for_migrations() {
    let policy = Pbkdf2VerifyPolicy::new(1, 0);
    let params =
      Pbkdf2Sha256::params_with_policy(b"", 1, &policy).expect("the explicit migration policy permits these inputs");
    assert_eq!(params.salt(), b"");
    assert_eq!(params.iterations(), 1);

    let mut empty = [];
    Pbkdf2Sha256::derive_key_with_params(b"pw", params, &mut empty)
      .expect("validated migration parameters permit empty output");
  }

  #[test]
  fn password_verification_limits_attacker_controlled_iterations_before_hmac_work() {
    let policy = Pbkdf2VerifyPolicy::new(1, 0);

    for iterations in [
      Pbkdf2Sha256::MAX_VERIFY_ITERATIONS.strict_sub(1),
      Pbkdf2Sha256::MAX_VERIFY_ITERATIONS,
    ] {
      let params =
        Pbkdf2Sha256::params_with_policy_bounded(b"", iterations, &policy, Pbkdf2Sha256::MAX_VERIFY_ITERATIONS)
          .expect("iterations at or below the verification limit are valid");
      assert!(policy.allows_bounded(&params, Pbkdf2Sha256::MAX_VERIFY_ITERATIONS));
    }
    let excessive_sha256 = Pbkdf2Sha256::MAX_VERIFY_ITERATIONS.strict_add(1);
    let lower_bound_only = Pbkdf2Sha256::params_with_policy(b"", excessive_sha256, &policy)
      .expect("the lower-bound-only policy has no upper iteration limit");
    assert!(policy.allows(&lower_bound_only));
    assert!(!policy.allows_bounded(&lower_bound_only, Pbkdf2Sha256::MAX_VERIFY_ITERATIONS));
    assert_eq!(
      Pbkdf2Sha256::params_with_policy_bounded(b"", excessive_sha256, &policy, Pbkdf2Sha256::MAX_VERIFY_ITERATIONS,),
      Err(Pbkdf2Error::ExcessiveIterations)
    );

    // Without the limit, `u32::MAX` iterations outlast the nextest termination.
    assert!(
      Pbkdf2Sha256::new(b"pw")
        .verify_with_policy_bounded(b"", u32::MAX, &[0], &policy, Pbkdf2Sha256::MAX_VERIFY_ITERATIONS)
        .is_err()
    );

    for iterations in [
      Pbkdf2Sha512::MAX_VERIFY_ITERATIONS.strict_sub(1),
      Pbkdf2Sha512::MAX_VERIFY_ITERATIONS,
    ] {
      let params =
        Pbkdf2Sha512::params_with_policy_bounded(b"", iterations, &policy, Pbkdf2Sha512::MAX_VERIFY_ITERATIONS)
          .expect("iterations at or below the verification limit are valid");
      assert!(policy.allows_bounded(&params, Pbkdf2Sha512::MAX_VERIFY_ITERATIONS));
    }
    let excessive_sha512 = Pbkdf2Sha512::MAX_VERIFY_ITERATIONS.strict_add(1);
    let lower_bound_only = Pbkdf2Sha512::params_with_policy(b"", excessive_sha512, &policy)
      .expect("the lower-bound-only policy has no upper iteration limit");
    assert!(policy.allows(&lower_bound_only));
    assert!(!policy.allows_bounded(&lower_bound_only, Pbkdf2Sha512::MAX_VERIFY_ITERATIONS));
    assert_eq!(
      Pbkdf2Sha512::params_with_policy_bounded(b"", excessive_sha512, &policy, Pbkdf2Sha512::MAX_VERIFY_ITERATIONS,),
      Err(Pbkdf2Error::ExcessiveIterations)
    );

    // Without the limit, `u32::MAX` iterations outlast the nextest termination.
    assert!(
      Pbkdf2Sha512::new(b"pw")
        .verify_with_policy_bounded(b"", u32::MAX, &[0], &policy, Pbkdf2Sha512::MAX_VERIFY_ITERATIONS)
        .is_err()
    );
  }

  #[test]
  fn password_verification_limits_total_block_work_before_hmac_work() {
    let policy = Pbkdf2VerifyPolicy::new(1, 0);

    macro_rules! assert_block_work_limit {
      ($pbkdf2:ty, $output_size:expr) => {{
        // Three iterations over two blocks is six units of work.
        let max_work = 6;
        let mut at_limit = vec![0u8; 2 * $output_size];
        <$pbkdf2>::derive_key_primitive(b"pw", b"salt", 3, &mut at_limit).expect("work-limit fixture derives");
        let mut over_limit = vec![0u8; 2 * $output_size + 1];
        <$pbkdf2>::derive_key_primitive(b"pw", b"salt", 3, &mut over_limit).expect("work-limit fixture derives");

        let state = <$pbkdf2>::new(b"pw");
        assert!(
          state
            .verify_with_policy_bounded(b"salt", 3, &at_limit, &policy, max_work)
            .is_ok()
        );
        assert!(
          <$pbkdf2>::verify_password_with_policy_bounded(b"pw", b"salt", 3, &at_limit, &policy, max_work).is_ok()
        );

        // A correct key fails once its third block exceeds the work limit.
        assert!(
          state
            .verify_with_policy_bounded(b"salt", 3, &over_limit, &policy, max_work)
            .is_err()
        );
        assert!(
          <$pbkdf2>::verify_password_with_policy_bounded(b"pw", b"salt", 3, &over_limit, &policy, max_work).is_err()
        );

        // At the default per-block limit, a second block is already excessive. Without the check
        // before HMAC work, 4096 blocks at that limit outlast the nextest termination.
        assert!(
          state
            .verify_with_policy_bounded(
              b"salt",
              <$pbkdf2>::MAX_VERIFY_ITERATIONS,
              &vec![0; 4096 * $output_size],
              &policy,
              <$pbkdf2>::MAX_VERIFY_ITERATIONS,
            )
            .is_err()
        );
      }};
    }

    assert_block_work_limit!(Pbkdf2Sha256, Pbkdf2Sha256::OUTPUT_SIZE);
    assert_block_work_limit!(Pbkdf2Sha512, Pbkdf2Sha512::OUTPUT_SIZE);
  }

  #[test]
  fn sha512_zero_iterations_error() {
    let mut dk = [0u8; 64];
    assert_eq!(
      Pbkdf2Sha512::derive_key_primitive(b"pw", b"salt", 0, &mut dk),
      Err(Pbkdf2Error::InvalidIterations)
    );
  }

  #[test]
  fn sha256_empty_output_ok() {
    Pbkdf2Sha256::derive_key_primitive(b"pw", b"salt", 1, &mut []).expect("PBKDF2-SHA256 permits empty output");
  }

  #[test]
  fn sha512_empty_output_ok() {
    Pbkdf2Sha512::derive_key_primitive(b"pw", b"salt", 1, &mut []).expect("PBKDF2-SHA512 permits empty output");
  }

  #[test]
  fn sha256_verify_zero_iterations() {
    assert!(Pbkdf2Sha256::verify_password_primitive(b"pw", b"salt", 0, &[0u8; 32]).is_err());
  }

  #[test]
  fn sha256_verify_empty_expected() {
    assert!(Pbkdf2Sha256::verify_password_primitive(b"pw", b"salt", 1, &[]).is_err());
  }

  #[test]
  fn sha256_verify_password_covers_output_lengths_and_mismatch_positions() {
    let password = [0xA5; 97];
    let salt = [0x5A; 200];
    let output_lengths = cfg_select! {
      miri => [1usize, 2, 31, 32, 33, 63, 64, 65, 95, 96].into_iter(),
      _ => 1..=96,
    };

    for out_len in output_lengths {
      let mut expected = vec![0u8; out_len];
      Pbkdf2Sha256::derive_key_primitive(&password, &salt, 2, &mut expected)
        .expect("coverage case parameters are valid");
      Pbkdf2Sha256::verify_password_primitive(&password, &salt, 2, &expected)
        .expect("matching PBKDF2-SHA256 output must verify");

      let mut wrong_first = expected.clone();
      wrong_first[0] ^= 1;
      assert!(Pbkdf2Sha256::verify_password_primitive(&password, &salt, 2, &wrong_first).is_err());

      let mut wrong_last = expected.clone();
      let last = wrong_last.len().strict_sub(1);
      wrong_last[last] ^= 1;
      assert!(Pbkdf2Sha256::verify_password_primitive(&password, &salt, 2, &wrong_last).is_err());
    }
  }

  #[test]
  fn sha512_verify_password_covers_output_lengths_and_mismatch_positions() {
    let password = [0x3C; 193];
    let salt = [0xC3; 260];
    let output_lengths = cfg_select! {
      miri => [1usize, 2, 63, 64, 65, 127, 128, 129, 191, 192].into_iter(),
      _ => 1..=192,
    };

    for out_len in output_lengths {
      let mut expected = vec![0u8; out_len];
      Pbkdf2Sha512::derive_key_primitive(&password, &salt, 2, &mut expected)
        .expect("coverage case parameters are valid");
      Pbkdf2Sha512::verify_password_primitive(&password, &salt, 2, &expected)
        .expect("matching PBKDF2-SHA512 output must verify");

      let mut wrong_first = expected.clone();
      wrong_first[0] ^= 1;
      assert!(Pbkdf2Sha512::verify_password_primitive(&password, &salt, 2, &wrong_first).is_err());

      let mut wrong_last = expected.clone();
      let last = wrong_last.len().strict_sub(1);
      wrong_last[last] ^= 1;
      assert!(Pbkdf2Sha512::verify_password_primitive(&password, &salt, 2, &wrong_last).is_err());
    }
  }

  // ── Streaming state reuse ─────────────────────────────────────────────

  #[test]
  fn sha256_state_reuse_matches_oneshot() {
    let state = Pbkdf2Sha256::new(b"password");
    let dk1 = state
      .derive_array::<32>(b"salt1", 100)
      .expect("first state-reuse derivation parameters are valid");
    let dk2 = state
      .derive_array::<32>(b"salt2", 100)
      .expect("second state-reuse derivation parameters are valid");

    let oneshot1 = Pbkdf2Sha256::derive_key_array_primitive::<32>(b"password", b"salt1", 100)
      .expect("first one-shot derivation parameters are valid");
    let oneshot2 = Pbkdf2Sha256::derive_key_array_primitive::<32>(b"password", b"salt2", 100)
      .expect("second one-shot derivation parameters are valid");

    assert_eq!(dk1, oneshot1);
    assert_eq!(dk2, oneshot2);
    assert_ne!(dk1, dk2);
  }

  // ── c=1 edge case ─────────────────────────────────────────────────────

  #[test]
  fn sha256_single_iteration() {
    let mut expected = [0u8; 32];
    oracle_sha256(b"pw", b"salt", 1, &mut expected);
    let actual = Pbkdf2Sha256::derive_key_array_primitive::<32>(b"pw", b"salt", 1)
      .expect("single-iteration PBKDF2-SHA256 parameters are valid");
    assert_eq!(actual, expected);
  }

  #[test]
  fn sha512_single_iteration() {
    let mut expected = [0u8; 64];
    oracle_sha512(b"pw", b"salt", 1, &mut expected);
    let actual = Pbkdf2Sha512::derive_key_array_primitive::<64>(b"pw", b"salt", 1)
      .expect("single-iteration PBKDF2-SHA512 parameters are valid");
    assert_eq!(actual, expected);
  }

  // ── Every kernel against the oracle ───────────────────────────────────

  use crate::hashes::crypto::{
    sha256::{kernel_test::ALL as SHA256_KERNELS, kernels::required_caps as sha256_required_caps},
    sha512::{kernel_test::ALL as SHA512_KERNELS, kernels::required_caps as sha512_required_caps},
  };

  /// The salt lengths surround each padding edge of the block that ends the first message. The output
  /// ends in a partial block after two whole ones, so the index moves and the last block is cut.
  macro_rules! kernel_test {
    ($name:ident, $pbkdf2:ident, $oracle:ident, $kernels:ident, $required_caps:ident, $block:ident) => {
      #[test]
      fn $name() {
        let caps = crate::platform::caps();
        for &kernel in $kernels
          .iter()
          .filter(|&&kernel| caps.has($required_caps(kernel)))
        {
          for password_len in [0, 9, $block, $block + 1] {
            let password = vec![0xCC; password_len];
            let state = $pbkdf2::with_kernel(kernel, &password);
            for salt_len in [
              0,
              16,
              $block - 21,
              $block - 20,
              $block - 13,
              $block - 12,
              $block - 1,
              $block,
              3 * $block - 20,
            ] {
              let salt = vec![0xBB; salt_len];
              for iterations in [1, 2, 5] {
                let mut expected = vec![0u8; 2 * $pbkdf2::OUTPUT_SIZE + 1];
                $oracle(&password, &salt, iterations, &mut expected);
                let mut actual = vec![0u8; expected.len()];
                state
                  .derive(&salt, iterations, &mut actual)
                  .expect("kernel case parameters are valid");
                assert_eq!(
                  actual, expected,
                  "{kernel:?} password={password_len} salt={salt_len} iterations={iterations}"
                );
              }
            }
          }
        }
      }
    };
  }

  kernel_test!(
    sha256_kernels_match_oracle,
    Pbkdf2Sha256,
    oracle_sha256,
    SHA256_KERNELS,
    sha256_required_caps,
    SHA256_BLOCK_SIZE
  );
  kernel_test!(
    sha512_kernels_match_oracle,
    Pbkdf2Sha512,
    oracle_sha512,
    SHA512_KERNELS,
    sha512_required_caps,
    SHA512_BLOCK_SIZE
  );
}
