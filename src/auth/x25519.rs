//! X25519 Diffie-Hellman key exchange (RFC 7748).
//!
//! # Quick Start
//!
//! ```rust
//! use rscrypto::{X25519PublicKey, X25519SecretKey};
//!
//! let alice = X25519SecretKey::from_bytes([7u8; X25519SecretKey::LENGTH]);
//! let bob = X25519SecretKey::from_bytes([9u8; X25519SecretKey::LENGTH]);
//!
//! let alice_public = alice.public_key();
//! let bob_public = bob.public_key();
//!
//! let alice_shared = alice.diffie_hellman(&bob_public)?;
//! let bob_shared = bob.diffie_hellman(&alice_public)?;
//!
//! assert!(alice_shared.ct_eq(&bob_shared).declassify());
//! assert_eq!(alice_public.as_bytes().len(), X25519PublicKey::LENGTH);
//! # Ok::<(), rscrypto::auth::X25519Error>(())
//! ```
//!
//! # Post-Quantum Migration
//!
//! X25519 is a classical key-exchange primitive. For systems with a
//! long-lived confidentiality requirement, plan a hybrid migration path
//! instead of treating X25519 as the end state. The repository roadmap
//! tracks `ML-KEM` as the post-quantum key-establishment direction.

use core::{
  fmt,
  hash::{Hash, Hasher},
};

use crate::{SecretBytes, backend::stack::private_operation, secret::ZeroizingBytes, traits::ct};

const POINT_LENGTH: usize = 32;
/// Eight-byte words of dead stack that each private-key operation overwrites.
const STACK_SCRUB_WORDS: usize = cfg_select! {
  target_pointer_width = "64" => 448,
  _ => 256,
};
const BASEPOINT_BYTES: [u8; POINT_LENGTH] = {
  let mut bytes = [0u8; POINT_LENGTH];
  bytes[0] = 9;
  bytes
};

#[cfg(all(
  target_arch = "aarch64",
  any(target_os = "macos", target_os = "linux"),
  not(feature = "portable-only"),
  not(miri)
))]
mod aarch64_asm;
#[cfg(any(
  test,
  not(any(
    all(
      target_arch = "aarch64",
      any(target_os = "macos", target_os = "linux"),
      not(feature = "portable-only"),
      not(miri)
    ),
    all(
      target_arch = "x86_64",
      any(target_os = "linux", target_os = "windows"),
      not(feature = "portable-only"),
      not(miri)
    )
  ))
))]
mod portable;
#[cfg(all(
  target_arch = "x86_64",
  any(target_os = "linux", target_os = "windows"),
  not(feature = "portable-only"),
  not(miri)
))]
mod x86_64_asm;

// The selected backend: each provides `x25519(scalar, point)` and `x25519_base(scalar)`
// on the encoded bytes, with RFC 7748 clamping and u-coordinate decoding.
cfg_select! {
  all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux"),
    not(feature = "portable-only"),
    not(miri)
  ) => {
    use aarch64_asm as backend;
  }
  all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows"),
    not(feature = "portable-only"),
    not(miri)
  ) => {
    use x86_64_asm as backend;
  }
  _ => {
    use portable as backend;
  }
}

define_unit_error! {
  /// X25519 key agreement failed because the derived secret was all-zero.
  ///
  /// This occurs when the peer input is a low-order point. RFC 7748 allows
  /// implementations to detect this by OR-ing the shared secret bytes together
  /// and aborting if the result is zero.
  pub struct X25519Error;
  "x25519 shared secret is all-zero"
}

/// X25519 secret scalar bytes.
pub struct X25519SecretKey([u8; Self::LENGTH]);

// SAFETY: the pattern below names the one field, a byte array.
#[cfg(feature = "x-wing")]
unsafe impl crate::backend::zeroed::Zeroed for X25519SecretKey {}
#[cfg(feature = "x-wing")]
const _: fn(&X25519SecretKey) = |X25519SecretKey(bytes)| crate::backend::zeroed::fields(bytes);

impl X25519SecretKey {
  /// Secret key length in bytes.
  pub const LENGTH: usize = POINT_LENGTH;

  /// Compare two secret keys without exposing a branchable boolean.
  #[inline]
  pub fn ct_eq(&self, other: &Self) -> ct::CtDecision {
    ct::fixed_eq(&self.0, &other.0)
  }

  /// Construct a secret key from its byte representation.
  #[inline]
  #[must_use]
  pub const fn from_bytes(bytes: [u8; Self::LENGTH]) -> Self {
    Self(bytes)
  }

  /// Explicitly extract the secret key bytes into a zeroizing wrapper.
  #[inline]
  #[must_use]
  pub fn expose_secret(&self) -> SecretBytes<{ Self::LENGTH }> {
    SecretBytes::new(self.0)
  }

  /// Explicitly duplicate this secret key.
  #[inline]
  #[must_use]
  pub const fn duplicate_secret(&self) -> Self {
    Self(self.0)
  }

  /// Borrow the secret key bytes.
  #[inline]
  #[must_use]
  pub const fn as_bytes(&self) -> &[u8; Self::LENGTH] {
    &self.0
  }

  /// Borrow the secret key bytes mutably, so that X-Wing and HPKE write a
  /// derived key in place and leave no moved copy.
  #[cfg(any(feature = "x-wing", all(feature = "hpke", feature = "aes-gcm")))]
  pub(crate) const fn as_mut_bytes(&mut self) -> &mut [u8; Self::LENGTH] {
    &mut self.0
  }

  /// Try to construct a secret key by filling bytes from the provided closure.
  ///
  /// The closure may be called exactly once and must completely fill the
  /// buffer or return an error. Any partially filled buffer is cleared before
  /// returning an error.
  #[inline]
  pub fn try_generate_with<E>(mut fill: impl FnMut(&mut [u8]) -> Result<(), E>) -> Result<Self, E> {
    let mut bytes = ZeroizingBytes::zeroed();
    fill(bytes.as_mut_array())?;
    Ok(Self(*bytes.as_array()))
  }

  /// Try to generate a secret key from the platform entropy source.
  ///
  /// # Errors
  ///
  /// Returns [`EntropyError`](crate::EntropyError) if the operating system supplies no entropy.
  #[cfg(feature = "os-entropy")]
  #[cfg_attr(docsrs, doc(cfg(feature = "os-entropy")))]
  #[inline]
  pub fn try_generate() -> Result<Self, crate::EntropyError> {
    Self::try_generate_with(crate::entropy::fill)
  }

  /// Construct a secret key by filling bytes from the provided closure.
  ///
  /// Compatibility name for caller-filled generation. Prefer
  /// [`Self::try_generate_with`] when the entropy source can fail; this method
  /// remains supported until the newer name has shipped for one release.
  ///
  /// ```rust
  /// # use rscrypto::X25519SecretKey;
  /// let sk = X25519SecretKey::generate(|buf| buf.fill(0xA5));
  /// assert_eq!(sk.as_bytes(), &[0xA5; X25519SecretKey::LENGTH]);
  /// ```
  #[inline]
  #[must_use]
  pub fn generate(fill: impl FnOnce(&mut [u8; Self::LENGTH])) -> Self {
    let mut bytes = ZeroizingBytes::zeroed();
    fill(bytes.as_mut_array());
    Self(*bytes.as_array())
  }

  impl_try_random!();

  /// Derive the matching public key.
  #[must_use]
  pub fn public_key(&self) -> X25519PublicKey {
    private_operation::<STACK_SCRUB_WORDS, _>(|| X25519PublicKey::from_bytes(backend::x25519_base(&self.0)))
  }

  /// Compute an X25519 shared secret with `public`.
  ///
  /// # Errors
  ///
  /// Returns [`X25519Error`] when the derived shared secret is all-zero,
  /// which indicates a low-order peer input.
  pub fn diffie_hellman(&self, public: &X25519PublicKey) -> Result<X25519SharedSecret, X25519Error> {
    X25519SharedSecret::diffie_hellman(self, public)
  }

  /// Like [`Self::diffie_hellman`], writing the shared secret into `out`, so
  /// that no returned owner is moved.
  #[cfg(any(feature = "x-wing", all(feature = "hpke", feature = "aes-gcm")))]
  pub(crate) fn diffie_hellman_into(&self, public: &X25519PublicKey, out: &mut [u8; 32]) -> Result<(), X25519Error> {
    X25519SharedSecret::diffie_hellman_into(self, public, out)
  }
}

impl fmt::Debug for X25519SecretKey {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("X25519SecretKey(****)")
  }
}

impl_hex_fmt_secret!(X25519SecretKey);
impl_serde_secret_bytes!(X25519SecretKey);

impl Drop for X25519SecretKey {
  fn drop(&mut self) {
    ct::zeroize(&mut self.0);
  }
}

/// X25519 public key bytes.
#[derive(Clone, Copy)]
pub struct X25519PublicKey {
  bytes: [u8; Self::LENGTH],
}

// SAFETY: the pattern below names the one field, a byte array.
#[cfg(feature = "x-wing")]
unsafe impl crate::backend::zeroed::Zeroed for X25519PublicKey {}
#[cfg(feature = "x-wing")]
const _: fn(&X25519PublicKey) = |X25519PublicKey { bytes }| crate::backend::zeroed::fields(bytes);

impl X25519PublicKey {
  /// Public key length in bytes.
  pub const LENGTH: usize = POINT_LENGTH;

  /// Construct a public key from its byte representation.
  ///
  /// The input bytes are preserved exactly for serialization, while internal
  /// arithmetic reduces the u-coordinate modulo `2^255 - 19` per RFC 7748.
  #[must_use]
  pub const fn from_bytes(bytes: [u8; Self::LENGTH]) -> Self {
    Self { bytes }
  }

  /// Return the canonical X25519 basepoint `u = 9`.
  #[inline]
  #[must_use]
  pub const fn basepoint() -> Self {
    Self::from_bytes(BASEPOINT_BYTES)
  }

  /// Return the public key bytes.
  #[inline]
  #[must_use]
  pub const fn to_bytes(self) -> [u8; Self::LENGTH] {
    self.bytes
  }

  /// Borrow the public key bytes.
  #[inline]
  #[must_use]
  pub const fn as_bytes(&self) -> &[u8; Self::LENGTH] {
    &self.bytes
  }
}

impl PartialEq for X25519PublicKey {
  fn eq(&self, other: &Self) -> bool {
    self.bytes == other.bytes
  }
}

impl Eq for X25519PublicKey {}

impl Hash for X25519PublicKey {
  fn hash<H: Hasher>(&self, state: &mut H) {
    self.bytes.hash(state);
  }
}

impl fmt::Debug for X25519PublicKey {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "X25519PublicKey(")?;
    crate::hex::fmt_hex_lower(&self.bytes, f)?;
    write!(f, ")")
  }
}

impl_hex_fmt!(X25519PublicKey);
impl_serde_bytes!(X25519PublicKey);

impl From<&X25519SecretKey> for X25519PublicKey {
  #[inline]
  fn from(secret: &X25519SecretKey) -> Self {
    secret.public_key()
  }
}

impl From<X25519SecretKey> for X25519PublicKey {
  #[inline]
  fn from(secret: X25519SecretKey) -> Self {
    secret.public_key()
  }
}

/// X25519 shared secret bytes.
pub struct X25519SharedSecret([u8; Self::LENGTH]);

impl X25519SharedSecret {
  /// Shared secret length in bytes.
  pub const LENGTH: usize = POINT_LENGTH;

  /// Compare two shared secrets without exposing a branchable boolean.
  #[inline]
  pub fn ct_eq(&self, other: &Self) -> ct::CtDecision {
    ct::fixed_eq(&self.0, &other.0)
  }

  /// Construct a shared secret from its byte representation.
  #[inline]
  #[must_use]
  pub const fn from_bytes(bytes: [u8; Self::LENGTH]) -> Self {
    Self(bytes)
  }

  /// Explicitly extract the shared secret bytes into a zeroizing wrapper.
  #[inline]
  #[must_use]
  pub fn expose_secret(&self) -> SecretBytes<{ Self::LENGTH }> {
    SecretBytes::new(self.0)
  }

  /// Explicitly duplicate this shared secret.
  #[inline]
  #[must_use]
  pub const fn duplicate_secret(&self) -> Self {
    Self(self.0)
  }

  /// Borrow the shared secret bytes.
  #[inline]
  #[must_use]
  pub const fn as_bytes(&self) -> &[u8; Self::LENGTH] {
    &self.0
  }

  /// Compute an X25519 shared secret with `secret` and `public`.
  ///
  /// # Errors
  ///
  /// Returns [`X25519Error`] when the derived shared secret is all-zero,
  /// which indicates a low-order peer input.
  pub fn diffie_hellman(secret: &X25519SecretKey, public: &X25519PublicKey) -> Result<Self, X25519Error> {
    let mut shared = Self([0; Self::LENGTH]);
    Self::diffie_hellman_into(secret, public, &mut shared.0)?;
    Ok(Self(shared.0))
  }

  /// [`Self::diffie_hellman`] into `out`. An all-zero result leaves `out`
  /// all-zero and returns the error.
  pub(crate) fn diffie_hellman_into(
    secret: &X25519SecretKey,
    public: &X25519PublicKey,
    out: &mut [u8; Self::LENGTH],
  ) -> Result<(), X25519Error> {
    private_operation::<STACK_SCRUB_WORDS, _>(|| {
      *out = backend::x25519(&secret.0, &public.bytes);

      if is_all_zero(out) {
        return Err(X25519Error::new());
      }
      Ok(())
    })
  }
}

impl fmt::Debug for X25519SharedSecret {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("X25519SharedSecret(****)")
  }
}

impl_hex_fmt_secret!(X25519SharedSecret);
impl_serde_secret_bytes!(X25519SharedSecret);

impl Drop for X25519SharedSecret {
  fn drop(&mut self) {
    ct::zeroize(&mut self.0);
  }
}

#[must_use]
fn is_all_zero(bytes: &[u8; POINT_LENGTH]) -> bool {
  let mut acc = 0u8;
  for &byte in bytes {
    acc |= byte;
  }
  ct::opaque(acc) == 0
}

#[cfg(test)]
#[cfg(all(
  not(miri),
  any(
    all(
      target_arch = "aarch64",
      any(target_os = "macos", target_os = "linux"),
      not(feature = "portable-only")
    ),
    all(
      target_arch = "x86_64",
      any(target_os = "linux", target_os = "windows"),
      not(feature = "portable-only")
    )
  )
))]
mod tests {
  use super::{POINT_LENGTH, backend, portable};

  fn bytes(seed: u8, step: u8, offset: u8) -> [u8; POINT_LENGTH] {
    let mut out = [0u8; POINT_LENGTH];
    for (index, byte) in (0u8..).zip(&mut out) {
      *byte = seed.wrapping_mul(step).wrapping_add(index.wrapping_mul(offset | 1));
    }
    out
  }

  /// The assembly backend equals its portable authority for unclamped scalars,
  /// and for u-coordinates with bit 255 set and at least `p`.
  #[test]
  fn assembly_matches_portable_authority() {
    let mut points = [[0xff; POINT_LENGTH], [0; POINT_LENGTH]];
    points[1][0] = 0xed;
    points[1][1..].fill(0xff);
    for seed in 0u8..32 {
      let scalar = bytes(seed, 37, 19);
      assert_eq!(
        backend::x25519_base(&scalar),
        portable::x25519_base(&scalar),
        "base, seed {seed}"
      );
      let mut point = bytes(seed, 53, 11);
      point[POINT_LENGTH - 1] |= 0x80;
      for point in [point, points[usize::from(seed & 1)]] {
        assert_eq!(
          backend::x25519(&scalar, &point),
          portable::x25519(&scalar, &point),
          "ladder, seed {seed}"
        );
      }
    }
  }
}
