//! Internal backend support for rscrypto.
//!
//! The public crate surface exposes platform detection and algorithm-level
//! introspection. This module holds internal caching and shared backend kernels
//! so algorithms can reuse implementation building blocks without creating
//! public-surface or feature-graph coupling.

/// `nonce ‖ last` as a little-endian number.
///
/// A protocol often stores a nonce as a 4-byte field and an 8-byte counter just before the call. A
/// load that spans both waits until the stores leave the pipeline, so this reads each field alone.
#[cfg(any(
  feature = "aes-gcm",
  all(
    any(
      feature = "aes-gcm-siv",
      feature = "chacha20poly1305",
      feature = "xchacha20poly1305",
      feature = "chacha20-rng"
    ),
    target_arch = "x86_64",
    target_feature = "sse2"
  ),
  all(
    feature = "chacha20poly1305",
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux"),
    not(debug_assertions),
    not(feature = "portable-only")
  )
))]
#[inline(always)]
pub(crate) fn nonce_block(nonce: &[u8; 12], last: u32) -> u128 {
  let [a, b, c, d, counter @ ..] = *nonce;
  let field = u32::from_le_bytes([a, b, c, d]);
  u128::from(field) | (u128::from(u64::from_le_bytes(counter)) << 32) | (u128::from(last) << 96)
}

/// `value` in a vector register.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "chacha20poly1305",
    feature = "xchacha20poly1305",
    feature = "chacha20-rng"
  )
))]
#[inline(always)]
pub(crate) fn m128(value: u128) -> core::arch::x86_64::__m128i {
  // SAFETY: SSE2 is the x86-64 baseline; the load reads the 16 initialized bytes of `value`.
  unsafe { core::arch::x86_64::_mm_loadu_si128(core::ptr::from_ref(&value).cast()) }
}

/// The inverse of [`m128`].
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(feature = "aes-gcm", feature = "aes-gcm-siv")
))]
#[inline(always)]
pub(crate) fn from_m128(value: core::arch::x86_64::__m128i) -> u128 {
  // SAFETY: both types have 16 bytes, and every bit pattern is a valid `u128`.
  unsafe { core::mem::transmute::<core::arch::x86_64::__m128i, u128>(value) }
}

#[cfg(any(feature = "ascon-hash", feature = "ascon-aead"))]
pub(crate) mod ascon;
#[cfg(any(
  feature = "crc16",
  feature = "crc24",
  feature = "crc32",
  feature = "crc64",
  feature = "adler32",
  feature = "argon2",
  feature = "sha2",
  feature = "websocket-sha1",
  feature = "blake2b",
  feature = "blake2s",
  feature = "blake3",
  feature = "xxh3"
))]
pub(crate) mod cache;
#[cfg(any(
  feature = "chacha20poly1305",
  feature = "xchacha20poly1305",
  feature = "chacha20-rng"
))]
pub(crate) mod chacha20;
#[cfg(any(
  feature = "ed25519",
  all(
    feature = "x25519",
    any(
      test,
      miri,
      not(any(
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
      ))
    )
  )
))]
pub(crate) mod curve25519;

#[cfg(all(
  feature = "x25519",
  any(
    test,
    miri,
    not(any(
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
    ))
  )
))]
#[path = "curve25519/swap.rs"]
pub(crate) mod curve25519_swap;

#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "rsa",
  feature = "slh-dsa"
))]
pub(crate) mod der;
#[cfg(any(feature = "rsa", feature = "slh-dsa"))]
pub(crate) mod mgf1;
#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "slh-dsa"
))]
pub(crate) mod pkix;

#[cfg(any(feature = "poly1305", feature = "chacha20poly1305", feature = "xchacha20poly1305"))]
pub(crate) mod poly1305;
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "blake2b",
  feature = "blake2s",
  feature = "blake3",
  feature = "chacha20-rng",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "hmac",
  feature = "hmac-sha3",
  feature = "kmac",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  feature = "rsa",
  feature = "x25519",
  feature = "xchacha20poly1305",
))]
pub(crate) mod stack;
#[cfg(any(feature = "ml-dsa", feature = "ml-kem"))]
pub(crate) mod zeroed;
