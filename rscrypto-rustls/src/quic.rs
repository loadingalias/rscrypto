//! QUIC v1 and v2 cryptography for any transport (RFC 9000, RFC 9001, and RFC 9369).
//!
//! The [`AES_128_GCM`], [`AES_256_GCM`], and [`CHACHA20_POLY1305`] algorithms
//! supply packet and header protection to rustls's QUIC API. With `aes-gcm`, this
//! module also supplies the endpoint cryptography that rustls does not own,
//! independent of any transport crate. Every item except [`LoadBalancerConfig`]
//! also needs `hkdf`.
//!
//! - [`initial_keys`] derives Initial packet keys (RFC 9001, section 5.2).
//! - [`retry_integrity_tag`] and [`is_valid_retry`] compute and check Retry
//!   integrity tags (RFC 9001, section 5.8).
//! - [`LoadBalancerConfig`] issues QUIC-LB connection IDs that route to a server and decodes
//!   their server IDs (draft-ietf-quic-load-balancers-22).
//! - [`StatelessResetKey`] derives stateless-reset tokens (RFC 9000, section 10.3).
//! - [`AddressTokenKey`] seals and opens Retry and NEW_TOKEN address tokens
//!   (RFC 9000, section 8.1).
//!
//! The first three items take the [`Version`](rustls::quic::Version) of the connection. Version 2 has
//! its own Initial salt, labels, and Retry key (RFC 9369, section 3.3). The other items are the same
//! for both versions.
//!
//! # Entropy
//!
//! Every random value comes from the caller's [`rustls::crypto::SecureRandom`]
//! source, passed to each call that draws it: key generation, the random
//! first-octet bits of connection IDs, and address-token nonces. A failing
//! source fails the call, without a fallback to the operating system, and leaves
//! caller data unchanged. With fixed sources, every output is deterministic. The
//! source must provide cryptographically secure random bytes. A source that
//! repeats output repeats keys and address-token nonces. The caller supplies
//! each connection-ID nonce, which must not repeat under one key.
//!
//! # Example
//!
//! A server answers a client's first Initial packet with a Retry: it issues a
//! connection ID that routes to itself, seals the client's original ID into an
//! address token in its own format, and appends the integrity tag. The client
//! checks the tag, and the server opens the token that the client returns.
//!
//! ```
//! # #[cfg(all(feature = "aes-gcm", feature = "hkdf", feature = "os-entropy"))]
//! # {
//! use rscrypto_rustls::quic::{self, AddressTokenKey, FirstOctet, LoadBalancerConfig, LoadBalancerKey, RotationId};
//! use rustls::quic::Version;
//! use rscrypto_rustls::random::SECURE_RANDOM;
//!
//! // Server ID 0x2a07, a nonce from this server's counter, and five random bits
//! // in the first octet: a 9-byte ID.
//! let rotation = RotationId::new(0).expect("rotation 0");
//! let key = LoadBalancerKey::generate(SECURE_RANDOM)?;
//! let ids = LoadBalancerConfig::new(rotation, 2, 6, FirstOctet::Random, key).expect("valid lengths");
//! let tokens = AddressTokenKey::generate(SECURE_RANDOM)?;
//! let client_id = [0x11; 8];
//! let original_id = [0x83, 0x94, 0xc8, 0xf0, 0x3e, 0x51, 0x57, 0x08];
//!
//! // The token buffer holds the plaintext followed by room for the tag and nonce.
//! let mut token = [0; 8 + AddressTokenKey::OVERHEAD];
//! token[..8].copy_from_slice(&original_id);
//! tokens.seal(SECURE_RANDOM, &mut token, b"retry 192.0.2.7:50000")?;
//! let server_id = ids.encode(&[0x2a, 0x07], &[0, 0, 0, 0, 0, 1], SECURE_RANDOM)?;
//! // Long header, Retry type, version 1, then both connection IDs and the token.
//! let mut retry = vec![0xf0, 0, 0, 0, 1, 8];
//! retry.extend_from_slice(&client_id);
//! retry.push(9);
//! retry.extend_from_slice(server_id.as_slice());
//! retry.extend_from_slice(&token);
//! let tag = quic::retry_integrity_tag(Version::V1, &original_id, &retry).expect("an 8-byte ID");
//! retry.extend_from_slice(&tag);
//! assert!(quic::is_valid_retry(Version::V1, &original_id, &retry));
//!
//! // The client's next Initial echoes the token and addresses the issued ID,
//! // which any server with this configuration routes back to server 0x2a07.
//! assert_eq!(ids.decode(server_id.as_slice()).expect("routable").as_slice(), [0x2a, 0x07]);
//! assert_eq!(tokens.open(&mut token, b"retry 192.0.2.7:50000")?, original_id);
//! # }
//! # Ok::<(), rustls::Error>(())
//! ```

use alloc::{boxed::Box, string::ToString};

use crate::aead::{Algorithm, ConstructionStackScrub, PacketKeyImpl};
#[cfg(feature = "aes-gcm")]
use rscrypto::aead::expert::header_protection::{
  Aes128HeaderProtection, Aes128HeaderProtectionKey, Aes256HeaderProtection, Aes256HeaderProtectionKey,
};
#[cfg(feature = "chacha20poly1305")]
use rscrypto::aead::expert::header_protection::{ChaCha20HeaderProtection, ChaCha20HeaderProtectionKey};
use rustls::Error;
use rustls::crypto::cipher::{AeadKey, Iv};
use rustls::quic::{HeaderProtectionKey, PacketKey};

const SAMPLE_LEN: usize = 16;
const MAX_PACKET_NUMBER_LEN: usize = 4;

impl rustls::quic::Algorithm for Algorithm {
  fn packet_key(&self, key: AeadKey, iv: Iv) -> Box<dyn PacketKey> {
    let _scrub = ConstructionStackScrub;
    boxed_packet_key(*self, key.as_ref(), iv)
  }

  fn header_protection_key(&self, key: AeadKey) -> Box<dyn HeaderProtectionKey> {
    let _scrub = ConstructionStackScrub;
    boxed_header_key(*self, key.as_ref())
  }

  fn aead_key_len(&self) -> usize {
    (*self).key_len()
  }

  fn fips(&self) -> rustls::pki_types::FipsStatus {
    // rscrypto is not currently a FIPS-validated module.
    rustls::pki_types::FipsStatus::Unvalidated
  }
}

#[inline(never)]
fn boxed_packet_key(algorithm: Algorithm, key: &[u8], iv: Iv) -> Box<PacketKeyImpl> {
  Box::new(PacketKeyImpl::new(algorithm, key, iv))
}

#[inline(never)]
fn boxed_header_key(algorithm: Algorithm, key: &[u8]) -> Box<HeaderKey> {
  Box::new(HeaderKey::from_bytes(algorithm, key))
}

// rscrypto keeps the 704- and 960-byte fixslice AES schedules inline where no AES hardware
// backend exists for the target, so the two AES variants then differ by 256 bytes.
#[cfg_attr(
  all(
    feature = "aes-gcm",
    not(any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      target_arch = "aarch64",
      all(
        any(target_arch = "powerpc64", target_arch = "riscv64", target_arch = "s390x"),
        not(feature = "portable-only")
      )
    ))
  ),
  expect(
    clippy::large_enum_variant,
    reason = "rustls boxes this key; boxing variants adds another allocation"
  )
)]
enum HeaderKey {
  #[cfg(feature = "aes-gcm")]
  Aes128(Aes128HeaderProtection),
  #[cfg(feature = "aes-gcm")]
  Aes256(Aes256HeaderProtection),
  #[cfg(feature = "chacha20poly1305")]
  ChaCha20(ChaCha20HeaderProtection),
  InvalidKeyLength,
}

impl HeaderKey {
  /// The array copy that each key constructor takes by value is cleared after the copy.
  fn from_bytes(algorithm: Algorithm, bytes: &[u8]) -> Self {
    match algorithm {
      #[cfg(feature = "aes-gcm")]
      Algorithm::Aes128 => match <[u8; 16]>::try_from(bytes) {
        Ok(mut bytes) => {
          let key = Aes128HeaderProtectionKey::from_bytes(bytes);
          rscrypto::traits::ct::zeroize(&mut bytes);
          Self::Aes128(Aes128HeaderProtection::new(&key))
        }
        Err(_) => Self::InvalidKeyLength,
      },
      #[cfg(feature = "aes-gcm")]
      Algorithm::Aes256 => match <[u8; 32]>::try_from(bytes) {
        Ok(mut bytes) => {
          let key = Aes256HeaderProtectionKey::from_bytes(bytes);
          rscrypto::traits::ct::zeroize(&mut bytes);
          Self::Aes256(Aes256HeaderProtection::new(&key))
        }
        Err(_) => Self::InvalidKeyLength,
      },
      #[cfg(feature = "chacha20poly1305")]
      Algorithm::ChaCha20 => match <[u8; 32]>::try_from(bytes) {
        Ok(mut bytes) => {
          let key = ChaCha20HeaderProtectionKey::from_bytes(bytes);
          rscrypto::traits::ct::zeroize(&mut bytes);
          Self::ChaCha20(ChaCha20HeaderProtection::new(&key))
        }
        Err(_) => Self::InvalidKeyLength,
      },
    }
  }

  fn mask(&self, sample: &[u8; SAMPLE_LEN]) -> Result<[u8; 5], Error> {
    match self {
      #[cfg(feature = "aes-gcm")]
      Self::Aes128(key) => Ok(key.mask(sample)),
      #[cfg(feature = "aes-gcm")]
      Self::Aes256(key) => Ok(key.mask(sample)),
      #[cfg(feature = "chacha20poly1305")]
      Self::ChaCha20(key) => Ok(key.mask(sample)),
      Self::InvalidKeyLength => Err(Error::General(
        "QUIC header-protection key has invalid length".to_string(),
      )),
    }
  }

  fn xor_in_place(
    &self,
    sample: &[u8],
    first: &mut u8,
    packet_number: &mut [u8],
    decrypting: bool,
  ) -> Result<(), Error> {
    let sample: &[u8; SAMPLE_LEN] = sample
      .try_into()
      .map_err(|_| Error::General("sample of invalid length".to_string()))?;
    if packet_number.len() > MAX_PACKET_NUMBER_LEN {
      return Err(Error::General("packet number too long".to_string()));
    }

    let mask = self.mask(sample)?;
    const LONG_HEADER_FORM: u8 = 0x80;
    let first_bits = if *first & LONG_HEADER_FORM == LONG_HEADER_FORM {
      0x0f
    } else {
      0x1f
    };
    let first_plain = if decrypting {
      *first ^ (mask[0] & first_bits)
    } else {
      *first
    };
    let packet_number_len = usize::from(first_plain & 0x03).strict_add(1);

    if packet_number.len() < packet_number_len {
      return Err(Error::General("truncated QUIC packet number".to_string()));
    }
    *first ^= mask[0] & first_bits;
    for (byte, mask_byte) in packet_number.iter_mut().zip(&mask[1..]).take(packet_number_len) {
      *byte ^= mask_byte;
    }
    Ok(())
  }
}

impl HeaderProtectionKey for HeaderKey {
  fn encrypt_in_place(&self, sample: &[u8], first: &mut u8, packet_number: &mut [u8]) -> Result<(), Error> {
    self.xor_in_place(sample, first, packet_number, false)
  }

  fn decrypt_in_place(&self, sample: &[u8], first: &mut u8, packet_number: &mut [u8]) -> Result<(), Error> {
    self.xor_in_place(sample, first, packet_number, true)
  }

  fn sample_len(&self) -> usize {
    SAMPLE_LEN
  }
}

/// AES-128-GCM packets and AES-128 header protection.
#[cfg(feature = "aes-gcm")]
pub static AES_128_GCM: &dyn rustls::quic::Algorithm = &Algorithm::Aes128;
/// AES-256-GCM packets and AES-256 header protection.
#[cfg(feature = "aes-gcm")]
pub static AES_256_GCM: &dyn rustls::quic::Algorithm = &Algorithm::Aes256;
/// ChaCha20-Poly1305 packets and ChaCha20 header protection.
#[cfg(feature = "chacha20poly1305")]
pub static CHACHA20_POLY1305: &dyn rustls::quic::Algorithm = &Algorithm::ChaCha20;

#[cfg(all(feature = "aes-gcm", feature = "hkdf"))]
mod initial;
#[cfg(feature = "aes-gcm")]
mod lb;
#[cfg(all(feature = "aes-gcm", feature = "hkdf", test))]
mod tests;
#[cfg(all(feature = "aes-gcm", feature = "hkdf"))]
mod token;

#[cfg(all(feature = "aes-gcm", feature = "hkdf"))]
pub use initial::{MAX_CONNECTION_ID_LEN, RETRY_INTEGRITY_TAG_LEN, initial_keys, is_valid_retry, retry_integrity_tag};
#[cfg(feature = "aes-gcm")]
pub use lb::{ConnectionId, FirstOctet, LoadBalancerConfig, LoadBalancerKey, RotationId, ServerId};
#[cfg(all(feature = "aes-gcm", feature = "hkdf"))]
pub use token::{AddressTokenKey, StatelessResetKey};
