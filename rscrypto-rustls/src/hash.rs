//! Transcript hashes, HMAC, and HKDF backed by rscrypto.

use alloc::boxed::Box;

use rscrypto::{Digest, Sha256, Sha384};
use rustls::crypto::hash;

#[cfg(any(feature = "hmac", feature = "hkdf"))]
use crate::scrub::scrubbed;

/// SHA-256 for TLS transcripts.
pub static SHA256: &dyn hash::Hash = &Algorithm::Sha256;
/// SHA-384 for TLS transcripts.
pub static SHA384: &dyn hash::Hash = &Algorithm::Sha384;

#[derive(Clone, Copy)]
enum Algorithm {
  Sha256,
  Sha384,
}

impl hash::Hash for Algorithm {
  fn start(&self) -> Box<dyn hash::Context> {
    match self {
      Self::Sha256 => Box::new(Context(Sha256::new())),
      Self::Sha384 => Box::new(Context(Sha384::new())),
    }
  }

  fn hash(&self, data: &[u8]) -> hash::Output {
    match self {
      Self::Sha256 => hash::Output::new(&Sha256::digest(data)),
      Self::Sha384 => hash::Output::new(&Sha384::digest(data)),
    }
  }

  fn output_len(&self) -> usize {
    match self {
      Self::Sha256 => Sha256::OUTPUT_SIZE,
      Self::Sha384 => Sha384::OUTPUT_SIZE,
    }
  }

  fn algorithm(&self) -> rustls::crypto::HashAlgorithm {
    match self {
      Self::Sha256 => rustls::crypto::HashAlgorithm::SHA256,
      Self::Sha384 => rustls::crypto::HashAlgorithm::SHA384,
    }
  }
}

struct Context<D>(D);

impl<D: Digest + Send + Sync + 'static> hash::Context for Context<D> {
  fn fork_finish(&self) -> hash::Output {
    hash::Output::new(self.0.finalize().as_ref())
  }

  fn fork(&self) -> Box<dyn hash::Context> {
    Box::new(Self(self.0.clone()))
  }

  fn finish(self: Box<Self>) -> hash::Output {
    self.fork_finish()
  }

  fn update(&mut self, data: &[u8]) {
    self.0.update(data);
  }
}

/// Eight-byte words of dead stack that the construction of a keyed state can use.
#[cfg(any(feature = "hmac", feature = "hkdf"))]
const STATE_SCRUB_WORDS: usize = 360;
/// The same for the copy of one block into a value of rustls.
#[cfg(any(feature = "hmac", feature = "hkdf"))]
const BLOCK_SCRUB_WORDS: usize = 72;

#[cfg(any(feature = "hmac", feature = "hkdf"))]
struct SecretBlock<const N: usize>([u8; N]);

#[cfg(any(feature = "hmac", feature = "hkdf"))]
impl<const N: usize> SecretBlock<N> {
  /// The value that `new` copies from the block that `write` fills. This block then clears itself.
  fn copy<T>(write: impl FnOnce(&mut [u8; N]), new: impl FnOnce(&[u8]) -> T) -> T {
    let mut block = Self([0; N]);
    write(&mut block.0);
    scrubbed::<BLOCK_SCRUB_WORDS, _>(|| new(&block.0))
  }
}

#[cfg(any(feature = "hmac", feature = "hkdf"))]
impl<const N: usize> Drop for SecretBlock<N> {
  fn drop(&mut self) {
    rscrypto::traits::ct::zeroize(&mut self.0);
  }
}

#[cfg(any(feature = "hmac", feature = "hkdf"))]
mod hmac_adapter {
  use rscrypto::{HmacSha256, HmacSha384, Mac as _};
  use rustls::crypto::hmac;

  use super::{Algorithm, Box, STATE_SCRUB_WORDS, SecretBlock, hash, scrubbed};

  impl hmac::Hmac for Algorithm {
    fn with_key(&self, key: &[u8]) -> Box<dyn hmac::Key> {
      Key::boxed(*self, key)
    }

    fn hash_output_len(&self) -> usize {
      hash::Hash::output_len(self)
    }
  }

  /// A MAC with a finished key schedule. It clears itself on drop.
  pub(super) enum Key {
    Sha256(HmacSha256),
    Sha384(HmacSha384),
  }

  impl Key {
    /// Runs the key schedule, and moves the MAC to the heap.
    pub(super) fn boxed(algorithm: Algorithm, key: &[u8]) -> Box<Self> {
      scrubbed::<STATE_SCRUB_WORDS, _>(|| {
        Box::new(match algorithm {
          Algorithm::Sha256 => Self::Sha256(HmacSha256::new(key)),
          Algorithm::Sha384 => Self::Sha384(HmacSha384::new(key)),
        })
      })
    }
  }

  impl hmac::Key for Key {
    fn sign_concat(&self, first: &[u8], middle: &[&[u8]], last: &[u8]) -> hmac::Tag {
      // rustls passes few parts. A longer list takes one allocation, which holds only addresses.
      let mut list = [&[][..]; 8];
      let heap;
      let data = match list.get_mut(..middle.len().strict_add(2)) {
        Some(data) => {
          data[0] = first;
          data[1..=middle.len()].copy_from_slice(middle);
          data[middle.len().strict_add(1)] = last;
          &*data
        }
        None => {
          heap = [&[first], middle, &[last]].concat();
          &heap
        }
      };
      match self {
        Self::Sha256(mac) => SecretBlock::copy(|tag| mac.compute_into(data, tag), hmac::Tag::new),
        Self::Sha384(mac) => SecretBlock::copy(|tag| mac.compute_into(data, tag), hmac::Tag::new),
      }
    }

    fn tag_len(&self) -> usize {
      match self {
        Self::Sha256(_) => HmacSha256::TAG_SIZE,
        Self::Sha384(_) => HmacSha384::TAG_SIZE,
      }
    }
  }
}

/// HMAC-SHA-256 with clearing key storage.
#[cfg(any(feature = "hmac", feature = "hkdf"))]
pub static HMAC_SHA256: &dyn rustls::crypto::hmac::Hmac = &Algorithm::Sha256;
/// HMAC-SHA-384 with clearing key storage.
#[cfg(any(feature = "hmac", feature = "hkdf"))]
pub static HMAC_SHA384: &dyn rustls::crypto::hmac::Hmac = &Algorithm::Sha384;

// The TLS 1.2 PRF (RFC 5246 §5). The key schedule of a secret runs once. Each
// call reads the keyed state and does not change or clone it.
#[cfg(all(
  any(feature = "hmac", feature = "hkdf"),
  any(feature = "aes-gcm", feature = "chacha20poly1305")
))]
pub(crate) static PRF_SHA256: &dyn rustls::crypto::tls12::Prf = &tls12_prf::ExtendedMasterSecretOnly(Algorithm::Sha256);
#[cfg(all(any(feature = "hmac", feature = "hkdf"), feature = "aes-gcm"))]
pub(crate) static PRF_SHA384: &dyn rustls::crypto::tls12::Prf = &tls12_prf::ExtendedMasterSecretOnly(Algorithm::Sha384);

#[cfg(all(
  any(feature = "hmac", feature = "hkdf"),
  any(feature = "aes-gcm", feature = "chacha20poly1305")
))]
mod tls12_prf {
  use rustls::Error;
  use rustls::crypto::kx::ActiveKeyExchange;
  use rustls::crypto::tls12::{Prf, PrfSecret};
  use rustls::enums::ProtocolVersion;
  use rustls::error::PeerIncompatible;

  use super::{Algorithm, Box, SecretBlock, hmac_adapter::Key};

  /// RFC 7627's label for the session-hash master secret.
  const EXTENDED_MASTER_SECRET: &[u8] = b"extended master secret";

  /// A TLS 1.2 PRF that derives a master secret only with the extended master secret.
  ///
  /// rustls passes the legacy label `"master secret"` when a peer does not use the
  /// extension; refusing it here means no session on this provider uses the legacy
  /// derivation, whatever `require_ems` says. The refusal raises the error that
  /// `require_ems` raises, which aborts with `handshake_failure` (RFC 7627 §5.2).
  pub(crate) struct ExtendedMasterSecretOnly(pub(crate) Algorithm);

  impl Prf for ExtendedMasterSecretOnly {
    fn for_key_exchange(
      &self,
      output: &mut [u8; 48],
      kx: Box<dyn ActiveKeyExchange>,
      peer_pub_key: &[u8],
      label: &[u8],
      seed: &[u8],
    ) -> Result<(), Error> {
      if label != EXTENDED_MASTER_SECRET {
        // Dropping `kx` clears the ephemeral secret without completing the exchange.
        return Err(PeerIncompatible::ExtendedMainSecretExtensionRequired.into());
      }
      let secret = kx.complete_for_tls_version(peer_pub_key, ProtocolVersion::TLSv1_2)?;
      Key::boxed(self.0, secret.secret_bytes()).prf(output, label, seed);
      Ok(())
    }

    fn new_secret(&self, master_secret: &[u8; 48]) -> Box<dyn PrfSecret> {
      Key::boxed(self.0, master_secret)
    }
  }

  impl PrfSecret for Key {
    fn prf(&self, output: &mut [u8], label: &[u8], seed: &[u8]) {
      match self {
        Self::Sha256(mac) => p_hash(output, label, seed, |data, tag| mac.compute_into(data, tag)),
        Self::Sha384(mac) => p_hash(output, label, seed, |data, tag| mac.compute_into(data, tag)),
      }
    }
  }

  // RFC 5246 section 5: A(1) = HMAC(label || seed), and A(i + 1) = HMAC(A(i)).
  // Each output term authenticates A(i) || label || seed. Both intermediate
  // blocks clear on drop, including unwind. Only the caller's output survives.
  fn p_hash<const N: usize>(output: &mut [u8], label: &[u8], seed: &[u8], mac: impl Fn(&[&[u8]], &mut [u8; N])) {
    let mut chunks = output.chunks_mut(N);
    let Some(mut chunk) = chunks.next() else {
      return;
    };
    let mut a = SecretBlock([0; N]);
    let mut term = SecretBlock([0; N]);
    mac(&[label, seed], &mut a.0);
    loop {
      mac(&[&a.0, label, seed], &mut term.0);
      chunk.copy_from_slice(&term.0[..chunk.len()]);
      let Some(next) = chunks.next() else {
        return;
      };
      chunk = next;
      mac(&[&a.0], &mut term.0);
      a.0 = term.0;
    }
  }
}

#[cfg(feature = "hkdf")]
mod hkdf_adapter {
  use rscrypto::{HkdfSha256, HkdfSha384, HmacSha256, HmacSha384, Mac as _};
  use rustls::crypto::{hmac, tls13};

  use super::{Algorithm, Box, STATE_SCRUB_WORDS, SecretBlock, hash, scrubbed};

  impl tls13::Hkdf for Algorithm {
    fn extract_from_zero_ikm(&self, salt: Option<&[u8]>) -> Box<dyn tls13::HkdfExpander> {
      self.extract_from_secret(salt, &[0; 48][..hash::Hash::output_len(self)])
    }

    fn extract_from_secret(&self, salt: Option<&[u8]>, secret: &[u8]) -> Box<dyn tls13::HkdfExpander> {
      let salt = salt.unwrap_or(&[]);
      scrubbed::<STATE_SCRUB_WORDS, _>(|| {
        Box::new(match self {
          Self::Sha256 => Expander::Sha256(HkdfSha256::extract(salt, secret)),
          Self::Sha384 => Expander::Sha384(HkdfSha384::extract(salt, secret)),
        })
      })
    }

    fn expander_for_okm(&self, okm: &tls13::OkmBlock) -> Box<dyn tls13::HkdfExpander> {
      scrubbed::<STATE_SCRUB_WORDS, _>(|| {
        Box::new(match self {
          Self::Sha256 => Expander::Sha256(HkdfSha256::from_prk(
            okm.as_ref().try_into().expect("SHA-256 PRK has 32 bytes"),
          )),
          Self::Sha384 => Expander::Sha384(HkdfSha384::from_prk(
            okm.as_ref().try_into().expect("SHA-384 PRK has 48 bytes"),
          )),
        })
      })
    }

    fn hmac_sign(&self, key: &tls13::OkmBlock, message: &[u8]) -> hmac::Tag {
      match self {
        Self::Sha256 => SecretBlock::copy(
          |tag| HmacSha256::new(key.as_ref()).compute_into(&[message], tag),
          hmac::Tag::new,
        ),
        Self::Sha384 => SecretBlock::copy(
          |tag| HmacSha384::new(key.as_ref()).compute_into(&[message], tag),
          hmac::Tag::new,
        ),
      }
    }
  }

  enum Expander {
    Sha256(HkdfSha256),
    Sha384(HkdfSha384),
  }

  impl tls13::HkdfExpander for Expander {
    fn expand_slice(&self, info: &[&[u8]], output: &mut [u8]) -> Result<(), tls13::OutputLengthError> {
      match self {
        Self::Sha256(state) => state.expand_vectored(info, output),
        Self::Sha384(state) => state.expand_vectored(info, output),
      }
      .map_err(|_| tls13::OutputLengthError)
    }

    fn expand_block(&self, info: &[&[u8]]) -> tls13::OkmBlock {
      fn block<const N: usize, E: core::fmt::Debug>(
        expand: impl FnOnce(&mut [u8; N]) -> Result<(), E>,
      ) -> tls13::OkmBlock {
        SecretBlock::copy(
          |output| expand(output).expect("one block fits the HKDF bound"),
          tls13::OkmBlock::new,
        )
      }
      match self {
        Self::Sha256(state) => block::<32, _>(|output| state.expand_vectored(info, output)),
        Self::Sha384(state) => block::<48, _>(|output| state.expand_vectored(info, output)),
      }
    }

    fn hash_len(&self) -> usize {
      match self {
        Self::Sha256(_) => HkdfSha256::OUTPUT_SIZE,
        Self::Sha384(_) => HkdfSha384::OUTPUT_SIZE,
      }
    }
  }
}

/// HKDF-SHA-256; both extraction and expansion run in rscrypto.
#[cfg(feature = "hkdf")]
pub static HKDF_SHA256: &dyn rustls::crypto::tls13::Hkdf = &Algorithm::Sha256;
/// HKDF-SHA-384; both extraction and expansion run in rscrypto.
#[cfg(feature = "hkdf")]
pub static HKDF_SHA384: &dyn rustls::crypto::tls13::Hkdf = &Algorithm::Sha384;
