//! Stateless-reset tokens and address tokens.

use rscrypto::aead::{Nonce96, expert::AeadWithNonce};
use rscrypto::{Aes256Gcm, Aes256GcmKey, Aes256GcmTag, HkdfSha256, HmacSha256, HmacSha256Tag, SecretBytes};
use rustls::Error;
use rustls::crypto::{GetRandomFailed, SecureRandom};

const RESET_TOKEN_LEN: usize = 16;
const TOKEN_NONCE_LEN: usize = 16;
const TOKEN_TAG_LEN: usize = 16;
const MAX_TOKEN_PLAINTEXT: usize = 4096;
const TOKEN_LABEL: &[u8] = b"rscrypto-rustls QUIC token v1";

/// Derives QUIC stateless-reset tokens from a static key (RFC 9000, section 10.3.2).
///
/// Each token is the first 16 bytes of HMAC-SHA256, under this key, of the
/// connection ID that it accompanies. Send it with the ID in a
/// NEW_CONNECTION_ID frame or the `stateless_reset_token` transport parameter.
/// To reset a connection whose state is lost, end a Stateless Reset with the
/// token of the packet's Destination Connection ID.
///
/// Keep one key for endpoints that replace each other, for example after a
/// restart on the same address, so that they can reset each other's
/// connections. The key clears on drop. Share one key across threads with `Arc`.
pub struct StatelessResetKey(SecretBytes<32>);

impl StatelessResetKey {
  /// Length of every token.
  pub const TOKEN_LEN: usize = RESET_TOKEN_LEN;

  /// Generate a key from 32 bytes of `random`.
  ///
  /// The source must provide cryptographically secure random bytes. A failure
  /// returns the error without fallback.
  pub fn generate(random: &dyn SecureRandom) -> Result<Self, GetRandomFailed> {
    SecretBytes::try_fill_with(|out| random.fill(out)).map(Self)
  }

  /// The stateless-reset token for `connection_id`.
  #[must_use]
  pub fn token(&self, connection_id: &[u8]) -> [u8; RESET_TOKEN_LEN] {
    let mut token = [0u8; RESET_TOKEN_LEN];
    token.copy_from_slice(&self.mac(connection_id).as_bytes()[..RESET_TOKEN_LEN]);
    token
  }

  /// The full HMAC-SHA256 of `data`.
  fn mac(&self, data: &[u8]) -> HmacSha256Tag {
    HmacSha256::mac(self.0.as_bytes(), data)
  }
}

impl core::fmt::Debug for StatelessResetKey {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("StatelessResetKey").finish_non_exhaustive()
  }
}

/// Seals and opens QUIC address tokens for Retry and NEW_TOKEN frames (RFC 9000, section 8.1).
///
/// A token is `ciphertext || tag || nonce`. [`Self::seal`] draws the 16-byte
/// nonce from the caller's source. Sealing and opening work in the caller's
/// buffer. Each one allocates only what constructing its one-use AES-256-GCM
/// key allocates: nothing with AES hardware, and the fallback key schedule
/// without it, as in a `portable-only` build. HKDF-SHA256 expands this key with a fixed
/// label and the nonce into a one-use AES-256-GCM key, which encrypts with a
/// zero AEAD nonce. An AEAD key therefore never encrypts twice unless the
/// source repeats a nonce.
///
/// The caller owns the plaintext format, such as the client address, the
/// original Destination Connection ID, and the issue time. Authenticate context
/// that the token does not carry through `aad`. A token stays valid for its key's
/// lifetime and can be replayed: check expiry and any single-use policy after
/// [`Self::open`]. Distinguish Retry tokens from NEW_TOKEN tokens in the
/// plaintext or `aad`.
///
/// The key clears on drop. Share one key across threads with `Arc`.
pub struct AddressTokenKey(HkdfSha256);

impl AddressTokenKey {
  /// Length of the nonce at the end of every token.
  pub const NONCE_LEN: usize = TOKEN_NONCE_LEN;
  /// Bytes that sealing adds to the plaintext: the tag and the nonce.
  pub const OVERHEAD: usize = TOKEN_TAG_LEN + TOKEN_NONCE_LEN;
  /// Longest plaintext that a token can carry.
  pub const MAX_PLAINTEXT_LEN: usize = MAX_TOKEN_PLAINTEXT;

  /// Generate a key from 32 bytes of `random`.
  ///
  /// The source must provide cryptographically secure random bytes. A failure
  /// returns the error without fallback.
  pub fn generate(random: &dyn SecureRandom) -> Result<Self, GetRandomFailed> {
    let key = SecretBytes::<32>::try_fill_with(|out| random.fill(out))?;
    Ok(Self(HkdfSha256::from_prk(key.as_bytes())))
  }

  /// Seal `token` in place.
  ///
  /// `token` holds the plaintext followed by [`Self::OVERHEAD`] spare bytes.
  /// Draws a 16-byte nonce from `random`, encrypts the plaintext, then writes
  /// the tag and the nonce into the spare bytes. All of `token` is then the
  /// sealed token, which [`Self::open`] takes back.
  ///
  /// # Errors
  ///
  /// Returns [`Error::EncryptError`] if `token` is shorter than
  /// [`Self::OVERHEAD`] or its plaintext exceeds [`Self::MAX_PLAINTEXT_LEN`]
  /// bytes, before drawing entropy, and [`Error::FailedToGetRandomBytes`] if the
  /// source fails. `token` is unchanged after an error.
  pub fn seal(&self, random: &dyn SecureRandom, token: &mut [u8], aad: &[u8]) -> Result<(), Error> {
    if !(Self::OVERHEAD..=MAX_TOKEN_PLAINTEXT.strict_add(Self::OVERHEAD)).contains(&token.len()) {
      return Err(Error::EncryptError);
    }
    let mut nonce = [0u8; TOKEN_NONCE_LEN];
    random.fill(&mut nonce)?;
    let (body, tail) = token.split_at_mut(token.len().strict_sub(Self::OVERHEAD));
    let (tag, nonce_out) = tail.split_at_mut(TOKEN_TAG_LEN);
    tag.copy_from_slice(scrubbed(|| self.cipher(&nonce).seal(body, aad))?.as_bytes());
    nonce_out.copy_from_slice(&nonce);
    Ok(())
  }

  /// Open `token` in place and return its plaintext, a prefix of `token`.
  ///
  /// # Errors
  ///
  /// Returns [`Error::DecryptError`] for every rejection: a length outside
  /// [`Self::OVERHEAD`] through `MAX_PLAINTEXT_LEN + OVERHEAD`, a wrong key,
  /// wrong `aad`, or any altered byte. A length rejection leaves `token`
  /// unchanged; an authentication failure zeroes the bytes before the tag.
  pub fn open<'a>(&self, token: &'a mut [u8], aad: &[u8]) -> Result<&'a mut [u8], Error> {
    if !(Self::OVERHEAD..=MAX_TOKEN_PLAINTEXT.strict_add(Self::OVERHEAD)).contains(&token.len()) {
      return Err(Error::DecryptError);
    }
    let (sealed, nonce) = token.split_at_mut(token.len().strict_sub(TOKEN_NONCE_LEN));
    scrubbed(|| self.cipher(nonce).open_in_place(sealed, aad))
  }

  /// The one-use AEAD context for one token nonce.
  fn cipher(&self, nonce: &[u8]) -> TokenCipher {
    let key = SecretBytes::<32>::try_fill_with(|out| self.0.expand_vectored(&[TOKEN_LABEL, nonce], out))
      .expect("one SHA-256 block is a valid HKDF output");
    let key = Aes256GcmKey::generate(|out| out.copy_from_slice(key.as_bytes()));
    TokenCipher {
      cipher: Aes256Gcm::new(&key),
    }
  }
}

impl core::fmt::Debug for AddressTokenKey {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("AddressTokenKey").finish_non_exhaustive()
  }
}

/// Run one token operation: key derivation, context construction, and the AEAD call.
///
/// On the reviewed AArch64 GNU configuration the operation runs in an outlined
/// worker, and the construction scrub clears its retired frames after it
/// returns: the derived key, its context, and their copies. The operation
/// returns only public data or the caller's buffer.
#[inline(always)]
fn scrubbed<R>(operation: impl FnOnce() -> R) -> R {
  #[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_os = "linux",
    target_env = "gnu",
    not(debug_assertions),
    not(feature = "portable-only")
  ))]
  {
    let _scrub = crate::aead::ConstructionStackScrub;
    token_worker(operation)
  }
  #[cfg(not(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_os = "linux",
    target_env = "gnu",
    not(debug_assertions),
    not(feature = "portable-only")
  )))]
  operation()
}

#[cfg(all(
  target_arch = "aarch64",
  target_endian = "little",
  target_os = "linux",
  target_env = "gnu",
  not(debug_assertions),
  not(feature = "portable-only")
))]
#[inline(never)]
fn token_worker<R>(operation: impl FnOnce() -> R) -> R {
  operation()
}

/// One derived token key, which seals at most once.
struct TokenCipher {
  cipher: Aes256Gcm,
}

impl TokenCipher {
  /// Consume the derived key, encrypt `body` in place, and return its tag.
  fn seal(self, body: &mut [u8], aad: &[u8]) -> Result<Aes256GcmTag, Error> {
    // Each derived key seals once, so the fixed AEAD nonce is never reused
    // under one key while token nonces stay distinct.
    self
      .cipher
      .encrypt_in_place(&Nonce96::from_bytes([0; 12]), aad, body)
      .map_err(|_| Error::EncryptError)
  }

  /// Decrypt `data`, which ends in the tag, and return the plaintext prefix.
  fn open_in_place<'a>(&self, data: &'a mut [u8], aad: &[u8]) -> Result<&'a mut [u8], Error> {
    if !(TOKEN_TAG_LEN..=MAX_TOKEN_PLAINTEXT.strict_add(TOKEN_TAG_LEN)).contains(&data.len()) {
      return Err(Error::DecryptError);
    }
    let (body, tag) = data.split_at_mut(data.len().strict_sub(TOKEN_TAG_LEN));
    let tag = Aes256GcmTag::from_bytes((&*tag).try_into().map_err(|_| Error::DecryptError)?);
    self
      .cipher
      .decrypt_in_place(&Nonce96::from_bytes([0; 12]), aad, body, &tag)
      .map_err(|_| Error::DecryptError)?;
    Ok(body)
  }
}
