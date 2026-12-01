//! Internal hex encoding, decoding, and formatting utilities.
//!
//! Provides zero-allocation, `no_std`-compatible hex formatting through
//! `core::fmt::Write`. Secret key types use [`DisplaySecret`] for explicit
//! opt-in hex display.

use core::fmt;

/// Hex decoding error.
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InvalidHexError {
  /// Input length is not exactly twice the expected byte count.
  InvalidLength,
  /// A non-hex character was encountered.
  InvalidChar {
    /// The offending byte value.
    byte: u8,
    /// Zero-based position in the hex string.
    index: usize,
  },
}

#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
impl fmt::Debug for InvalidHexError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidLength => f.write_str("InvalidLength"),
      Self::InvalidChar { index, .. } => f
        .debug_struct("InvalidChar")
        .field("index", index)
        .finish_non_exhaustive(),
    }
  }
}

#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
impl fmt::Display for InvalidHexError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidLength => f.write_str("invalid hex length"),
      Self::InvalidChar { index, .. } => write!(f, "invalid hex character at index {index}"),
    }
  }
}

#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
impl core::error::Error for InvalidHexError {}

/// Decode one hex character to its 4-bit value, with bit 8 set when the character is not hex.
///
/// Masks select the digit or letter range, so no branch or table index depends on `byte`.
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
#[inline]
fn decode_nibble(byte: u8) -> u16 {
  // 0xffff when `value` is in `low..=high`: a wrapped subtraction sets bit 15 out of range.
  let in_range = |value: u16, low: u8, high: u8| {
    (((value.wrapping_sub(u16::from(low)) | u16::from(high).wrapping_sub(value)) >> 15) ^ 1).wrapping_neg()
  };
  let byte = u16::from(byte);
  let folded = byte | 0x20;
  let digit = in_range(byte, b'0', b'9');
  let letter = in_range(folded, b'a', b'f');
  (digit & byte.wrapping_sub(u16::from(b'0')))
    | (letter & folded.wrapping_sub(u16::from(b'a')).wrapping_add(10))
    | (!(digit | letter) & 0x100)
}

/// Decode a hex string into `out`. Accepts mixed case, no `0x` prefix.
///
/// Returns `InvalidHexError::InvalidLength` when `hex.len() != out.len() * 2`. The work for a
/// valid string depends only on its length; only the error path searches for the first invalid
/// character.
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
pub(crate) fn from_hex(hex: &str, out: &mut [u8]) -> Result<(), InvalidHexError> {
  let hex = hex.as_bytes();
  if hex.len() != out.len().strict_mul(2) {
    return Err(InvalidHexError::InvalidLength);
  }
  let mut invalid = 0u16;
  for (byte, &[high, low]) in out.iter_mut().zip(hex.as_chunks::<2>().0) {
    let (high, low) = (decode_nibble(high), decode_nibble(low));
    invalid |= high | low;
    *byte = (((high << 4) | low) & 0xff) as u8;
  }
  if invalid & 0x100 == 0 {
    return Ok(());
  }
  let index = hex
    .iter()
    .position(|&byte| decode_nibble(byte) > 0xf)
    .unwrap_or_default();
  Err(InvalidHexError::InvalidChar {
    byte: hex[index],
    index,
  })
}

/// Write each byte as two lowercase hex characters.
pub(crate) fn fmt_hex_lower(bytes: &[u8], f: &mut fmt::Formatter<'_>) -> fmt::Result {
  for &b in bytes {
    write!(f, "{b:02x}")?;
  }
  Ok(())
}

/// Write each byte as two uppercase hex characters.
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
pub(crate) fn fmt_hex_upper(bytes: &[u8], f: &mut fmt::Formatter<'_>) -> fmt::Result {
  for &b in bytes {
    write!(f, "{b:02X}")?;
  }
  Ok(())
}

/// Explicit opt-in wrapper for displaying secret key bytes as hex.
///
/// Returned by the `display_secret()` method on secret key types. Implements
/// [`Display`](fmt::Display) so you can `format!("{}", key.display_secret())`.
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
pub struct DisplaySecret<'a>(pub(crate) &'a [u8]);

#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
impl fmt::Display for DisplaySecret<'_> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt_hex_lower(self.0, f)
  }
}

#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
impl fmt::Debug for DisplaySecret<'_> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "DisplaySecret(\"")?;
    fmt_hex_lower(self.0, f)?;
    write!(f, "\")")
  }
}

// Macros

/// Implement `LowerHex`, `UpperHex`, `Display`, `Debug`, and `FromStr` for
/// a public byte-array newtype that has `as_bytes()`, `from_bytes()`, and
/// `LENGTH`. `@display` omits `FromStr`, for a type whose construction validates.
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
macro_rules! impl_hex_fmt {
  (@display $type:ty) => {
    impl core::fmt::LowerHex for $type {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::hex::fmt_hex_lower(self.as_bytes(), f)
      }
    }

    impl core::fmt::UpperHex for $type {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::hex::fmt_hex_upper(self.as_bytes(), f)
      }
    }

    impl core::fmt::Display for $type {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::LowerHex::fmt(self, f)
      }
    }
  };
  ($type:ty) => {
    impl_hex_fmt!(@display $type);

    impl core::str::FromStr for $type {
      type Err = crate::hex::InvalidHexError;

      fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut buf = [0u8; Self::LENGTH];
        crate::hex::from_hex(s, &mut buf)?;
        Ok(Self::from_bytes(buf))
      }
    }
  };
}

/// Implement masked `Debug`, `FromStr`, and `display_secret()` for a secret
/// key newtype. Does **not** implement `Display`, `LowerHex`, or `UpperHex`
/// to prevent accidental logging of key material. `@display` omits `FromStr`,
/// for a type whose construction validates.
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "ml-kem",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
macro_rules! impl_hex_fmt_secret {
  (@display $type:ty) => {
    impl $type {
      /// Returns a wrapper that displays the key bytes as lowercase hex.
      ///
      /// This is an explicit opt-in for showing secret key material.
      /// The wrapper implements [`Display`](core::fmt::Display).
      #[must_use]
      pub fn display_secret(&self) -> crate::hex::DisplaySecret<'_> {
        crate::hex::DisplaySecret(self.as_bytes())
      }
    }
  };
  ($type:ty) => {
    impl_hex_fmt_secret!(@display $type);

    impl core::str::FromStr for $type {
      type Err = crate::hex::InvalidHexError;

      #[inline]
      fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut bytes = crate::secret::ZeroizingBytes::<{ Self::LENGTH }>::zeroed();
        crate::hex::from_hex(s, bytes.as_mut_array())?;
        Ok(Self::from_bytes(*bytes.as_array()))
      }
    }
  };
}

/// Implement `serde::Serialize` and `serde::Deserialize` for a byte-array
/// newtype with `as_bytes() -> &[u8; N]`, `from_bytes([u8; N]) -> Self`,
/// and `LENGTH`. `checked` builds through `try_from_slice` instead, so
/// deserialization runs the type's validation.
#[cfg(all(
  feature = "serde",
  any(
    feature = "aegis256",
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "ascon-aead",
    feature = "chacha20poly1305",
    feature = "ed25519",
    feature = "ml-kem",
    feature = "x25519",
    feature = "xchacha20poly1305"
  )
))]
macro_rules! impl_serde_bytes_inner {
  (@impl $type:ty, $feature:literal, $build:expr) => {
    #[cfg_attr(docsrs, doc(cfg(feature = $feature)))]
    impl serde::Serialize for $type {
      fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.as_bytes())
      }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = $feature)))]
    impl<'de> serde::Deserialize<'de> for $type {
      fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ByteVisitor;

        impl<'de> serde::de::Visitor<'de> for ByteVisitor {
          type Value = $type;

          fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(f, "{} bytes", <$type>::LENGTH)
          }

          fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            let arr: [u8; <$type>::LENGTH] = v.try_into().map_err(|_| E::invalid_length(v.len(), &self))?;
            ($build)(arr).map_err(E::custom)
          }

          fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut arr = [0u8; <$type>::LENGTH];
            for (i, byte) in arr.iter_mut().enumerate() {
              *byte = seq
                .next_element()?
                .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
            }
            ($build)(arr).map_err(serde::de::Error::custom)
          }
        }

        deserializer.deserialize_bytes(ByteVisitor)
      }
    }
  };
  ($type:ty, $feature:literal) => {
    impl_serde_bytes_inner!(@impl $type, $feature, |bytes: [u8; <$type>::LENGTH]| Ok::<_, core::convert::Infallible>(
      <$type>::from_bytes(bytes)
    ));
  };
  ($type:ty, $feature:literal, checked) => {
    impl_serde_bytes_inner!(@impl $type, $feature, |bytes: [u8; <$type>::LENGTH]| <$type>::try_from_slice(&bytes));
  };
}

#[cfg(all(
  feature = "serde",
  any(
    feature = "aegis256",
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "ascon-aead",
    feature = "chacha20poly1305",
    feature = "ed25519",
    feature = "ml-kem",
    feature = "x25519",
    feature = "xchacha20poly1305"
  )
))]
macro_rules! impl_serde_bytes {
  ($type:ty) => {
    impl_serde_bytes_inner!($type, "serde");
  };
  ($type:ty, checked) => {
    impl_serde_bytes_inner!($type, "serde", checked);
  };
}

// No-op when serde feature is disabled.
#[cfg(all(
  not(feature = "serde"),
  any(
    feature = "aegis256",
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "ascon-aead",
    feature = "chacha20poly1305",
    feature = "ed25519",
    feature = "ml-kem",
    feature = "x25519",
    feature = "xchacha20poly1305"
  )
))]
macro_rules! impl_serde_bytes {
  ($type:ty) => {};
  ($type:ty, checked) => {};
}

/// Implement `serde` for secret material behind the explicit `serde-secrets`
/// feature. This keeps broad DTO serialization from silently exporting keys.
/// `checked` builds through `try_from_slice`, so deserialization runs the
/// type's validation.
#[cfg(all(
  feature = "serde-secrets",
  any(
    feature = "aegis256",
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "ascon-aead",
    feature = "chacha20poly1305",
    feature = "ed25519",
    feature = "ml-kem",
    feature = "x25519",
    feature = "xchacha20poly1305"
  )
))]
macro_rules! impl_serde_secret_bytes {
  (@impl $type:ty, $build:expr) => {
    #[cfg_attr(docsrs, doc(cfg(feature = "serde-secrets")))]
    impl serde::Serialize for $type {
      fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.as_bytes())
      }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "serde-secrets")))]
    impl<'de> serde::Deserialize<'de> for $type {
      fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SecretByteVisitor;

        impl<'de> serde::de::Visitor<'de> for SecretByteVisitor {
          type Value = $type;

          fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(f, "{} bytes", <$type>::LENGTH)
          }

          fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            let array: [u8; <$type>::LENGTH] = v.try_into().map_err(|_| E::invalid_length(v.len(), &self))?;
            let bytes = crate::secret::ZeroizingBytes::new(array);
            ($build)(bytes.as_array()).map_err(E::custom)
          }

          fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut bytes = crate::secret::ZeroizingBytes::<{ <$type>::LENGTH }>::zeroed();
            for (i, byte) in bytes.as_mut_array().iter_mut().enumerate() {
              *byte = seq
                .next_element()?
                .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
            }
            ($build)(bytes.as_array()).map_err(serde::de::Error::custom)
          }
        }

        deserializer.deserialize_bytes(SecretByteVisitor)
      }
    }
  };
  ($type:ty) => {
    impl_serde_secret_bytes!(@impl $type, |bytes: &[u8; <$type>::LENGTH]| Ok::<_, core::convert::Infallible>(
      <$type>::from_bytes(*bytes)
    ));
  };
  ($type:ty, checked) => {
    impl_serde_secret_bytes!(@impl $type, |bytes: &[u8; <$type>::LENGTH]| <$type>::try_from_slice(bytes));
  };
}

#[cfg(all(
  not(feature = "serde-secrets"),
  any(
    feature = "aegis256",
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "ascon-aead",
    feature = "chacha20poly1305",
    feature = "ed25519",
    feature = "ml-kem",
    feature = "x25519",
    feature = "xchacha20poly1305"
  )
))]
macro_rules! impl_serde_secret_bytes {
  ($type:ty) => {};
  ($type:ty, checked) => {};
}

/// Generate a fallible constructor that fills `Self::LENGTH` bytes from the
/// operating system through [`crate::entropy::fill`].
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
macro_rules! impl_try_random {
  () => {
    /// Try to generate a random instance from the platform entropy source.
    ///
    /// # Errors
    ///
    /// Returns [`EntropyError`](crate::EntropyError) if the operating system supplies no entropy.
    #[cfg(feature = "os-entropy")]
    #[cfg_attr(docsrs, doc(cfg(feature = "os-entropy")))]
    #[inline]
    pub fn try_random() -> Result<Self, crate::EntropyError> {
      let mut bytes = crate::secret::ZeroizingBytes::<{ Self::LENGTH }>::zeroed();
      crate::entropy::fill(bytes.as_mut_array())?;
      Ok(Self(*bytes.as_array()))
    }
  };
}

// Tests

#[cfg(all(
  test,
  any(
    feature = "aegis256",
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "ascon-aead",
    feature = "chacha20poly1305",
    feature = "ed25519",
    feature = "ml-kem",
    feature = "x25519",
    feature = "xchacha20poly1305"
  )
))]
mod tests {
  use super::*;

  #[test]
  fn hex_lower_round_trip() {
    let bytes = [0xde, 0xad, 0xbe, 0xef];
    let hex = alloc::format!("{}", DisplaySecret(&bytes));
    assert_eq!(hex, "deadbeef");

    let mut out = [0u8; 4];
    from_hex(&hex, &mut out).expect("lowercase hex fixture must decode");
    assert_eq!(out, bytes);
  }

  #[test]
  fn hex_upper() {
    struct W([u8; 2]);
    impl fmt::Display for W {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_hex_upper(&self.0, f)
      }
    }
    assert_eq!(alloc::format!("{}", W([0xab, 0xcd])), "ABCD");
  }

  #[test]
  fn decode_nibble_matches_char_to_digit_for_every_byte() {
    for byte in 0..=u8::MAX {
      let expected = char::from(byte)
        .to_digit(16)
        .map_or(0x100, |digit| u16::try_from(digit).expect("a hex digit fits u16"));
      assert_eq!(decode_nibble(byte), expected, "byte {byte:#04x}");
    }
  }

  #[test]
  fn from_hex_mixed_case() {
    let mut out = [0u8; 3];
    from_hex("aAbBcC", &mut out).expect("mixed-case hex fixture must decode");
    assert_eq!(out, [0xaa, 0xbb, 0xcc]);
  }

  #[test]
  fn from_hex_invalid_length() {
    let mut out = [0u8; 2];
    assert_eq!(from_hex("abc", &mut out), Err(InvalidHexError::InvalidLength));
  }

  #[test]
  fn from_hex_invalid_char() {
    let mut out = [0u8; 2];
    let err = from_hex("abzz", &mut out).expect_err("non-hex characters must be rejected");
    assert_eq!(err, InvalidHexError::InvalidChar { byte: b'z', index: 2 });
  }

  #[cfg(feature = "aes-gcm")]
  #[test]
  fn secret_from_str_rejects_after_partial_decode() {
    use crate::Aes256GcmKey;

    let mut encoded = alloc::string::String::from("11").repeat(Aes256GcmKey::LENGTH);
    encoded.replace_range(encoded.len().strict_sub(2).., "zz");
    assert_eq!(
      encoded
        .parse::<Aes256GcmKey>()
        .expect_err("invalid secret hex must be rejected"),
      InvalidHexError::InvalidChar {
        byte: b'z',
        index: encoded.len().strict_sub(2),
      }
    );
  }

  #[test]
  fn display_secret_debug() {
    let bytes = [0x42; 4];
    let d = DisplaySecret(&bytes);
    assert_eq!(alloc::format!("{d:?}"), "DisplaySecret(\"42424242\")");
  }

  #[test]
  fn error_display() {
    assert_eq!(
      alloc::format!("{}", InvalidHexError::InvalidLength),
      "invalid hex length"
    );
    assert_eq!(
      alloc::format!("{}", InvalidHexError::InvalidChar { byte: b'z', index: 5 }),
      "invalid hex character at index 5"
    );
    assert_eq!(
      alloc::format!("{:?}", InvalidHexError::InvalidChar { byte: b'z', index: 5 }),
      "InvalidChar { index: 5, .. }"
    );
  }
}
