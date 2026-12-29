//! Shared fuzz testing infrastructure for rscrypto.
//!
//! Provides deterministic input parsing and generic property-test harnesses
//! for AEAD, digest, MAC, and checksum primitives.

#[cfg(feature = "aead")]
mod aead;
mod corpus;
mod der;
#[cfg(feature = "rsa")]
mod rsa;
mod stream;

#[cfg(feature = "rsa")]
pub use self::rsa::{
  RsaKeyPair, RsaPolicy, oaep_encode, odd_number, pkcs1v15_encode, pss_encode, raw_public, rsa_key, rsa_profile,
  rsa_verify,
};
#[cfg(feature = "aead")]
pub use aead::{AeadForms, Opened, assert_aead, opened, tamper};
pub use corpus::replay_corpus_dir;
pub use der::Der;
pub use stream::{Cuts, PartReader, assert_checksum, assert_digest, assert_mac, assert_squeeze, assert_stream};

/// Early-return from a `fuzz_target!` closure when the fuzzer hasn't provided
/// enough input bytes to construct a meaningful test case.
#[macro_export]
macro_rules! some_or_return {
  ($e:expr) => {
    match $e {
      Some(v) => v,
      None => return,
    }
  };
}

/// Deterministic cursor over fuzzer-provided bytes.
///
/// Splits raw fuzz input into structured components (keys, nonces, data,
/// split ratios) without the overhead of the `Arbitrary` trait.
pub struct FuzzInput<'a> {
  data: &'a [u8],
  pos: usize,
}

impl<'a> FuzzInput<'a> {
  #[inline]
  pub fn new(data: &'a [u8]) -> Self {
    Self { data, pos: 0 }
  }

  /// Extract exactly `N` bytes as a fixed-size array.
  #[inline]
  pub fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
    if self.pos.strict_add(N) > self.data.len() {
      return None;
    }
    let arr = self.data[self.pos..self.pos.strict_add(N)].try_into().ok()?;
    self.pos = self.pos.strict_add(N);
    Some(arr)
  }

  /// Extract a single byte.
  #[inline]
  pub fn byte(&mut self) -> Option<u8> {
    let [b] = self.bytes::<1>()?;
    Some(b)
  }

  /// Read a little-endian 64-bit byte position and an independent bit selector.
  #[inline]
  pub fn bit_mutation(&mut self) -> Option<BitMutation> {
    Some(BitMutation {
      position: u64::from_le_bytes(self.bytes()?),
      bit: self.byte()?,
    })
  }

  /// The lengths of the parts of a message or an output.
  #[inline]
  pub fn cuts(&mut self) -> Option<Cuts> {
    self.bytes().map(Cuts::new)
  }

  /// The remaining bytes after one control byte, up to 64 times. Some kernels need longer messages than the fuzzer
  /// makes. Most control bytes keep the message short, because that is faster.
  pub fn repeated_rest(&mut self) -> Option<Vec<u8>> {
    let repeats = [1, 1, 1, 1, 1, 4, 16, 64][usize::from(self.byte()? % 8)];
    let mut message = self.rest().repeat(repeats);
    message.truncate(1 << 18);
    Some(message)
  }

  /// All remaining bytes.
  #[inline]
  pub fn rest(&self) -> &'a [u8] {
    &self.data[self.pos..]
  }

  /// Split remaining bytes into two parts using the next byte as a ratio.
  /// Consumes one control byte, then returns `(first, second)`.
  #[inline]
  pub fn split_rest(&mut self) -> Option<(&'a [u8], &'a [u8])> {
    let ratio = self.byte()?;
    let rest = self.rest();
    Some(rest.split_at(split_point(rest.len(), ratio)))
  }
}

/// A single-bit mutation with independent byte-position and bit controls.
/// The fixed-width wire format is identical on 32-bit and 64-bit fuzz hosts.
pub struct BitMutation {
  position: u64,
  bit: u8,
}

impl BitMutation {
  /// The byte position in a nonempty buffer of `len` bytes. Every position is reachable.
  pub fn index(&self, len: usize) -> usize {
    let len = u64::try_from(len).expect("fuzz buffer length fits in u64");
    usize::try_from(self.position.rem_euclid(len)).expect("index is below buffer length")
  }

  /// Flip one bit in a nonempty buffer. Every byte and bit is reachable.
  pub fn apply(&self, bytes: &mut [u8]) {
    bytes[self.index(bytes.len())] ^= 1u8.strict_shl(u32::from(self.bit & 7));
  }

  /// Make one hostile change that keeps the length: nothing, one bit, or bytes of the input from the chosen position.
  pub fn change(&self, kind: u8, input: &[u8], bytes: &mut [u8]) {
    match kind % 3 {
      1 if !bytes.is_empty() => self.apply(bytes),
      2 if !bytes.is_empty() => {
        let start = self.index(bytes.len());
        bytes[start..]
          .iter_mut()
          .zip(input)
          .for_each(|(byte, input)| *byte = *input);
      }
      _ => {}
    }
  }

  /// Make one hostile change of any kind: also a shorter end, or bytes of the input in between.
  pub fn change_any(&self, kind: u8, input: &[u8], bytes: &mut Vec<u8>) {
    let position = self.index(bytes.len().strict_add(1));
    match kind % 5 {
      3 => bytes.truncate(position),
      4 => drop(bytes.splice(position..position, input.iter().copied())),
      kind => self.change(kind, input, bytes),
    }
  }
}

/// Map a `ratio` byte (0–255) to a split position within `[0, len]`.
#[inline]
fn split_point(len: usize, ratio: u8) -> usize {
  if len == 0 {
    return 0;
  }
  // Map both endpoints: 0 -> 0 and 255 -> len.
  // len * ratio fits in usize for any practical fuzz input size.
  (len.wrapping_mul(ratio as usize)) / 255
}

/// Split `data` into two slices at a position derived from `ratio`.
#[inline]
pub fn split_at_ratio(data: &[u8], ratio: u8) -> (&[u8], &[u8]) {
  data.split_at(split_point(data.len(), ratio))
}

/// Build a fixed-size salt-shaped buffer from a fuzzer-provided slice.
///
/// Password-hash fuzz targets (Argon2, scrypt, PHC) need a salt that
/// satisfies the algorithm's minimum length (RFC 9106 §3.1: `MIN_SALT_LEN
/// = 8`). When the fuzzer's slice is empty, the leading half of the
/// returned array is filled with `filler` so the salt is not all-zero;
/// otherwise the slice is repeated cyclically into the buffer. This shape
/// is uniform across every password-hash target.
#[inline]
#[must_use]
pub fn pad_salt_to<const N: usize>(material: &[u8], filler: u8) -> [u8; N] {
  let mut out = [0u8; N];
  if material.is_empty() {
    out[..N / 2].fill(filler);
  } else {
    for (i, slot) in out.iter_mut().enumerate() {
      *slot = material[i.rem_euclid(material.len())];
    }
  }
  out
}

/// Compare an HKDF expand result against an oracle expand result.
///
/// `ours_ok` / `oracle_ok` are `Result::is_ok()` for the expand calls;
/// `ours_okm` / `oracle_okm` are the (possibly-undefined-on-Err) output
/// buffers. The helper asserts both sides agree on success and, on
/// success, agree on bytes.
pub fn assert_hkdf_against_oracle(ours_ok: bool, ours_okm: &[u8], oracle_ok: bool, oracle_okm: &[u8]) {
  assert_eq!(ours_ok, oracle_ok, "hkdf: oracle result mismatch");
  if ours_ok {
    assert_eq!(ours_okm, oracle_okm, "hkdf: oracle bytes mismatch");
  }
}

// Reusable adversarial `Read` / `Write` adapters for fuzzing rscrypto's
// streaming traits. They model real-world short reads/writes by capping the
// per-call byte count and tracking flush events. Used by `traits_io.rs` and
// available for any future streaming-IO target.

#[cfg(feature = "traits_io")]
pub use partial_io::{PartialReader, PartialWriter};

#[cfg(feature = "traits_io")]
mod partial_io {
  use std::io::{self, IoSlice, IoSliceMut, Read, Write};

  /// `Read` adapter that returns at most `max_per_call` bytes per call,
  /// regardless of the destination buffer size. Models adversarial short
  /// reads.
  #[derive(Clone, Debug)]
  pub struct PartialReader<'a> {
    data: &'a [u8],
    pub pos: usize,
    pub max_per_call: usize,
  }

  impl<'a> PartialReader<'a> {
    #[inline]
    #[must_use]
    pub fn new(data: &'a [u8], max_per_call: usize) -> Self {
      Self {
        data,
        pos: 0,
        max_per_call,
      }
    }
  }

  impl Read for PartialReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
      let remaining = &self.data[self.pos..];
      let n = remaining.len().min(buf.len()).min(self.max_per_call);
      buf[..n].copy_from_slice(&remaining[..n]);
      self.pos = self.pos.strict_add(n);
      Ok(n)
    }

    fn read_vectored(&mut self, bufs: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
      let remaining = &self.data[self.pos..];
      let capacity = bufs.iter().fold(0usize, |sum, buf| sum.strict_add(buf.len()));
      let n = remaining.len().min(capacity).min(self.max_per_call);

      let mut copied = 0usize;
      for buf in bufs {
        if copied == n {
          break;
        }
        let take = buf.len().min(n.strict_sub(copied));
        if take == 0 {
          continue;
        }
        buf[..take].copy_from_slice(&remaining[copied..copied.strict_add(take)]);
        copied = copied.strict_add(take);
      }

      self.pos = self.pos.strict_add(n);
      Ok(n)
    }
  }

  /// `Write` adapter that accepts at most `max_per_call` bytes per call
  /// and tracks the flush count. Models adversarial backpressure.
  #[derive(Clone, Debug, Default)]
  pub struct PartialWriter {
    pub inner: Vec<u8>,
    pub flushes: usize,
    pub max_per_call: usize,
  }

  impl PartialWriter {
    #[inline]
    #[must_use]
    pub fn new(max_per_call: usize) -> Self {
      Self {
        inner: Vec::new(),
        flushes: 0,
        max_per_call,
      }
    }
  }

  impl Write for PartialWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
      let n = buf.len().min(self.max_per_call);
      self.inner.extend_from_slice(&buf[..n]);
      Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
      self.flushes = self.flushes.strict_add(1);
      Ok(())
    }

    fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
      let mut remaining = self.max_per_call;
      let mut written = 0usize;

      for buf in bufs {
        let take = remaining.min(buf.len());
        if remaining == 0 {
          break;
        }
        if take == 0 {
          continue;
        }
        self.inner.extend_from_slice(&buf[..take]);
        written = written.strict_add(take);
        remaining = remaining.strict_sub(take);
      }

      Ok(written)
    }
  }
}
