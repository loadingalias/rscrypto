//! Checks for functions that take a message in parts, or give an output in parts.

use core::array::IntoIter;
use std::io::{self, ErrorKind, IoSlice, Read};

use rscrypto::{
  VerificationError,
  traits::{ChecksumCombine, Digest, Mac, Xof},
};

use crate::BitMutation;

/// The lengths of the parts of a message or an output.
pub struct Cuts([u8; 8]);

impl Cuts {
  pub(crate) fn new(lengths: [u8; 8]) -> Self {
    Self(lengths)
  }

  /// Cut `bytes` into nine parts. Each cut can have each position, and a part can be empty.
  pub fn parts<'a>(&self, mut bytes: &'a [u8]) -> [&'a [u8]; 9] {
    let mut parts = [&[][..]; 9];
    for (part, cut) in parts.iter_mut().zip(self.0) {
      // The two high bits scale the length by 1, 4, 16, or 64.
      let len = usize::from(cut & 63).strict_shl(u32::from(cut >> 6).strict_mul(2));
      (*part, bytes) = bytes.split_at(len.min(bytes.len()));
    }
    parts[8] = bytes;
    parts
  }
}

/// Reads the parts of a message. A read fails before each part: with an interruption, or with another error.
pub struct PartReader<'a> {
  parts: IntoIter<&'a [u8], 9>,
  part: &'a [u8],
}

impl<'a> PartReader<'a> {
  pub fn new(message: &'a [u8], cuts: &Cuts) -> Self {
    Self {
      parts: cuts.parts(message).into_iter(),
      part: &[],
    }
  }
}

impl Read for PartReader<'_> {
  fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
    if self.part.is_empty()
      && let Some(part) = self.parts.next()
    {
      self.part = part;
      let is_interruption = self.parts.len().is_multiple_of(2);
      return Err(
        if is_interruption {
          ErrorKind::Interrupted
        } else {
          ErrorKind::Other
        }
        .into(),
      );
    }
    self.part.read(output)
  }
}

/// Compare a digest with the value of an oracle: in one step, and in parts.
pub fn assert_digest<D: Digest>(message: &[u8], cuts: &Cuts, expected: &[u8]) {
  assert_eq!(D::digest(message).as_ref(), expected, "digest in one step");
  assert_stream(D::new(), message, cuts, expected);
}

/// Give the message to `hasher` in parts, and again after a reset.
pub fn assert_stream<D: Digest>(mut hasher: D, message: &[u8], cuts: &Cuts, expected: &[u8]) {
  for pass in ["first", "after a reset"] {
    for part in cuts.parts(message) {
      hasher.update(part);
    }
    assert_eq!(hasher.finalize().as_ref(), expected, "digest in parts, {pass}");
    hasher.reset();
  }
}

/// Squeeze the output of an oracle in parts.
pub fn assert_squeeze(mut reader: impl Xof, cuts: &Cuts, expected: &[u8]) {
  for part in cuts.parts(expected) {
    let mut output = vec![0xa5; part.len()];
    reader.squeeze(&mut output);
    assert_eq!(output, part, "output in parts");
  }
}

/// Give the message to an extendable-output hasher in parts, and again after a reset. Squeeze each output in parts.
#[macro_export]
macro_rules! assert_xof_stream {
  ($hasher:expr, $message:expr, $cuts:expr, $squeezes:expr, $expected:expr) => {{
    let mut hasher = $hasher;
    for _ in 0..2 {
      for part in $cuts.parts($message) {
        hasher.update(part);
      }
      $crate::assert_squeeze(hasher.clone().finalize_xof(), $squeezes, $expected);
      hasher.reset();
    }
  }};
}

/// Compare a tag with the value of an oracle: in one step, and in parts. Refuse the tag after a change.
pub fn assert_mac<M>(key: &[u8], message: &[u8], cuts: &Cuts, mutation: &BitMutation, expected: &[u8])
where
  M: Mac<Tag: for<'a> TryFrom<&'a [u8], Error: core::fmt::Debug>>,
{
  assert_eq!(M::mac(key, message).as_ref(), expected, "tag in one step");
  let mut forged = expected.to_vec();
  mutation.apply(&mut forged);
  let tag = |bytes| M::Tag::try_from(bytes).expect("the tag has the right length");
  let (genuine, forged) = (tag(expected), tag(&forged));
  assert_eq!(M::verify_tag(key, message, &genuine), Ok(()));
  assert_eq!(M::verify_tag(key, message, &forged), Err(VerificationError::new()));

  let mut mac = M::new(key);
  for pass in ["first", "after a reset"] {
    for part in cuts.parts(message) {
      mac.update(part);
    }
    assert_eq!(mac.finalize().as_ref(), expected, "tag in parts, {pass}");
    assert_eq!(mac.verify(&genuine), Ok(()));
    assert_eq!(mac.verify(&forged), Err(VerificationError::new()));
    mac.reset();
  }
}

/// Compare a checksum with the value of an oracle: in one step, in parts, and from the checksums of the parts.
pub fn assert_checksum<C: ChecksumCombine>(data: &[u8], cuts: &Cuts, expected: C::Output) {
  assert_eq!(C::checksum(data), expected, "checksum in one step");
  let parts = cuts.parts(data);
  let combined = parts.iter().fold(C::checksum(&[]), |sum, part| {
    C::combine(sum, C::checksum(part), part.len())
  });
  assert_eq!(combined, expected, "combined checksum");

  // The checksum of the first part continues in a new hasher.
  let mut checksum = C::with_initial(C::checksum(parts[0]));
  parts[1..].iter().for_each(|part| checksum.update(part));
  assert_eq!(checksum.finalize(), expected, "resumed checksum");
  for form in ["in parts", "from slices", "from I/O slices"] {
    checksum.reset();
    match form {
      "in parts" => parts.iter().for_each(|part| checksum.update(part)),
      "from slices" => checksum.update_vectored(&parts),
      _ => checksum.update_io_slices(&parts.map(IoSlice::new)),
    }
    assert_eq!(checksum.finalize(), expected, "checksum {form} after a reset");
  }
}

/// Give the data to a buffered checksum in parts, and again after a reset.
#[macro_export]
macro_rules! assert_buffered {
  ($checksum:expr, $data:expr, $cuts:expr, $expected:expr) => {{
    let mut checksum = $checksum;
    for _ in 0..2 {
      $cuts.parts($data).iter().for_each(|part| checksum.update(part));
      assert_eq!(checksum.finalize(), $expected, "buffered checksum");
      checksum.reset();
    }
  }};
}
