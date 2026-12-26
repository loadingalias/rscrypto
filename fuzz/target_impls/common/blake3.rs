use rscrypto::{Blake3, Blake3XofReader, Digest as _};
use rscrypto_fuzz::{Cuts, FuzzInput, PartReader, assert_squeeze, assert_stream, assert_xof_stream};

/// The part of an input that all modes share.
struct Stream {
  cuts: Cuts,
  squeezes: Cuts,
  position: u64,
  output_len: usize,
  message: Vec<u8>,
}

impl Stream {
  fn new(input: &mut FuzzInput<'_>) -> Option<Self> {
    let [cuts, squeezes] = [input.cuts()?, input.cuts()?];
    let position = u64::from_le_bytes(input.bytes()?);
    let output_len = usize::from(u16::from_le_bytes(input.bytes()?) % 2049);
    Some(Self {
      cuts,
      squeezes,
      position,
      output_len,
      message: input.repeated_rest()?,
    })
  }

  /// Compare one mode with the oracle: the digest, the output from its start, and the output from any position.
  fn check(&self, hasher: Blake3, mut reader: Blake3XofReader, mut oracle: blake3::Hasher) {
    let Self {
      cuts,
      squeezes,
      message,
      ..
    } = self;
    oracle.update(message);
    let digest = *oracle.finalize().as_bytes();
    assert_stream(hasher.clone(), message, cuts, &digest);

    // The bytes before an error stay in the state, and the next call goes on after them.
    let mut resumed = hasher.clone();
    let mut parts = PartReader::new(message, cuts);
    while let Err(error) = resumed.update_reader(&mut parts) {
      assert_eq!(error.kind(), std::io::ErrorKind::Other);
    }
    assert_eq!(resumed.finalize(), digest);

    let mut output = oracle.finalize_xof();
    let mut expected = vec![0; self.output_len];
    output.fill(&mut expected);
    assert_squeeze(reader.clone(), squeezes, &expected);
    assert_xof_stream!(hasher, message, cuts, squeezes, &expected);

    reader.set_position(self.position);
    assert_eq!(reader.position(), self.position);
    output.set_position(self.position);
    output.fill(&mut expected);
    let read = u64::try_from(self.output_len).expect("the output is short");
    let mut bytes = vec![0xa5; self.output_len];
    reader.squeeze(&mut bytes);
    assert_eq!(bytes, expected);
    assert_eq!(reader.position(), self.position.wrapping_add(read));
  }
}
