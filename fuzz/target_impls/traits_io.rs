use std::io::{IoSlice, IoSliceMut, Read, Write};

use rscrypto::{Blake3, Checksum as _, Crc32C, Digest as _};
use rscrypto_fuzz::{FuzzInput, PartialReader, PartialWriter, some_or_return};

const CRC: crc::Crc<u32> = crc::Crc::<u32>::new(&crc::CRC_32_ISCSI);

fn vectored_lens(control: u8) -> [usize; 3] {
  [
    usize::from(control & 0x0F),
    usize::from((control.rotate_left(3) & 0x0F).strict_add(1)),
    usize::from(control.rotate_left(6) & 0x0F),
  ]
}

fn read_step(reader: &mut impl Read, data: &[u8], op: Option<u8>, limit: usize) -> usize {
  // A scalar read requests at most 63 bytes. The three vectors request at most 15 + 16 + 15.
  let mut buf = [0; 63];
  let n = match op {
    Some(op) if op.is_multiple_of(3) => reader.read(&mut buf[..usize::from(op >> 2)]),
    Some(op) if op % 3 == 1 => {
      let [a, b, c] = vectored_lens(op);
      let (first, rest) = buf.split_at_mut(a);
      let (second, rest) = rest.split_at_mut(b);
      reader.read_vectored(&mut [
        IoSliceMut::new(first),
        IoSliceMut::new(second),
        IoSliceMut::new(&mut rest[..c]),
      ])
    }
    Some(_) => {
      assert_eq!(reader.read(&mut []).expect("empty read"), 0);
      return 0;
    }
    None => reader.read(&mut buf[..limit.strict_add(1)]),
  }
  .expect("read");
  assert_eq!(buf[..n], data[..n]);
  n
}

fn write_step(writer: &mut impl Write, data: &[u8], op: Option<u8>, limit: usize) -> usize {
  match op {
    Some(op) if op.is_multiple_of(4) => writer.write(&data[..data.len().min(usize::from(op >> 2))]),
    Some(op) if op % 4 == 1 => {
      let [a, b, c] = vectored_lens(op);
      let (first, rest) = data.split_at(data.len().min(a));
      let (second, rest) = rest.split_at(rest.len().min(b));
      writer.write_vectored(&[
        IoSlice::new(first),
        IoSlice::new(second),
        IoSlice::new(&rest[..rest.len().min(c)]),
      ])
    }
    Some(op) if op % 4 == 2 => {
      assert_eq!(writer.write(&[]).expect("empty write"), 0);
      return 0;
    }
    Some(_) => writer.flush().map(|()| 0),
    None => writer.write(&data[..data.len().min(limit.strict_add(1))]),
  }
  .expect("write")
}

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [read, write] = some_or_return!(input.bytes()).map(|limit| usize::from(limit % 32).strict_add(1));
  let (ops, payload) = some_or_return!(input.split_rest());
  let ops = ops.iter().copied().take(32);
  let expected = (CRC.checksum(payload), *blake3::hash(payload).as_bytes());

  let mut checksum = Crc32C::reader(PartialReader::new(payload, read));
  let mut digest = Blake3::reader(PartialReader::new(payload, read));
  let mut crc = CRC.digest();
  let mut hash = blake3::Hasher::new();
  let mut rest = payload;
  // Start with an empty read and a vectored read. Then drain through EOF.
  let mut reads = [2, 1].into_iter().chain(ops.clone());
  loop {
    let op = reads.next();
    let n = read_step(&mut checksum, rest, op, read);
    assert_eq!(read_step(&mut digest, rest, op, read), n);
    let (part, tail) = rest.split_at(n);
    rest = tail;
    crc.update(part);
    hash.update(part);
    assert_eq!(checksum.checksum(), crc.clone().finalize());
    assert_eq!(digest.digest(), *hash.finalize().as_bytes());
    if op.is_none() && n == 0 {
      assert!(rest.is_empty());
      break;
    }
  }
  let (reader, sum) = checksum.into_parts();
  let (other, result) = digest.into_parts();
  assert_eq!([reader.pos, other.pos], [payload.len(); 2]);
  assert_eq!((sum, result), expected);

  let mut checksum = Crc32C::writer(PartialWriter::new(write));
  let mut digest = Blake3::writer(PartialWriter::new(write));
  let mut crc = CRC.digest();
  let mut hash = blake3::Hasher::new();
  let mut rest = payload;
  // Start with an empty write and a flush. Check each short write until the payload is complete.
  let mut writes = [2, 3].into_iter().chain(ops);
  loop {
    let op = writes.next();
    if op.is_none() && rest.is_empty() {
      break;
    }
    let n = write_step(&mut checksum, rest, op, write);
    assert_eq!(write_step(&mut digest, rest, op, write), n);
    assert!(op.is_some() || n > 0, "write made no progress");
    let (part, tail) = rest.split_at(n);
    rest = tail;
    crc.update(part);
    hash.update(part);
    assert_eq!(checksum.checksum(), crc.clone().finalize());
    assert_eq!(digest.digest(), *hash.finalize().as_bytes());
  }
  assert_eq!(checksum.write(&[]).expect("empty write"), 0);
  assert_eq!(digest.write(&[]).expect("empty write"), 0);
  checksum.flush().expect("flush");
  digest.flush().expect("flush");
  let (writer, sum) = checksum.into_parts();
  let (other, result) = digest.into_parts();
  for inner in [writer, other] {
    assert_eq!(inner.inner, payload);
    assert!(inner.flushes > 0, "writer did not forward flush");
  }
  assert_eq!((sum, result), expected);
}
