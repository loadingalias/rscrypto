//! CRC-32 property tests: cross-library validation.
//!
//! These tests validate our CRC-32 implementations against:
//! 1. The `crc-fast` crate as an external reference

// Proptest uses getcwd() which fails under Miri isolation.
#![cfg(not(miri))]
#![cfg(feature = "crc32")]

use crc_fast::CrcAlgorithm;
use proptest::prelude::*;
use rscrypto::{Checksum, ChecksumCombine, Crc32, Crc32Bzip2, Crc32C};

fn reference_u32(value: u64) -> u32 {
  u32::try_from(value).expect("CRC-32 reference output must fit in 32 bits")
}

proptest! {
  // Cross-validation against crc-fast-rust

  #[test]
  fn crc32_matches_crc_fast_rust(data in proptest::collection::vec(any::<u8>(), 0..=4096)) {
    let ours = Crc32::checksum(&data);
    let reference = reference_u32(crc_fast::checksum(CrcAlgorithm::Crc32IsoHdlc, &data));
    prop_assert_eq!(ours, reference);
  }

  #[test]
  fn crc32c_matches_crc_fast_rust(data in proptest::collection::vec(any::<u8>(), 0..=4096)) {
    let ours = Crc32C::checksum(&data);
    let reference = reference_u32(crc_fast::checksum(CrcAlgorithm::Crc32Iscsi, &data));
    prop_assert_eq!(ours, reference);
  }

  #[test]
  fn crc32_streaming_matches_crc_fast_rust(data in proptest::collection::vec(any::<u8>(), 0..=4096), chunk in 1usize..=257) {
    let mut ours = Crc32::new();
    let mut reference = crc_fast::Digest::new(CrcAlgorithm::Crc32IsoHdlc);

    for part in data.chunks(chunk) {
      ours.update(part);
      reference.update(part);
    }

    prop_assert_eq!(ours.finalize(), reference_u32(reference.finalize()));
  }

  #[test]
  fn crc32c_streaming_matches_crc_fast_rust(data in proptest::collection::vec(any::<u8>(), 0..=4096), chunk in 1usize..=257) {
    let mut ours = Crc32C::new();
    let mut reference = crc_fast::Digest::new(CrcAlgorithm::Crc32Iscsi);

    for part in data.chunks(chunk) {
      ours.update(part);
      reference.update(part);
    }

    prop_assert_eq!(ours.finalize(), reference_u32(reference.finalize()));
  }

  #[test]
  fn crc32_bzip2_streaming_matches_crc_fast_rust(data in proptest::collection::vec(any::<u8>(), 0..=4096), chunk in 1usize..=257) {
    let reference = reference_u32(crc_fast::checksum(CrcAlgorithm::Crc32Bzip2, &data));
    let mut ours = Crc32Bzip2::new();
    for part in data.chunks(chunk) {
      ours.update(part);
    }

    prop_assert_eq!(ours.finalize(), reference);
    prop_assert_eq!(Crc32Bzip2::checksum(&data), reference);
  }

  #[test]
  fn crc32_combine_matches_crc_fast_rust(data in proptest::collection::vec(any::<u8>(), 0..=4096), split in any::<usize>()) {
    let split = split.strict_rem(data.len().strict_add(1));
    let (a, b) = data.split_at(split);

    let crc_a = Crc32::checksum(a);
    let crc_b = Crc32::checksum(b);
    let combined = Crc32::combine(crc_a, crc_b, b.len());

    let ref_crc_a = crc_fast::checksum(CrcAlgorithm::Crc32IsoHdlc, a);
    let ref_crc_b = crc_fast::checksum(CrcAlgorithm::Crc32IsoHdlc, b);
    let ref_combined = reference_u32(crc_fast::checksum_combine(
      CrcAlgorithm::Crc32IsoHdlc,
      ref_crc_a,
      ref_crc_b,
      u64::try_from(b.len()).expect("test input length must fit in u64"),
    ));

    prop_assert_eq!(combined, ref_combined);
  }

  #[test]
  fn crc32c_combine_matches_crc_fast_rust(data in proptest::collection::vec(any::<u8>(), 0..=4096), split in any::<usize>()) {
    let split = split.strict_rem(data.len().strict_add(1));
    let (a, b) = data.split_at(split);

    let crc_a = Crc32C::checksum(a);
    let crc_b = Crc32C::checksum(b);
    let combined = Crc32C::combine(crc_a, crc_b, b.len());

    let ref_crc_a = crc_fast::checksum(CrcAlgorithm::Crc32Iscsi, a);
    let ref_crc_b = crc_fast::checksum(CrcAlgorithm::Crc32Iscsi, b);
    let ref_combined = reference_u32(crc_fast::checksum_combine(
      CrcAlgorithm::Crc32Iscsi,
      ref_crc_a,
      ref_crc_b,
      u64::try_from(b.len()).expect("test input length must fit in u64"),
    ));

    prop_assert_eq!(combined, ref_combined);
  }
}

#[test]
fn test_vectors_crc32() {
  assert_eq!(Crc32::checksum(b"123456789"), 0xCBF4_3926);
}

#[test]
fn test_vectors_crc32_bzip2() {
  assert_eq!(Crc32Bzip2::checksum(b"123456789"), 0xFC89_1918);
}

#[test]
fn test_vectors_crc32c() {
  assert_eq!(Crc32C::checksum(b"123456789"), 0xE306_9283);
}
