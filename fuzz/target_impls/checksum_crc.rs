use rscrypto::{Checksum as _, Crc16Ccitt, Crc16Ibm, Crc24OpenPgp, Crc32, Crc32Bzip2, Crc32C, Crc64, Crc64Nvme};
use rscrypto_fuzz::{FuzzInput, assert_buffered, assert_checksum, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let data = &some_or_return!(input.repeated_rest())[..];

  macro_rules! check {
    ($crc:ident, $word:ty, $oracle:ident) => {{
      let expected = crc::Crc::<$word>::new(&crc::$oracle).checksum(data);
      assert_checksum::<$crc>(data, &cuts, expected);
      assert_buffered!($crc::buffered(), data, &cuts, expected);
      let [head, tail @ ..] = cuts.parts(data);
      let mut resumed = $crc::resume($crc::checksum(head));
      tail.iter().for_each(|part| resumed.update(part));
      assert_eq!(resumed.finalize(), expected);
    }};
  }
  check!(Crc16Ccitt, u16, CRC_16_IBM_SDLC);
  check!(Crc16Ibm, u16, CRC_16_ARC);
  check!(Crc24OpenPgp, u32, CRC_24_OPENPGP);
  check!(Crc32, u32, CRC_32_ISO_HDLC);
  check!(Crc32C, u32, CRC_32_ISCSI);
  check!(Crc32Bzip2, u32, CRC_32_BZIP2);
  check!(Crc64, u64, CRC_64_XZ);
  check!(Crc64Nvme, u64, CRC_64_NVME);
}
