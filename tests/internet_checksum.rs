//! The Internet checksum against published examples and against modular
//! arithmetic, which needs no 16-bit words, carries, or byte order.

#![cfg(feature = "internet-checksum")]

use core::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use rscrypto::InternetChecksum;

const IPV4: (IpAddr, IpAddr) = (
  IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)),
  IpAddr::V4(Ipv4Addr::new(198, 51, 100, 254)),
);
const IPV6: (IpAddr, IpAddr) = (
  IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 0, 0x1234, 0xfedc, 0, 0, 1)),
  IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 0xffff, 0, 0, 0, 0x8a2e, 0x7334)),
);

/// A captured IPv4 header with the checksum 0xb861.
const HEADER: [u8; 20] = [
  0x45, 0x00, 0x00, 0x73, 0x00, 0x00, 0x40, 0x00, 0x40, 0x11, 0xb8, 0x61, 0xc0, 0xa8, 0x00, 0x01, 0xc0, 0xa8, 0x00,
  0xc7,
];

/// The checksum of `data` in modular arithmetic. 2^16 is 1 modulo 65,535, so the
/// ones' complement sum of the 16-bit words is the big-endian number `data`
/// modulo 65,535. Only zero data has the sum zero: each other multiple of
/// 65,535 has the sum 65,535.
fn oracle(data: &[u8]) -> u16 {
  let padding = data.len() % 2;
  let number = data
    .iter()
    .copied()
    .chain(core::iter::repeat_n(0, padding))
    .fold(0_u32, |number, digit| {
      number.strict_mul(256).strict_add(u32::from(digit)) % 65_535
    });
  let sum = match number {
    0 if data.iter().any(|&digit| digit != 0) => 65_535,
    number => number,
  };
  !u16::try_from(sum).expect("a sum of 16 bits")
}

/// `packet` with zeros in the checksum field at `field`.
fn without_field(packet: &[u8], field: usize) -> Vec<u8> {
  let mut packet = packet.to_vec();
  packet.iter_mut().skip(field).take(2).for_each(|byte| *byte = 0);
  packet
}

fn ipv4_oracle(header: &[u8]) -> u16 {
  oracle(&without_field(header, 10))
}

fn udp_oracle((source, destination): (IpAddr, IpAddr), datagram: &[u8]) -> u16 {
  let length = u32::try_from(datagram.len())
    .expect("a length of 32 bits")
    .to_be_bytes();
  let octets = |address| match address {
    IpAddr::V4(address) => address.octets().to_vec(),
    IpAddr::V6(address) => address.octets().to_vec(),
  };
  let numbers = if source.is_ipv4() {
    // RFC 768: zero, the protocol, and the length in 16 bits follow the addresses.
    [&[0, 17], &length[2..]].concat()
  } else {
    // RFC 8200 section 8.1: the length in 32 bits, zeros, and the next header follow them.
    [&length[..], &[0, 0, 0, 17]].concat()
  };
  let packet = [octets(source), octets(destination), numbers, without_field(datagram, 6)];
  match oracle(&packet.concat()) {
    0 => 0xffff,
    checksum => checksum,
  }
}

#[test]
fn published_examples_match() {
  // RFC 1071 section 3: these eight bytes have the sum 0xddf2.
  let mut header = [0; 20];
  header[..8].copy_from_slice(&[0x00, 0x01, 0xf2, 0x03, 0xf4, 0xf5, 0xf6, 0xf7]);
  assert_eq!(InternetChecksum::ipv4_header(&header), !0xddf2);

  // Forouzan, "Data Communications and Networking", 4th edition, figure 23.11.
  assert_eq!(
    InternetChecksum::udp(
      IpAddr::from([153, 18, 8, 105]),
      IpAddr::from([171, 2, 14, 10]),
      b"\x04\x3f\x00\x0d\x00\x0f\x00\x00TESTING",
    ),
    0x6914
  );
}

#[test]
fn checksums_match_modular_arithmetic_at_each_length_and_alignment() {
  // The sum is reduced after each 131,072 bytes. Bytes of 0xff make each partial sum the largest.
  let ones = vec![0xff; 1_048_583];
  let mixed: Vec<u8> = (0..ones.len())
    .map(|index| index.wrapping_mul(131).wrapping_add(index >> 8).to_le_bytes()[0])
    .collect();
  for length in (0..=300).chain(131_066..=131_078).chain([65_535, 1_048_579]) {
    for offset in 0..4_usize {
      for data in [&ones, &mixed] {
        let packet = &data[offset..offset.strict_add(length)];
        assert_eq!(
          InternetChecksum::ipv4_header(packet),
          ipv4_oracle(packet),
          "header of {length} bytes at offset {offset}"
        );
        for addresses in [IPV4, IPV6] {
          if length <= 65_535 || addresses == IPV6 {
            assert_eq!(
              InternetChecksum::udp(addresses.0, addresses.1, packet),
              udp_oracle(addresses, packet),
              "datagram of {length} bytes at offset {offset} from {}",
              addresses.0
            );
          }
        }
      }
    }
  }
}

/// RFC 768 and RFC 8200 section 8.1 reserve zero for "no checksum" and send
/// 0xffff instead. An IPv4 header has no such rule.
#[test]
fn only_udp_replaces_a_zero_checksum() {
  for addresses in [IPV4, IPV6] {
    let mut datagram = [0x04, 0x3f, 0x00, 0x0d, 0, 10, 0, 0, 0, 0];
    // The sum plus its own complement is 0xffff, whose complement is zero.
    let payload = udp_oracle(addresses, &datagram);
    datagram[8..].copy_from_slice(&payload.to_be_bytes());
    assert_eq!(InternetChecksum::udp(addresses.0, addresses.1, &datagram), 0xffff);
  }

  let mut header = HEADER;
  header[4..6].fill(0);
  let identification = ipv4_oracle(&header);
  header[4..6].copy_from_slice(&identification.to_be_bytes());
  assert_eq!(InternetChecksum::ipv4_header(&header), 0);
  // RFC 1624: an incremental update can leave 0xffff, which is also zero in ones' complement.
  for field in [[0x00, 0x00], [0xff, 0xff]] {
    header[10..12].copy_from_slice(&field);
    assert!(InternetChecksum::verify_ipv4_header(&header), "{field:02x?}");
  }
}

#[test]
fn verification_rejects_each_changed_bit() {
  assert!(InternetChecksum::verify_ipv4_header(&HEADER));
  for bit in 0..HEADER.len().strict_mul(8) {
    let mut changed = HEADER;
    changed[bit / 8] ^= 1 << (bit % 8);
    assert!(!InternetChecksum::verify_ipv4_header(&changed), "bit {bit}");
  }
  assert!(!InternetChecksum::verify_ipv4_header(&[0; 20]), "a cleared buffer");
}
