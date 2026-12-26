//! The Internet checksum (RFC 1071) of IPv4 headers and UDP datagrams.

use core::net::IpAddr;

/// Offset of the checksum field in an IPv4 header (RFC 791 section 3.1).
const IPV4_FIELD: usize = 10;
/// Offset of the checksum field in a UDP header (RFC 768).
const UDP_FIELD: usize = 6;
/// The UDP protocol number, as the pseudo-headers of RFC 768 and RFC 8200 section 8.1 hold it.
const UDP_PROTOCOL: [u8; 2] = [0, 17];
/// Bytes between two reductions of a sum. The words of one block add less than 2^47.
const BLOCK: usize = 1 << 17;

/// The Internet checksum fields of IPv4 headers and UDP datagrams (**NOT CRYPTO**).
///
/// Use it in a program that builds or reads whole packets, such as an AF_XDP
/// backend, when the network card does not compute the checksums. The checksum
/// is the ones' complement of the sum that
/// [RFC 1071](https://www.rfc-editor.org/rfc/rfc1071.html) defines. It detects
/// accidental corruption only.
///
/// Each function returns the field as a number, whose [`u16::to_be_bytes`] are
/// the two bytes in the packet.
///
/// # Examples
///
/// ```rust
/// use rscrypto::InternetChecksum;
///
/// let mut header = [
///   0x45, 0, 0, 0x73, 0, 0, 0x40, 0, 0x40, 0x11, 0, 0, 192, 168, 0, 1, 192, 168, 0, 199,
/// ];
/// let checksum = InternetChecksum::ipv4_header(&header);
/// header[10..12].copy_from_slice(&checksum.to_be_bytes());
///
/// assert_eq!(checksum, 0xb861);
/// assert!(InternetChecksum::verify_ipv4_header(&header));
/// ```
#[derive(Clone, Copy, Debug)]
pub struct InternetChecksum;

impl InternetChecksum {
  /// The checksum field of an IPv4 header.
  ///
  /// `header` is the whole header with its options. The function ignores the
  /// current value of the field.
  #[must_use]
  pub fn ipv4_header(header: &[u8]) -> u16 {
    !fold(sum_without(header, IPV4_FIELD))
  }

  /// Whether the checksum field of a received IPv4 header is correct.
  ///
  /// `header` is the whole header with its options. The function checks no
  /// other field.
  #[must_use = "a header with a wrong checksum must be discarded"]
  pub fn verify_ipv4_header(header: &[u8]) -> bool {
    fold(sum(header)) == u16::MAX
  }

  /// The checksum field of a UDP datagram over IPv4 or IPv6.
  ///
  /// `datagram` is the UDP header and its payload. Both addresses have the same
  /// IP version. The function ignores the current value of the field, so a
  /// receiver compares the result with the field. The result is never zero:
  /// a zero field means that the sender computed no checksum.
  #[must_use]
  pub fn udp(source: IpAddr, destination: IpAddr, datagram: &[u8]) -> u16 {
    let address = |address| match address {
      IpAddr::V4(address) => sum(&address.octets()),
      IpAddr::V6(address) => sum(&address.octets()),
    };
    // Zero bytes add nothing, so one sum covers the pseudo-headers of both IP versions.
    let pseudo_header = address(source)
      .strict_add(address(destination))
      .strict_add(sum(&UDP_PROTOCOL))
      .strict_add(sum(&datagram.len().to_be_bytes()));
    match !fold(pseudo_header.strict_add(sum_without(datagram, UDP_FIELD))) {
      0 => u16::MAX,
      checksum => checksum,
    }
  }
}

/// [`sum`] of `packet` without the two bytes at the even offset `field`.
fn sum_without(packet: &[u8], field: usize) -> u64 {
  let (before, rest) = packet.split_at_checked(field).unwrap_or((packet, &[]));
  sum(before).strict_add(sum(rest.get(2..).unwrap_or_default()))
}

/// The sum of the 16-bit words of `data`, below 2^48. A zero byte completes an odd last word.
///
/// RFC 1071 section 2 permits native byte order, which only swaps the bytes of the result, and
/// words of 32 bits, whose sums hold the sums of both halves.
fn sum(data: &[u8]) -> u64 {
  data.chunks(BLOCK).fold(0, |sum, block| {
    let (words, rest) = block.as_chunks::<4>();
    let byte = |index| rest.get(index).copied().unwrap_or(0);
    let last = u32::from_ne_bytes([byte(0), byte(1), byte(2), 0]);
    let block = words
      .iter()
      .map(|word| u64::from(u32::from_ne_bytes(*word)))
      .sum::<u64>();
    (sum & 0xffff_ffff)
      .strict_add(sum >> 32)
      .strict_add(block)
      .strict_add(u64::from(last))
  })
}

/// Reduce `sum` to 16 bits with the end-around carry, and return it in the byte order of the host.
fn fold(mut sum: u64) -> u16 {
  while sum > 0xffff {
    sum = (sum & 0xffff).strict_add(sum >> 16);
  }
  #[expect(clippy::cast_possible_truncation, reason = "the loop leaves 16 bits")]
  u16::from_be(sum as u16)
}
