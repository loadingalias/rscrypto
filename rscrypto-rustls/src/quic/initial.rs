//! Initial keys and Retry integrity for QUIC v1 and v2 (RFC 9001, sections 5.2 and 5.8; RFC 9369, section 3.3).

use alloc::vec::Vec;

use rscrypto::aead::{Nonce96, expert::AeadWithNonce};
use rscrypto::{Aes128Gcm, Aes128GcmKey, Aes128GcmTag};
use rustls::quic::{Keys, Side, Suite, Version};

/// Maximum length of a connection ID in QUIC v1 and v2 (RFC 9000, section 17.2).
pub const MAX_CONNECTION_ID_LEN: usize = 20;

/// Length of a Retry integrity tag (RFC 9001, section 5.8).
pub const RETRY_INTEGRITY_TAG_LEN: usize = 16;

// The public fixed Retry key and nonce of each version: RFC 9001 section 5.8 and RFC 9369 section 3.3.3.
const RETRY_V1: ([u8; 16], [u8; 12]) = (
  [
    0xbe, 0x0c, 0x69, 0x0b, 0x9f, 0x66, 0x57, 0x5a, 0x1d, 0x76, 0x6b, 0x54, 0xe3, 0x68, 0xc8, 0x4e,
  ],
  [0x46, 0x15, 0x99, 0xd3, 0x5d, 0x63, 0x2b, 0xf2, 0x23, 0x98, 0x25, 0xbb],
);
const RETRY_V2: ([u8; 16], [u8; 12]) = (
  [
    0x8f, 0xb4, 0xb0, 0x1b, 0x56, 0xac, 0x48, 0xe2, 0x60, 0xfb, 0xcb, 0xce, 0xad, 0x7c, 0xcc, 0x92,
  ],
  [0xd8, 0x69, 0x69, 0xbc, 0x2d, 0x7c, 0x6d, 0x99, 0x90, 0xef, 0xb0, 0x4a],
);

/// Derive the Initial packet and header keys of `version` for one endpoint.
///
/// `client_dst_connection_id` is the Destination Connection ID field of the
/// client's first Initial packet, or of its Initial packets after a Retry.
/// `side` names the local endpoint: `local` keys protect its packets and
/// `remote` keys remove the peer's protection. Initial packets always use
/// AES-128-GCM and AES-128 header protection, independent of the negotiated
/// suite (RFC 9001, section 5.2). Each version has its own salt and labels
/// (RFC 9369, section 3.3). Rustls derives later packet-space keys.
pub fn initial_keys(version: Version, client_dst_connection_id: &[u8], side: Side) -> Keys {
  let suite = Suite::try_from(crate::cipher_suite::TLS13_AES_128_GCM_SHA256).expect("static QUIC suite");
  Keys::initial(version, suite, client_dst_connection_id, side)
}

/// Compute the integrity tag of a Retry packet of `version` (RFC 9001, section 5.8).
///
/// `retry` holds the Retry packet from its first byte through the Retry Token
/// field. `original_dst_connection_id` is the Destination Connection ID of
/// the client Initial packet that this Retry answers. Append the returned tag
/// to complete the packet.
///
/// Returns `None` if `original_dst_connection_id` exceeds
/// [`MAX_CONNECTION_ID_LEN`] bytes, or if this crate has no Retry key for `version`.
#[must_use]
pub fn retry_integrity_tag(
  version: Version,
  original_dst_connection_id: &[u8],
  retry: &[u8],
) -> Option<[u8; RETRY_INTEGRITY_TAG_LEN]> {
  let (key, nonce) = match version {
    Version::V1 => RETRY_V1,
    Version::V2 => RETRY_V2,
    // A version that rustls adds later has no Retry key here, so no tag verifies.
    _ => return None,
  };
  let aad = retry_aad(original_dst_connection_id, retry)?;
  let tag = Aes128Gcm::new(&Aes128GcmKey::from_bytes(key))
    .encrypt_in_place(&Nonce96::from_bytes(nonce), &aad, &mut [])
    .expect("Retry has an empty plaintext");
  Some(*tag.as_bytes())
}

/// Check the integrity tag of a received Retry packet of `version` (RFC 9001, section 5.8).
///
/// `packet` holds the complete Retry packet, ending in its 16-byte integrity
/// tag. `original_dst_connection_id` is the Destination Connection ID of the
/// client's first Initial packet. A client must discard a Retry that fails this
/// check.
///
/// Returns `false` for a wrong tag, a packet shorter than the tag, an
/// original connection ID longer than [`MAX_CONNECTION_ID_LEN`] bytes, or a
/// version for which this crate has no Retry key.
#[must_use]
pub fn is_valid_retry(version: Version, original_dst_connection_id: &[u8], packet: &[u8]) -> bool {
  let Some((body, tag)) = packet.split_last_chunk::<RETRY_INTEGRITY_TAG_LEN>() else {
    return false;
  };
  retry_integrity_tag(version, original_dst_connection_id, body).is_some_and(|expected| {
    Aes128GcmTag::from_bytes(expected)
      .ct_eq(&Aes128GcmTag::from_bytes(*tag))
      .declassify()
  })
}

/// The Retry pseudo-packet: the original connection ID with its length, then the packet without its tag.
fn retry_aad(cid: &[u8], packet: &[u8]) -> Option<Vec<u8>> {
  if cid.len() > MAX_CONNECTION_ID_LEN {
    return None;
  }
  let length = u8::try_from(cid.len()).expect("the length is at most 20");
  let mut aad = Vec::with_capacity(1usize.strict_add(cid.len()).strict_add(packet.len()));
  aad.push(length);
  aad.extend_from_slice(cid);
  aad.extend_from_slice(packet);
  Some(aad)
}
