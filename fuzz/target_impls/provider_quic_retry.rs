use aes_gcm::{
  Aes128Gcm, KeyInit,
  aead::{Aead, Payload},
};
use rscrypto_fuzz::{FuzzInput, some_or_return};
use rscrypto_rustls::quic::{is_valid_retry, retry_integrity_tag};
use rustls::quic::Version;

/// The oracle computes each tag with the fixed keys of RFC 9001, section 5.8, and RFC 9369, section 3.3.3.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [version, id_len, kind] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let id: [u8; 32] = some_or_return!(input.bytes());
  let (retry, noise) = some_or_return!(input.split_rest());

  let id = &id[..usize::from(id_len % 33)];
  let (version, key, nonce) = match version % 2 {
    0 => (
      Version::V1,
      0xbe0c_690b_9f66_575a_1d76_6b54_e368_c84e_u128,
      0x4615_99d3_5d63_2bf2_2398_25bb_u128,
    ),
    _ => (
      Version::V2,
      0x8fb4_b01b_56ac_48e2_60fb_cbce_ad7c_cc92,
      0xd869_69bc_2d7c_6d99_90ef_b04a,
    ),
  };
  let cipher = Aes128Gcm::new(&key.to_be_bytes().into());
  let nonce = nonce.to_be_bytes();
  let nonce = nonce[4..].try_into().expect("the nonce has 12 bytes");
  let tag = |retry: &[u8]| {
    let len = u8::try_from(id.len()).ok().filter(|len| *len <= 20)?;
    let aad = [&[len], id, retry].concat();
    let tag = cipher.encrypt(nonce, Payload { msg: &[], aad: &aad });
    Some(tag.expect("the packet is short"))
  };

  let expected = tag(retry);
  assert_eq!(retry_integrity_tag(version, id, retry).map(Vec::from), expected);
  let mut packet = [retry, &expected.unwrap_or_default()].concat();
  mutation.change_any(kind, noise, &mut packet);
  let is_valid = packet
    .split_last_chunk::<16>()
    .is_some_and(|(retry, sent)| tag(retry).is_some_and(|tag| tag == sent));
  assert_eq!(is_valid_retry(version, id, &packet), is_valid);
}
