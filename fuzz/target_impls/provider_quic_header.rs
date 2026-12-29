use aes::{
  Aes128, Aes256,
  cipher::{Array, BlockCipherEncrypt, KeyInit as _, consts::U16},
};
use aes_gcm::{
  Aes128Gcm,
  aead::{Aead as _, Payload},
};
use chacha20::cipher::{KeyIvInit as _, StreamCipherCore as _};
use hkdf::Hkdf;
use rscrypto_fuzz::{FuzzInput, some_or_return};
use rscrypto_rustls::quic::{self, initial_keys};
use rustls::{
  Error,
  crypto::cipher::AeadKey,
  quic::{DirectionalKeys, HeaderProtectionKey, Side, Version},
};
use sha2::Sha256;

/// The oracle derives the Initial keys (RFC 9001, section 5.2) and makes each mask (RFC 9001, section 5.4).
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [suite, side, first, sample_len, number_len] = some_or_return!(input.bytes());
  let number: [u8; 8] = some_or_return!(input.bytes());
  let sample: [u8; 32] = some_or_return!(input.bytes());
  let key: [u8; 32] = some_or_return!(input.bytes());
  let packet = Packet {
    first,
    number,
    number_len: usize::from(number_len % 9),
    sample: &sample[..usize::from(sample_len % 33)],
  };

  let (version, salt, prefix) = match suite % 4 {
    0 => (
      Version::V1,
      (0x3876_2cf7_f559_34b3_4d17_9ae6_a4c8_0cad_u128, 0xccbb_7f0a_u32),
      "quic",
    ),
    1 => (
      Version::V2,
      (0x0ded_e3de_f700_a6db_8193_81be_6e26_9dcb, 0xf9bd_2ed9),
      "quicv2",
    ),
    2 => {
      let ours = quic::AES_256_GCM.header_protection_key(AeadKey::from(key));
      return packet.assert_header(&*ours, aes_mask(Aes256::new(&key.into())));
    }
    _ => {
      let ours = quic::CHACHA20_POLY1305.header_protection_key(AeadKey::from(key));
      return packet.assert_header(&*ours, |sample| chacha20_mask(&key, sample));
    }
  };
  let salt = [&salt.0.to_be_bytes()[..], &salt.1.to_be_bytes()].concat();
  let id = input.rest();
  let secret = Hkdf::new(Some(&salt), id);
  let keys = ["client in", "server in"].map(|label| {
    let secret = expand_label::<32>(&secret, label);
    Hkdf::from_prk(&secret).expect("the secret has the length of a hash")
  });
  let ours = initial_keys(version, id, if side % 2 == 0 { Side::Client } else { Side::Server });
  let [client, server] = if side % 2 == 0 {
    [ours.local, ours.remote]
  } else {
    [ours.remote, ours.local]
  };
  for (ours, secret) in [client, server].iter().zip(&keys) {
    packet.assert_keys(ours, secret, prefix);
  }
}

/// HKDF-Expand-Label with an empty context (RFC 9846, section 7.1).
fn expand_label<const N: usize>(secret: &Hkdf<Sha256>, label: &str) -> [u8; N] {
  let label = ["tls13 ", label].concat();
  let [len, label_len] = [N, label.len()].map(|len| u8::try_from(len).expect("each part is short"));
  let mut out = [0; N];
  let info = [&[0, len, label_len], label.as_bytes(), &[0]].concat();
  secret.expand(&info, &mut out).expect("the output is short");
  out
}

fn aes_mask(cipher: impl BlockCipherEncrypt<BlockSize = U16>) -> impl Fn([u8; 16]) -> [u8; 5] {
  move |sample| {
    let mut block = Array::from(sample);
    cipher.encrypt_block(&mut block);
    *block.first_chunk().expect("a block has 16 bytes")
  }
}

fn chacha20_mask(key: &[u8; 32], sample: [u8; 16]) -> [u8; 5] {
  let (counter, nonce) = sample.split_first_chunk().expect("a sample has 16 bytes");
  let nonce = nonce.try_into().expect("the nonce has 12 bytes");
  let mut core = chacha20::ChaChaCore::<chacha20::R20, chacha20::variants::Ietf>::new(key.into(), nonce);
  core.set_block_pos(u32::from_le_bytes(*counter));
  let mut block = Array::default();
  core.write_keystream_block(&mut block);
  *block.first_chunk().expect("a block has 64 bytes")
}

struct Packet<'a> {
  first: u8,
  number: [u8; 8],
  number_len: usize,
  sample: &'a [u8],
}

impl Packet<'_> {
  /// The packet key and the header key of one endpoint.
  fn assert_keys(&self, ours: &DirectionalKeys, secret: &Hkdf<Sha256>, prefix: &str) {
    let label = |end: &str| [prefix, end].concat();
    let key: [u8; 16] = expand_label(secret, &label(" key"));
    let iv: [u8; 12] = expand_label(secret, &label(" iv"));
    let empty = Payload {
      msg: &[],
      aad: self.sample,
    };
    let expected = Aes128Gcm::new(&key.into())
      .encrypt(&iv.into(), empty)
      .expect("the packet is short");
    let tag = ours
      .packet
      .encrypt_in_place(0, self.sample, &mut [], None)
      .expect("the packet is short");
    assert_eq!(tag.as_ref(), expected);
    let key: [u8; 16] = expand_label(secret, &label(" hp"));
    self.assert_header(&*ours.header, aes_mask(Aes128::new(&key.into())));
  }

  /// The mask covers the low bits of the first byte, and the packet number, whose length is in the last two bits.
  fn assert_header(&self, ours: &dyn HeaderProtectionKey, mask: impl Fn([u8; 16]) -> [u8; 5]) {
    assert_eq!(ours.sample_len(), 16);
    let mask = self.sample.try_into().ok().map(mask);
    let masked = |is_protected: bool| {
      let [first_mask, mask @ ..] = mask?;
      let first = self.first ^ first_mask & if self.first < 0x80 { 0x1f } else { 0x0f };
      let plain = if is_protected { first } else { self.first };
      let mut number = self.number;
      let covered = number[..self.number_len].get_mut(..=usize::from(plain % 4))?;
      covered.iter_mut().zip(mask).for_each(|(byte, mask)| *byte ^= mask);
      (self.number_len <= 4).then_some((first, number))
    };
    for is_protected in [false, true] {
      let (mut first, mut number) = (self.first, self.number);
      let field = &mut number[..self.number_len];
      let result = if is_protected {
        ours.decrypt_in_place(self.sample, &mut first, field)
      } else {
        ours.encrypt_in_place(self.sample, &mut first, field)
      };
      let expected = masked(is_protected);
      assert_eq!(result.is_ok(), expected.is_some());
      assert!(matches!(result, Ok(()) | Err(Error::General(_))));
      assert_eq!((first, number), expected.unwrap_or((self.first, self.number)));
    }
  }
}
