use aes_gcm::{
  KeyInit,
  aead::{Aead, Payload},
};
use rscrypto_fuzz::{BitMutation, Cuts, FuzzInput, some_or_return, split_at_ratio};
use rscrypto_rustls::{aead, quic};
use rustls::{
  Error,
  crypto::cipher::{
    AeadKey, EncodableVersion, InboundOpaque, Iv, OutboundPlain, Record, RecordDecrypter, RecordEncrypter,
    Tls12AeadAlgorithm, Tls13AeadAlgorithm,
  },
  enums::{ContentType, ProtocolVersion},
  quic::Algorithm,
};

/// The oracle seals each TLS record and each QUIC packet, and judges it after one change.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  match some_or_return!(input.byte()) % 3 {
    0 => assert_suite::<aes_gcm::Aes128Gcm>(input, aead::AES_128_GCM, aead::TLS12_AES_128_GCM, 8, quic::AES_128_GCM),
    1 => assert_suite::<aes_gcm::Aes256Gcm>(input, aead::AES_256_GCM, aead::TLS12_AES_256_GCM, 8, quic::AES_256_GCM),
    _ => assert_suite::<chacha20poly1305::ChaCha20Poly1305>(
      input,
      aead::CHACHA20_POLY1305,
      aead::TLS12_CHACHA20_POLY1305,
      0,
      quic::CHACHA20_POLY1305,
    ),
  }
}

/// `explicit_len` is the length of the nonce part that a TLS 1.2 record carries.
fn assert_suite<O: Aead + KeyInit>(
  mut input: FuzzInput<'_>,
  tls13: &dyn Tls13AeadAlgorithm,
  tls12: &dyn Tls12AeadAlgorithm,
  explicit_len: usize,
  quic: &dyn Algorithm,
) {
  let [protocol, typ, inner_typ, kind, is_replay] = some_or_return!(input.bytes());
  let zeros = u16::from_le_bytes(some_or_return!(input.bytes()));
  let zeros = &[0; ZERO_LENGTHS][..usize::from(zeros) % ZERO_LENGTHS];
  let number = u64::from_le_bytes(some_or_return!(input.bytes()));
  let path = u32::from_le_bytes(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let key: [u8; 32] = some_or_return!(input.bytes());
  let iv = some_or_return!(input.bytes());
  let cuts = some_or_return!(input.cuts());
  let ratio = some_or_return!(input.byte());
  let rest = input.rest();

  // Insertion can put all the noise on the wire. Reserve the tag, zeros and type or explicit nonce before splitting.
  let protocol = protocol % 3;
  let room = usize::from(u16::MAX).strict_sub(TAG_LEN).strict_sub(zeros.len());
  let limit = match protocol {
    0 => room.strict_sub(1),
    1 => room.strict_sub(explicit_len),
    _ => rest.len(),
  };
  let (text, noise) = split_at_ratio(&rest[..rest.len().min(limit)], ratio);

  let case = Case {
    cipher: O::new_from_slice(&key[..O::key_size()]).expect("the length is valid"),
    key,
    iv,
    number,
    received: number ^ u64::from(is_replay % 4 == 3),
    typ,
    zeros,
    cuts,
    text,
    noise,
    kind,
    mutation,
  };
  match protocol {
    0 => case.assert_tls13(tls13, inner_typ),
    1 => case.assert_tls12(tls12, explicit_len),
    _ => case.assert_packet(quic, (path != 0).then_some(path)),
  }
}

struct Case<'a, O> {
  cipher: O,
  key: [u8; 32],
  iv: [u8; 12],
  number: u64,
  /// The number that the receiver uses.
  received: u64,
  typ: u8,
  zeros: &'static [u8],
  cuts: Cuts,
  text: &'a [u8],
  noise: &'a [u8],
  kind: u8,
  mutation: BitMutation,
}

/// The longest text of a record.
const MAX_TEXT: usize = 1 << 14;
const TAG_LEN: usize = 16;
const ZERO_LENGTHS: usize = 17_000;
const TLS12: EncodableVersion = EncodableVersion::Legacy(ProtocolVersion::TLSv1_2);
const TLS13: EncodableVersion = EncodableVersion::Legacy(ProtocolVersion::TLSv1_3);

impl<O: Aead + KeyInit> Case<'_, O> {
  fn assert_tls13(&self, ours: &dyn Tls13AeadAlgorithm, inner_typ: u8) {
    let text = [self.text, self.zeros].concat();
    let inner = [&text[..], &[inner_typ]].concat();
    let header = header(23, inner.len().strict_add(TAG_LEN));
    let sealed = self.seal(self.nonce(0, self.number), &header, &inner);
    let encrypter = ours.encrypter(self.key(), Iv::from(self.iv));
    self.assert_outgoing(encrypter, inner_typ, TLS13, &text, &[&header, &sealed[..]].concat());

    let mut inner = [self.text, &[inner_typ], self.zeros].concat();
    let mut sealed = self.seal(
      self.nonce(0, self.number),
      &self::header(self.typ, inner.len().strict_add(TAG_LEN)),
      &inner,
    );
    self.mutation.change_any(self.kind, self.noise, &mut sealed);
    let opened = self.open(
      self.nonce(0, self.received),
      &self::header(self.typ, sealed.len()),
      &sealed,
    );
    // rustls judges the type, the length, and the padding.
    let expected = opened.ok_or(Error::DecryptError).and_then(|opened| {
      inner = opened;
      Record::new(ContentType(self.typ), TLS12, InboundOpaque(&mut inner)).into_tls13_unpadded_record()
    });
    let decrypter = ours.decrypter(self.key(), Iv::from(self.iv));
    self.assert_incoming(decrypter, &mut sealed, 0, expected);
  }

  /// The IV is the fixed part of each nonce, and the first explicit part of the sender (RFC 5288, section 3).
  fn assert_tls12(&self, ours: &dyn Tls12AeadAlgorithm, explicit_len: usize) {
    let text = [self.text, self.zeros].concat();
    let (fixed, extra) = self.iv.split_at(self.iv.len().strict_sub(explicit_len));
    let shape = ours.key_block_shape();
    assert_eq!(
      (shape.fixed_iv_len, shape.explicit_nonce_len),
      (fixed.len(), extra.len())
    );
    let aad = |number: u64, len| [&number.to_be_bytes()[..], &header(self.typ, len)].concat();
    let nonce = self.nonce(0, self.number);
    let sealed = self.seal(nonce, &aad(self.number, text.len()), &text);
    let mut sealed = [&nonce[fixed.len()..], &sealed].concat();
    let encrypter = ours.encrypter(self.key(), fixed, extra);
    let expected = [&header(self.typ, sealed.len())[..], &sealed].concat();
    self.assert_outgoing(encrypter, self.typ, TLS12, &text, &expected);

    self.mutation.change_any(self.kind, self.noise, &mut sealed);
    let mut opened = Vec::new();
    let expected = match sealed.len().checked_sub(explicit_len.strict_add(TAG_LEN)) {
      None => Err(Error::DecryptError),
      Some(len) if len > MAX_TEXT => Err(Error::PeerSentOversizedRecord),
      Some(len) => {
        let (explicit, body) = sealed.split_at(explicit_len);
        let nonce = match explicit_len {
          0 => self.nonce(0, self.received),
          _ => [fixed, explicit].concat().try_into().expect("the nonce has 12 bytes"),
        };
        let text = self
          .open(nonce, &aad(self.received, len), body)
          .ok_or(Error::DecryptError);
        text.map(|text| {
          opened = text;
          Record::new(ContentType(self.typ), TLS12, &opened[..])
        })
      }
    };
    self.assert_incoming(ours.decrypter(self.key(), fixed), &mut sealed, explicit_len, expected);
  }

  fn assert_packet(&self, ours: &dyn Algorithm, path: Option<u32>) {
    let ours = ours.packet_key(self.key(), Iv::from(self.iv));
    let nonce = |number| self.nonce(path.unwrap_or(0), number);
    let (header, noise) = self.noise.split_at(self.noise.len() / 2);
    // A packet number has 62 bits.
    let [number, received] = [self.number, self.received].map(|number| Some(number).filter(|number| *number < 1 << 62));

    let mut sealed = self.seal(nonce(self.number), header, self.text);
    let mut buffer = self.text.to_vec();
    let tag = ours.encrypt_in_place(self.number, header, &mut buffer, path);
    let tag = tag.map(|tag| buffer.extend(tag.as_ref()));
    assert_eq!(tag, number.map(drop).ok_or(Error::EncryptError));
    assert_eq!(buffer, if number.is_some() { &sealed } else { self.text });

    self.mutation.change_any(self.kind, noise, &mut sealed);
    let expected = received.and_then(|number| self.open(nonce(number), header, &sealed));
    let result = ours
      .decrypt_in_place(self.received, header, &mut sealed, path)
      .map(|text| text.to_vec());
    assert_eq!(result, expected.ok_or(Error::DecryptError));
    assert!(result.is_ok() || received.is_none() || is_cleared(&sealed));
  }

  /// `expected` is the complete record.
  fn assert_outgoing(
    &self,
    mut ours: Box<dyn RecordEncrypter>,
    typ: u8,
    version: EncodableVersion,
    text: &[u8],
    expected: &[u8],
  ) {
    let parts = self.cuts.parts(text);
    let mut out = vec![0xa5];
    let result = ours.encrypt(
      Record::new(ContentType(typ), version, OutboundPlain::new(&parts)),
      self.number,
      &mut out,
    );
    let (expected_result, expected) = if text.len() > MAX_TEXT {
      (Err(Error::EncryptError), &[][..])
    } else {
      (Ok(()), expected)
    };
    assert_eq!(result, expected_result);
    assert_eq!(out, [&[0xa5], expected].concat());
  }

  fn assert_incoming(
    &self,
    mut ours: Box<dyn RecordDecrypter>,
    sealed: &mut [u8],
    explicit_len: usize,
    expected: Result<Record<&[u8]>, Error>,
  ) {
    let fields = |record: Record<&[u8]>| (record.typ, record.version, record.payload.to_vec());
    let record = Record::new(ContentType(self.typ), TLS12, InboundOpaque(sealed));
    let result = ours.decrypt(record, self.received).map(fields);
    assert_eq!(result, expected.map(fields));
    let body = sealed.get(explicit_len..).unwrap_or_default();
    assert!(result != Err(Error::DecryptError) || is_cleared(body));
  }

  fn key(&self) -> AeadKey {
    match self.key.first_chunk::<16>() {
      Some(key) if O::key_size() == 16 => AeadKey::from(*key),
      _ => AeadKey::from(self.key),
    }
  }

  /// The IV XOR the number of a record (RFC 9846, section 5.3), or XOR the path and the number of a packet.
  fn nonce(&self, path: u32, number: u64) -> [u8; 12] {
    let mut nonce = self.iv;
    let number = [&path.to_be_bytes()[..], &number.to_be_bytes()].concat();
    nonce.iter_mut().zip(number).for_each(|(byte, number)| *byte ^= number);
    nonce
  }

  fn seal(&self, nonce: [u8; 12], aad: &[u8], msg: &[u8]) -> Vec<u8> {
    let nonce = (&nonce[..]).try_into().expect("the nonce has 12 bytes");
    self
      .cipher
      .encrypt(nonce, Payload { msg, aad })
      .expect("the text is short")
  }

  fn open(&self, nonce: [u8; 12], aad: &[u8], msg: &[u8]) -> Option<Vec<u8>> {
    let nonce = (&nonce[..]).try_into().expect("the nonce has 12 bytes");
    self.cipher.decrypt(nonce, Payload { msg, aad }).ok()
  }
}

/// The header of a record (RFC 9846, section 5.2).
fn header(typ: u8, len: usize) -> [u8; 5] {
  let [high, low] = u16::try_from(len).expect("the record is short").to_be_bytes();
  [typ, 3, 3, high, low]
}

/// Whether the text before the tag is zero.
fn is_cleared(sealed: &[u8]) -> bool {
  let (text, _) = sealed.split_at(sealed.len().saturating_sub(TAG_LEN));
  text.iter().all(|byte| *byte == 0)
}
