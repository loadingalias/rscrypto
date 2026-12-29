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
  error::PeerMisbehaved,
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
  let [protocol, typ, inner_typ, kind, control] = some_or_return!(input.bytes());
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
    received: number ^ u64::from(control % 4 == 3),
    typ,
    received_typ: typ ^ u8::from(control % 4 == 2),
    zeros,
    cuts,
    text,
    noise,
    kind,
    mutation,
  };
  match protocol {
    0 => case.assert_tls13(tls13, inner_typ, control & 4 != 0),
    1 => case.assert_tls12(tls12, explicit_len),
    _ => case.assert_packet(quic, (path != 0 || control & 4 != 0).then_some(path)),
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
  received_typ: u8,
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

type Plain<'a> = (ContentType, EncodableVersion, &'a [u8]);

// RFC 9846 §§5.2, 5.4. The provider calls rustls to unpad, so judge the authenticated bytes independently.
fn tls13_plain(outer: u8, inner: &[u8]) -> Result<Plain<'_>, Error> {
  if outer != 23 {
    return Err(Error::PeerMisbehaved(PeerMisbehaved::IllegalTls13ContentType));
  }
  if inner.len() > MAX_TEXT.strict_add(1) {
    return Err(Error::PeerSentOversizedRecord);
  }
  let Some(i) = inner.iter().rposition(|&byte| byte != 0) else {
    return Err(Error::PeerMisbehaved(PeerMisbehaved::IllegalTlsInnerPlaintext));
  };
  if inner[i] == 20 {
    return Err(Error::PeerMisbehaved(PeerMisbehaved::IllegalMiddleboxChangeCipherSpec));
  }
  Ok((ContentType(inner[i]), TLS13, &inner[..i]))
}

impl<O: Aead + KeyInit> Case<'_, O> {
  fn assert_tls13(&self, ours: &dyn Tls13AeadAlgorithm, inner_typ: u8, omit_type: bool) {
    let nonce = self.nonce(0, self.number);
    let mut inner = [self.text, self.zeros, &[inner_typ]].concat();
    let aad = header(23, inner.len().strict_add(TAG_LEN));
    let sealed = self.seal(nonce, &aad, &inner);
    inner.pop();
    self.assert_outgoing(
      ours.encrypter(self.key(), Iv::from(self.iv)),
      inner_typ,
      TLS13,
      &inner,
      &sealed,
    );

    // An authenticated empty inner plaintext has a tag but no content type.
    inner.truncate(self.text.len());
    if !omit_type {
      inner.push(inner_typ);
    }
    inner.extend_from_slice(self.zeros);
    let mut sealed = self.seal(nonce, &header(self.typ, inner.len().strict_add(TAG_LEN)), &inner);
    self.mutation.change_any(self.kind, self.noise, &mut sealed);
    let opened = self.open(
      self.nonce(0, self.received),
      &header(self.received_typ, sealed.len()),
      &sealed,
    );
    let expected = opened
      .as_deref()
      .ok_or(Error::DecryptError)
      .and_then(|inner| tls13_plain(self.received_typ, inner));
    self.assert_incoming(
      ours.decrypter(self.key(), Iv::from(self.iv)),
      &mut sealed,
      None,
      expected,
    );
  }

  /// The IV is the fixed part of each nonce, and the first explicit part of the sender (RFC 5288, section 3).
  fn assert_tls12(&self, ours: &dyn Tls12AeadAlgorithm, explicit_len: usize) {
    let text = [self.text, self.zeros].concat();
    let (fixed, extra) = self.iv.split_at(self.iv.len().strict_sub(explicit_len));
    let shape = ours.key_block_shape();
    assert_eq!(
      (shape.enc_key_len, shape.fixed_iv_len, shape.explicit_nonce_len),
      (O::key_size(), fixed.len(), extra.len())
    );
    let aad = |number: u64, typ, len| [&number.to_be_bytes()[..], &header(typ, len)].concat();
    let nonce = self.nonce(0, self.number);
    let sealed = self.seal(nonce, &aad(self.number, self.typ, text.len()), &text);
    let mut sealed = [&nonce[fixed.len()..], &sealed].concat();
    let encrypter = ours.encrypter(self.key(), fixed, extra);
    self.assert_outgoing(encrypter, self.typ, TLS12, &text, &sealed);

    self.mutation.change_any(self.kind, self.noise, &mut sealed);
    let opened;
    let expected = match sealed.len().checked_sub(explicit_len.strict_add(TAG_LEN)) {
      None => Err(Error::DecryptError),
      Some(len) if len > MAX_TEXT => Err(Error::PeerSentOversizedRecord),
      Some(len) => {
        let (explicit, body) = sealed.split_at(explicit_len);
        let mut nonce = self.nonce(0, self.received);
        nonce[fixed.len()..].copy_from_slice(explicit);
        opened = self.open(nonce, &aad(self.received, self.received_typ, len), body);
        opened
          .as_deref()
          .map(|text| (ContentType(self.received_typ), TLS12, text))
          .ok_or(Error::DecryptError)
      }
    };
    self.assert_incoming(
      ours.decrypter(self.key(), fixed),
      &mut sealed,
      Some(explicit_len),
      expected,
    );
  }

  fn assert_packet(&self, ours: &dyn Algorithm, path: Option<u32>) {
    let ours = ours.packet_key(self.key(), Iv::from(self.iv));
    assert_eq!(ours.tag_len(), TAG_LEN);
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
    if expected.is_none() {
      buffer.clone_from(&sealed);
      if received.is_some() {
        clear_body(&mut buffer, 0);
      }
    }
    let result = ours.decrypt_in_place(self.received, header, &mut sealed, path);
    assert_eq!(result, expected.as_deref().ok_or(Error::DecryptError));
    if expected.is_none() {
      assert_eq!(sealed, buffer);
    }
  }

  fn assert_outgoing(
    &self,
    mut ours: Box<dyn RecordEncrypter>,
    typ: u8,
    version: EncodableVersion,
    text: &[u8],
    sealed: &[u8],
  ) {
    let parts = self.cuts.parts(text);
    let mut out = vec![0xa5];
    let result = ours.encrypt(
      Record::new(ContentType(typ), version, OutboundPlain::new(&parts)),
      self.number,
      &mut out,
    );
    if text.len() > MAX_TEXT {
      assert_eq!(result, Err(Error::EncryptError));
      assert_eq!(out, [0xa5]);
    } else {
      assert_eq!(result, Ok(()));
      assert_eq!(ours.encrypted_payload_len(text.len()), sealed.len());
      assert_eq!(out[0], 0xa5);
      assert_eq!(out[1..6], header(if version == TLS13 { 23 } else { typ }, sealed.len()));
      assert_eq!(&out[6..], sealed);
    }
  }

  fn assert_incoming(
    &self,
    mut ours: Box<dyn RecordDecrypter>,
    sealed: &mut [u8],
    tls12_explicit_len: Option<usize>,
    expected: Result<Plain<'_>, Error>,
  ) {
    // TLS 1.2 rejects oversized records before authentication. TLS 1.3 checks the inner size afterward.
    let rejected = match expected {
      Err(Error::PeerSentOversizedRecord) if tls12_explicit_len.is_some() => Some(sealed.to_vec()),
      Err(Error::DecryptError) => {
        let mut before = sealed.to_vec();
        clear_body(&mut before, tls12_explicit_len.unwrap_or(0));
        Some(before)
      }
      _ => None,
    };
    let record = Record::new(ContentType(self.received_typ), TLS12, InboundOpaque(sealed));
    let result = ours
      .decrypt(record, self.received)
      .map(|r| (r.typ, r.version, r.payload));
    assert_eq!(result, expected);
    if let Some(rejected) = rejected {
      assert_eq!(sealed, rejected);
    }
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
    let number = path.to_be_bytes().into_iter().chain(number.to_be_bytes());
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

/// A short record stays intact. Failed authentication clears only the body.
fn clear_body(sealed: &mut [u8], explicit_len: usize) {
  if let Some(end) = sealed.len().checked_sub(TAG_LEN)
    && let Some(body) = sealed.get_mut(explicit_len..end)
  {
    body.fill(0);
  }
}
