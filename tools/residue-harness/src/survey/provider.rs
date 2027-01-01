//! The rows of `rscrypto-rustls`. A call also covers the work of rustls in it.

use alloc::sync::Arc;
use core::{cell::RefCell, time::Duration};

use rscrypto_rustls::{
  aead, cipher_suite, hash, hpke, kx_group, quic, replay, sign,
  ticket::{ticketer_with, ticketer_with_rng},
  verify,
};
use rustls::{
  crypto::{
    GetRandomFailed, KeyProvider as _, SecureRandom, SignatureScheme,
    cipher::{AeadKey, EncodableVersion, InboundOpaque, Iv, Record},
    hpke::Hpke as _,
    kx::{StartedKeyExchange, SupportedKxGroup},
    tls13::OkmBlock,
  },
  enums::{ContentType, ProtocolVersion},
  pki_types::{PrivateKeyDer, UnixTime},
  time_provider::TimeProvider,
};

use super::*;

/// The longest draw, for the blinding of RSA-2048.
const LONGEST: usize = 256;

thread_local! {
  /// The bytes that start each draw of [`Source`], and the longest draw that does not fail.
  static DRAW: RefCell<([u8; LONGEST], usize)> = const { RefCell::new(([0; LONGEST], LONGEST)) };
}

/// The entropy of the calls. A failed draw also writes the bytes that it has.
#[derive(Debug)]
struct Source;

impl SecureRandom for Source {
  fn fill(&self, out: &mut [u8]) -> Result<(), GetRandomFailed> {
    DRAW.with_borrow(|(bytes, limit)| {
      let count = out.len().min(*limit);
      out[..count].copy_from_slice(&bytes[..count]);
      if count == out.len() {
        Ok(())
      } else {
        Err(GetRandomFailed)
      }
    })
  }
}

pub(super) fn rows(survey: &mut Survey) {
  tickets(survey);
  records(survey);
  quic_keys(survey);
  key_schedule(survey);
  key_exchange(survey);
  encrypted_client_hello(survey);
  signing(survey);
  replay(survey);
}

fn tickets(survey: &mut Survey) {
  #[derive(Debug)]
  struct Clock(AtomicUsize);

  impl TimeProvider for Clock {
    fn current_time(&self) -> Option<UnixTime> {
      Some(UnixTime::since_unix_epoch(Duration::from_secs(
        self.0.load(Ordering::Relaxed) as u64,
      )))
    }
  }

  survey.row("rustls tickets", |run| {
    let clock = Arc::new(Clock(AtomicUsize::new(0)));
    let mut owner = None;
    DRAW.set((run.array(0), 17));
    run.call("partial first draw", || {
      assert!(matches!(
        ticketer_with(&Source, clock.clone()),
        Err(rustls::Error::FailedToGetRandomBytes)
      ));
    });
    DRAW.with_borrow_mut(|draw| draw.1 = LONGEST);
    run.call("create", || {
      owner = Some(ticketer_with(&Source, clock.clone()).expect("complete key draw"))
    });
    let keys = owner.as_ref().expect("created ticketer");
    let plain = run.bytes(1, 73);
    let mut ticket = Vec::new();
    run.call("seal", || ticket = keys.encrypt(&plain).expect("fresh key"));
    run.publish(&ticket);
    let mut opened = None;
    run.call("open", || opened = keys.decrypt(&ticket));
    assert_eq!(opened.as_ref(), Some(&plain));
    ticket[12] ^= 1;
    run.call("reject", || assert!(keys.decrypt(&ticket).is_none()));
    ticket[12] ^= 1;
    clock.0.store(6 * 3600, Ordering::Relaxed);
    DRAW.set((run.array(2), 17));
    run.call("partial rotation draw", || assert!(keys.encrypt(&plain).is_none()));
    DRAW.with_borrow_mut(|draw| draw.1 = LONGEST);
    let mut opened = None;
    run.call("retry and open previous", || opened = keys.decrypt(&ticket));
    assert_eq!(opened.as_ref(), Some(&plain));
    clock.0.store(12 * 3600, Ordering::Relaxed);
    DRAW.set((run.array(3), LONGEST));
    run.call("rotate and expire", || assert!(keys.decrypt(&ticket).is_none()));
    run.call("drop", || drop(owner.take()));
    // Transfer a generator that still holds unread output.
    let mut generator = ManuallyDrop::new(ChaCha20Rng::from_seed(run.array(4)));
    generator.fill_bytes(&mut [0; 1]);
    run.call("create with generator", || {
      owner = Some(ticketer_with_rng(consume(&generator), clock.clone()).expect("generator draw"));
    });
    let keys = owner.as_ref().expect("generator ticketer");
    let ticket = keys.encrypt(&plain).expect("first generator key");
    run.publish(&ticket);
    clock.0.store(18 * 3600, Ordering::Relaxed);
    let mut opened = None;
    run.call("rotate with generator", || opened = keys.decrypt(&ticket));
    assert_eq!(opened.as_ref(), Some(&plain));
    run.call("drop with generator", || drop(owner.take()));
  });
}

/// A record of application data.
fn record<P>(payload: P) -> Record<P> {
  let version = EncodableVersion::Legacy(ProtocolVersion::TLSv1_2);
  Record::new(ContentType::ApplicationData, version, payload)
}

fn records(survey: &mut Survey) {
  for (name, tls13, tls12, packets) in [
    (
      "aes-128-gcm",
      aead::AES_128_GCM,
      aead::TLS12_AES_128_GCM,
      quic::AES_128_GCM,
    ),
    (
      "aes-256-gcm",
      aead::AES_256_GCM,
      aead::TLS12_AES_256_GCM,
      quic::AES_256_GCM,
    ),
    (
      "chacha20-poly1305",
      aead::CHACHA20_POLY1305,
      aead::TLS12_CHACHA20_POLY1305,
      quic::CHACHA20_POLY1305,
    ),
  ] {
    survey.row(&format!("rustls {name}"), |run| {
      let own = [0; 12].map(|tag: u64| {
        ManuallyDrop::new(if tls13.key_len() == 16 {
          AeadKey::from(run.array::<16>(tag))
        } else {
          AeadKey::from(run.array::<32>(tag))
        })
      });
      let (iv, shape) = (public(1, 12), tls12.key_block_shape());
      let (fixed, explicit) = (&iv[..shape.fixed_iv_len], &iv[..shape.explicit_nonce_len]);
      let nonce = || Iv::new(&iv).expect("a nonce");
      let plain = run.bytes(2, 1350);

      run.call("TLS 1.3 encrypter", || {
        black_box(&tls13.encrypter(consume(&own[0]), nonce()));
      });
      run.call("TLS 1.3 decrypter", || {
        black_box(&tls13.decrypter(consume(&own[1]), nonce()));
      });
      let mut encrypter = tls13.encrypter(consume(&own[2]), nonce());
      let mut decrypter = tls13.decrypter(consume(&own[3]), nonce());
      let mut sealed = Vec::new();
      run.call("TLS 1.3 encrypt", || {
        let message = record(plain.as_slice().into());
        encrypter.encrypt(message, 1, &mut sealed).expect("a record");
      });
      run.publish(&sealed);
      run.call("TLS 1.3 decrypt", || {
        let sealed = record(InboundOpaque(&mut sealed[5..]));
        decrypter.decrypt(sealed, 1).expect("a valid record");
      });

      run.call("TLS 1.2 encrypter", || {
        black_box(&tls12.encrypter(consume(&own[4]), fixed, explicit));
      });
      run.call("TLS 1.2 decrypter", || {
        black_box(&tls12.decrypter(consume(&own[5]), fixed));
      });
      let mut encrypter = tls12.encrypter(consume(&own[6]), fixed, explicit);
      let mut decrypter = tls12.decrypter(consume(&own[7]), fixed);
      let mut sealed = Vec::new();
      run.call("TLS 1.2 encrypt", || {
        let message = record(plain.as_slice().into());
        encrypter.encrypt(message, 1, &mut sealed).expect("a record");
      });
      run.publish(&sealed);
      run.call("TLS 1.2 decrypt", || {
        let sealed = record(InboundOpaque(&mut sealed[5..]));
        decrypter.decrypt(sealed, 1).expect("a valid record");
      });

      run.call("packet key", || {
        black_box(&packets.packet_key(consume(&own[8]), nonce()));
      });
      run.call("header key", || {
        black_box(&packets.header_protection_key(consume(&own[9])));
      });
      let packet = packets.packet_key(consume(&own[10]), nonce());
      let header = packets.header_protection_key(consume(&own[11]));
      let (mut body, mut tag) = (plain.clone(), None);
      run.call("packet encrypt", || {
        tag = packet.encrypt_in_place(3, b"header", &mut body, None).ok()
      });
      body.extend_from_slice(tag.expect("a packet").as_ref());
      run.publish(&body);
      let (mut first, mut number) = (0x41, [1, 2]);
      run.call("header encrypt", || {
        header
          .encrypt_in_place(&body[..16], &mut first, &mut number)
          .expect("a header")
      });
      run.publish([first, number[0], number[1]]);
      let sample = body[..16].to_vec();
      run.call("packet decrypt", || {
        black_box(packet.decrypt_in_place(3, b"header", &mut body, None)).expect("a valid packet");
      });
      run.call("header decrypt", || {
        header
          .decrypt_in_place(&sample, &mut first, &mut number)
          .expect("a header")
      });
    });
  }
}

fn quic_keys(survey: &mut Survey) {
  survey.row("rustls quic tokens", |run| {
    DRAW.set((run.array(0), LONGEST));
    run.call("address generate", || {
      black_box(&quic::AddressTokenKey::generate(&Source));
    });
    run.call("reset generate", || {
      black_box(&quic::StatelessResetKey::generate(&Source));
    });
    let address = quic::AddressTokenKey::generate(&Source).expect("a key");
    let reset = quic::StatelessResetKey::generate(&Source).expect("a key");
    DRAW.set((run.array(1), LONGEST));
    let mut token = run.bytes(2, 40 + quic::AddressTokenKey::OVERHEAD);
    run.call("address seal", || {
      address.seal(&Source, &mut token, b"aad").expect("a token")
    });
    run.publish(&token);
    let (mut opened, mut rejected) = (token.clone(), token.clone());
    run.call("address open", || {
      black_box(address.open(&mut opened, b"aad")).expect("a valid token");
    });
    run.call("address reject", || {
      address.open(&mut rejected, b"add").expect_err("wrong associated data");
    });
    let mut output = [0; 16];
    run.call("reset token", || output = reset.token(b"12345678"));
    run.publish(output);
  });
  for (server_length, nonce_length) in [(9, 6), (10, 6)] {
    survey.row(
      &format!("rustls quic-lb, server ID {server_length}, nonce {nonce_length}"),
      |run| {
        DRAW.set((run.array(0), LONGEST));
        run.call("generate", || {
          black_box(&quic::LoadBalancerKey::generate(&Source));
        });
        let own = [0, 1].map(|tag| ManuallyDrop::new(quic::LoadBalancerKey::from_bytes(run.array(tag))));
        let config = |key: &ManuallyDrop<quic::LoadBalancerKey>| {
          let rotation = quic::RotationId::new(0).expect("a rotation");
          quic::LoadBalancerConfig::new(
            rotation,
            server_length,
            nonce_length,
            quic::FirstOctet::Length,
            consume(key),
          )
        };
        run.call("new", || {
          black_box(&config(&own[0]));
        });
        let config = config(&own[1]).expect("valid lengths");
        let (server, nonce) = (run.bytes(2, server_length), run.bytes(3, nonce_length));
        let mut id = None;
        run.call("encode", || id = config.encode(&server, &nonce, &Source).ok());
        let id = id.expect("an ID");
        run.publish(id.as_slice());
        // The server ID and the nonce are no key material. `decode` returns the server ID as a plain value.
        run.publish(&server);
        run.publish(&nonce);
        let mut route = None;
        run.call("decode", || route = config.decode(id.as_slice()));
        assert_eq!(route.expect("a server").as_slice(), server);
      },
    );
  }
}

fn key_schedule(survey: &mut Survey) {
  for (name, size, hkdf, hmac, suite) in [
    (
      "sha-256",
      32,
      hash::HKDF_SHA256,
      hash::HMAC_SHA256,
      cipher_suite::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256,
    ),
    (
      "sha-384",
      48,
      hash::HKDF_SHA384,
      hash::HMAC_SHA384,
      cipher_suite::TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
    ),
  ] {
    survey.row(&format!("rustls key schedule, {name}"), |run| {
      let (salt, secret) = (run.bytes(0, size), run.bytes(1, 64));
      run.call("extract_from_secret", || {
        black_box(&hkdf.extract_from_secret(Some(&salt), &secret));
      });
      run.call("extract_from_zero_ikm", || {
        black_box(&hkdf.extract_from_zero_ikm(Some(&salt)));
      });
      let block = OkmBlock::new(&run.bytes(2, size));
      run.call("expander_for_okm", || {
        black_box(&hkdf.expander_for_okm(&block));
      });
      let expander = hkdf.expander_for_okm(&block);
      run.call("expand_block", || {
        black_box(&expander.expand_block(&[b"a label", b"a context"]));
      });
      let mut output = [0; 44];
      run.call("expand_slice", || {
        expander
          .expand_slice(&[b"a label", b"a context"], &mut output)
          .expect("a short output");
      });
      run.call("hmac_sign", || {
        black_box(&hkdf.hmac_sign(&block, b"a transcript hash"));
      });
      run.call("with_key", || {
        black_box(&hmac.with_key(&secret));
      });
      let key = hmac.with_key(&secret);
      run.call("sign", || {
        black_box(&key.sign(&[b"one", b"two"]));
      });
      let prf = suite.prf_provider;
      let mut main: [u8; 48] = run.array(3);
      run.call("new_secret", || {
        black_box(&prf.new_secret(&main));
      });
      let secret = prf.new_secret(&main);
      let mut output = [0; 104];
      run.call("prf", || secret.prf(&mut output, b"key expansion", b"two randoms"));
      DRAW.set((run.array(4), LONGEST));
      let exchange = kx_group::X25519Group::new(&Source).start().expect("a key share");
      run.publish(exchange.pub_key());
      let mut exchange = Some(exchange.into_single());
      let peer = X25519SecretKey::from_bytes([9; 32]).public_key();
      run.call("for_key_exchange", || {
        let exchange = exchange.take().expect("one exchange");
        prf
          .for_key_exchange(
            &mut main,
            exchange,
            peer.as_bytes(),
            b"extended master secret",
            b"a session hash",
          )
          .expect("a valid share");
      });
    });
  }
}

/// Publishes what an ML-KEM public key and a key of the same public key without secrets leave.
macro_rules! publish_kem {
  ($run:ident, $share:expr, $ciphertext:expr, $kem:ident, $secret:ident, $public:ident, $prepared:ident, $encrypted:ident) => {
    let public = $public::try_from_slice($share).expect("a public key");
    $run.publish_object(&public.prepare());
    $run.publish_residue(|| {
      black_box(&black_box(&public).prepare());
    });
    $run.publish_residue(|| {
      black_box(&$prepared::try_from_slice(black_box(public.as_bytes())));
    });
    let vector = vec![0; $secret::LENGTH.strict_sub($public::LENGTH).strict_sub(64)];
    let hash = Sha3_256::digest(public.as_bytes());
    let blank = [&vector, &public.as_bytes()[..], &hash, &[0; 32]].concat();
    let blank = $secret::try_from_slice(&blank).expect("a valid key");
    let ciphertext = $encrypted::try_from_slice($ciphertext).expect("a ciphertext");
    $run.publish_residue(|| {
      black_box(&$kem::decapsulate(black_box(&blank), black_box(&ciphertext)));
    });
  };
}

/// Declares a share, and the curve point of its classical part, which a public key also holds.
fn publish_share(run: &mut Run, share: &[u8]) {
  run.publish(share);
  if let Ok(point) = P256PublicKey::from_sec1_bytes(&share[..share.len().min(P256PublicKey::SEC1_LENGTH)]) {
    run.publish_object(&point);
  }
  if let Ok(point) = P384PublicKey::from_sec1_bytes(&share[..share.len().min(P384PublicKey::SEC1_LENGTH)]) {
    run.publish_object(&point);
  }
}

fn key_exchange(survey: &mut Survey) {
  // The place of the classical share and of the ML-KEM share in the shares of both sides.
  let groups: [(&str, &dyn SupportedKxGroup, [usize; 2]); 8] = [
    ("x25519", &kx_group::X25519Group::new(&Source), [0, 0]),
    ("p-256", &kx_group::P256Group::new(&Source), [0, 0]),
    ("p-384", &kx_group::P384Group::new(&Source), [0, 0]),
    (
      "x25519 and ml-kem-768",
      &kx_group::X25519MlKem768Group::new(&Source),
      [32, 0],
    ),
    (
      "p-256 and ml-kem-768",
      &kx_group::P256MlKem768Group::new(&Source),
      [0, 65],
    ),
    (
      "p-384 and ml-kem-1024",
      &kx_group::P384MlKem1024Group::new(&Source),
      [0, 97],
    ),
    ("ml-kem-768", &kx_group::MlKem768Group::new(&Source), [0, 0]),
    ("ml-kem-1024", &kx_group::MlKem1024Group::new(&Source), [0, 0]),
  ];
  for (name, group, [classical, start]) in groups {
    survey.row(&format!("rustls key exchange, {name}"), |run| {
      // The server reads the share of its client, so both input sets have the same client.
      DRAW.set((Run::new(9).array(0), LONGEST));
      let client = group.start().expect("a key share").pub_key().to_vec();
      DRAW.set((run.array(0), LONGEST));
      let (mut started, mut other) = (None, group.start().ok());
      run.call("start", || started = group.start().ok());
      let share = started.as_ref().expect("a key share").pub_key().to_vec();
      publish_share(run, &share);
      DRAW.set((Run::new(9).array(1), LONGEST));
      let server = group.start_and_complete(&share).expect("a valid share").pub_key;
      run.publish(&server);
      let part = |share: &[u8]| share[start..share.len().strict_sub(classical)].to_vec();
      if name.contains("ml-kem-768") {
        publish_kem!(
          run,
          &part(&share),
          &part(&server),
          MlKem768,
          MlKem768DecapsulationKey,
          MlKem768EncapsulationKey,
          MlKem768PreparedEncapsulationKey,
          MlKem768Ciphertext
        );
      }
      if name.contains("ml-kem-1024") {
        publish_kem!(
          run,
          &part(&share),
          &part(&server),
          MlKem1024,
          MlKem1024DecapsulationKey,
          MlKem1024EncapsulationKey,
          MlKem1024PreparedEncapsulationKey,
          MlKem1024Ciphertext
        );
      }
      run.call("complete", || {
        let exchange = started.take().expect("one exchange").into_single();
        black_box(&exchange.complete(&server)).as_ref().expect("a valid share");
      });
      if let Some(StartedKeyExchange::Hybrid(exchange)) = other.take() {
        let peer = if start == 0 {
          &server[server.len().strict_sub(classical)..]
        } else {
          &server[..start]
        };
        let mut exchange = Some(exchange);
        run.call("complete_component", || {
          let exchange = exchange.take().expect("one exchange");
          black_box(&exchange.complete_component(peer))
            .as_ref()
            .expect("a valid share");
        });
      }
      DRAW.set((run.array(1), LONGEST));
      let mut completed = None;
      run.call("start_and_complete", || {
        completed = group.start_and_complete(&client).ok()
      });
      publish_share(run, &completed.expect("a valid share").pub_key);
    });
  }
}

fn encrypted_client_hello(survey: &mut Survey) {
  survey.row("rustls encrypted client hello", |run| {
    let suite = hpke::X25519HkdfSha256Aes128Gcm::new(&Source);
    DRAW.set((run.array(0), LONGEST));
    run.call("generate_key_pair", || {
      black_box(&suite.generate_key_pair());
    });
    let (public, private) = suite.generate_key_pair().expect("a key pair");
    run.publish(&public.0);
    DRAW.set((run.array(1), LONGEST));
    let info = super::public(2, 30);
    run.call("setup_sealer", || {
      black_box(&suite.setup_sealer(&info, &public));
    });
    let (enc, mut sealer) = suite.setup_sealer(&info, &public).expect("a public key");
    run.publish(&enc.0);
    let own = X25519SecretKey::from_bytes(run.array(0));
    let peer = X25519PublicKey::from_bytes(enc.0.as_slice().try_into().expect("32 bytes"));
    run.publish(first_nonce::<HpkeX25519HkdfSha256Aes128Gcm>(
      &x25519_shared_secret(&own, &peer),
      &info,
    ));
    run.call("setup_opener", || {
      black_box(&suite.setup_opener(&enc, &info, &private));
    });
    let mut opener = suite.setup_opener(&enc, &info, &private).expect("a public key");
    let message = run.bytes(3, 300);
    let mut sealed = [const { Vec::new() }; 2];
    run.call("sealer", || {
      sealed[0] = sealer.seal(b"aad", &message).expect("a message");
    });
    run.call("seal", || {
      sealed[1] = suite.seal(&info, b"aad", &message, &public).expect("a message").1;
    });
    let mut opened = [const { Vec::new() }; 2];
    run.call("opener", || {
      opened[0] = opener.open(b"aad", &sealed[0]).expect("a valid message");
    });
    run.call("open", || {
      opened[1] = suite
        .open(&enc, &info, b"aad", &sealed[1], &private)
        .expect("a valid message");
    });
    assert_eq!(opened, [message.clone(), message.clone()]);
    run.call("rejected open", || {
      suite
        .open(&enc, &info, b"add", &sealed[1], &private)
        .expect_err("wrong associated data");
    });
    for sealed in &sealed {
      run.publish(sealed);
    }
  });
}

/// The PKCS #8 form of a key, and the code that publishes what a signature of `b"message"` shows.
type Key = (Vec<u8>, Box<dyn Fn(&mut Run, &[u8])>);
/// A name, the scheme of the signatures, and the code that makes the key.
type KeyRow = (&'static str, SignatureScheme, fn(&mut Run) -> Key);

fn signing(survey: &mut Survey) {
  macro_rules! ecdsa {
    ($secret:ident, $signature:ident) => {
      |run| {
        let key = $secret::try_generate_with(run.random::<()>(0)).expect("a secret key");
        let public = key.public_key();
        run.publish(public.to_sec1_bytes());
        run.publish_object(&public);
        let mut der = vec![0; $secret::PKCS8_DER_LENGTH];
        key.to_pkcs8_der_into(der.as_mut_array().expect("an exact length"));
        let publish = |run: &mut Run, signature: &[u8]| {
          run.publish($signature::from_der(signature).expect("a signature").to_bytes());
          let mut der = [0; $signature::DER_MAX_LENGTH];
          der[..signature.len()].copy_from_slice(signature);
          run.publish(der);
        };
        (der, Box::new(publish))
      }
    };
  }
  macro_rules! ml_dsa {
    ($seed:ident, $secret:ident, $signature:ident, $storage:ident) => {
      |run| {
        let seed = $seed::from_bytes(run.array(0));
        let (public, key) = seed.keypair_in(Global).expect("a key pair");
        run.publish(public.as_bytes());
        // The hash of the public key.
        run.publish(&key.expose_secret().as_bytes()[64..128]);
        publish_matrix!(run, public, $secret, $storage);
        let mut der = vec![0; $seed::PKCS8_DER_LENGTH];
        seed.to_pkcs8_der_into(der.as_mut_array().expect("an exact length"));
        let publish = move |run: &mut Run, signature: &[u8]| {
          run.publish(signature);
          let signature = $signature::try_from_slice(signature).expect("a signature");
          run.publish_residue(|| {
            public
              .verify(black_box(b"message"), black_box(&signature))
              .expect("a valid signature");
          });
        };
        (der, Box::new(publish))
      }
    };
  }
  macro_rules! composite {
    ($profile:ident, $secret:ident, $signature:ident) => {
      |run| {
        let (public, key) = $profile::generate_keypair_in(run.random(0), Global).expect("a key pair");
        let bytes = public.to_bytes();
        run.publish(&bytes);
        let (ml_dsa, traditional) = bytes.split_at(MlDsa65PublicKey::LENGTH);
        // The public key of P-256 also holds its curve point.
        if let Ok(point) = EcdsaP256PublicKey::from_sec1_bytes(traditional) {
          run.publish_object(&point);
        }
        let ml_dsa = MlDsa65PublicKey::try_from_slice(ml_dsa).expect("a public key");
        publish_matrix!(run, ml_dsa, MlDsa65SecretKey, MlDsa65PreparedSecretKeyStorage);
        let mut der = vec![0; $secret::PKCS8_DER_LENGTH];
        key.to_pkcs8_der_into(der.as_mut_array().expect("an exact length"));
        let publish = move |run: &mut Run, signature: &[u8]| {
          // The DER form of the traditional part has no fixed length.
          let mut bytes = vec![0; MlDsa65Signature::LENGTH.strict_add(EcdsaP256Signature::DER_MAX_LENGTH)];
          bytes[..signature.len()].copy_from_slice(signature);
          run.publish(bytes);
          let signature = $signature::try_from_slice(signature).expect("a signature");
          run.publish_residue(|| {
            public
              .verify(black_box(b"message"), black_box(&signature))
              .expect("a valid signature");
          });
        };
        (der, Box::new(publish))
      }
    };
  }
  let keys: [KeyRow; 9] = [
    (
      "ecdsa p-256",
      SignatureScheme::ECDSA_NISTP256_SHA256,
      ecdsa!(EcdsaP256SecretKey, EcdsaP256Signature),
    ),
    (
      "ecdsa p-384",
      SignatureScheme::ECDSA_NISTP384_SHA384,
      ecdsa!(EcdsaP384SecretKey, EcdsaP384Signature),
    ),
    ("ed25519", SignatureScheme::ED25519, |run| {
      let key = Ed25519SecretKey::from_bytes(run.array(0));
      let public = key.public_key();
      run.publish(public.as_bytes());
      run.publish_object(&public);
      let mut der = vec![0; Ed25519SecretKey::PKCS8_DER_LENGTH];
      key.to_pkcs8_der_into(der.as_mut_array().expect("an exact length"));
      (der, Box::new(|run, signature| run.publish(signature)))
    }),
    ("rsa-2048", SignatureScheme::RSA_PSS_SHA256, |run| {
      let der = RSA_KEYS[usize::from(run.seed == 2)].clone();
      let policy = RsaPublicKeyPolicy::modulus_2048_to_8192();
      let key = RsaPrivateKey::from_pkcs8_der_with_policy(&der, &policy).expect("an RSA key");
      publish_rsa_key(run, key.public_key());
      // The salt is public, and a blinding factor is below each modulus. So both input sets have the same bytes.
      let mut draw = Run::new(9).array(1);
      draw[0] = 0;
      DRAW.set((draw, LONGEST));
      (der, Box::new(|run, signature| run.publish(signature)))
    }),
    (
      "ml-dsa-44",
      SignatureScheme::ML_DSA_44,
      ml_dsa!(
        MlDsa44Seed,
        MlDsa44SecretKey,
        MlDsa44Signature,
        MlDsa44PreparedSecretKeyStorage
      ),
    ),
    (
      "ml-dsa-65",
      SignatureScheme::ML_DSA_65,
      ml_dsa!(
        MlDsa65Seed,
        MlDsa65SecretKey,
        MlDsa65Signature,
        MlDsa65PreparedSecretKeyStorage
      ),
    ),
    (
      "ml-dsa-87",
      SignatureScheme::ML_DSA_87,
      ml_dsa!(
        MlDsa87Seed,
        MlDsa87SecretKey,
        MlDsa87Signature,
        MlDsa87PreparedSecretKeyStorage
      ),
    ),
    (
      "ml-dsa-65 with ed25519",
      verify::MLDSA65_ED25519_SHA512,
      composite!(MlDsa65Ed25519, MlDsa65Ed25519SecretKey, MlDsa65Ed25519Signature),
    ),
    (
      "ml-dsa-65 with ecdsa p-256",
      verify::MLDSA65_ECDSA_SECP256R1_SHA512,
      composite!(MlDsa65EcdsaP256, MlDsa65EcdsaP256SecretKey, MlDsa65EcdsaP256Signature),
    ),
  ];
  // The keys outlive the heap of one run.
  LazyLock::force(&RSA_KEYS);
  for (name, scheme, key) in keys {
    survey.row(&format!("rustls signing, {name}"), |run| {
      DRAW.set((run.array(1), LONGEST));
      let (der, publish) = key(run);
      let stream = replay::Stream::new(ChaCha20Rng::from_seed(run.array(2)));
      for (form, provider) in [
        (", prepared", sign::Provider::new(&Source)),
        (", compact", sign::Provider::new(&Source).compact()),
        (", scoped", sign::Provider::scoped()),
      ] {
        let mut input = Some(PrivateKeyDer::Pkcs8(der.clone().into()));
        let mut loaded = None;
        run.call_for("load", form, || {
          let input = input.take().expect("one key");
          loaded = replay::scope(&stream, || provider.load_private_key(input)).ok();
        });
        let loaded = loaded.expect("a valid key");
        for call in ["the first signature", "the next signature"] {
          let mut signer = loaded.choose_scheme(&[scheme]);
          let mut signature = Vec::new();
          run.call_for(call, form, || {
            let signer = signer.take().expect("a signer");
            signature = replay::scope(&stream, || signer.sign(b"message")).expect("a signature");
          });
          publish(run, &signature);
        }
        let mut loaded = Some(loaded);
        run.call_for("drop", form, || drop(loaded.take()));
      }
    });
  }
}

fn replay(survey: &mut Survey) {
  survey.row("rustls replay", |run| {
    let mut own = [0, 1].map(|tag| ManuallyDrop::new(ChaCha20Rng::from_seed(run.array(tag))));
    for generator in &mut own {
      // The generator still holds unread output.
      generator.fill_bytes(&mut [0; 1]);
    }
    run.call("stream", || {
      black_box(&replay::Stream::new(consume(&own[0])));
    });
    let stream = replay::Stream::new(consume(&own[1]));
    let mut output = [0; 100];
    run.call("draw", || {
      replay::scope(&stream, || replay::ScopedRandom.fill(&mut output)).expect("a draw");
    });
  });
}
