//! Direct AEAD operations on disjoint records and caller-owned spare capacity.

#![cfg(any(feature = "aegis256", feature = "xchacha20poly1305"))]

use core::mem::MaybeUninit;

use rscrypto::{
  AeadDirect,
  aead::{OpenError, SealError, expert::AeadWithNonce},
};

const AAD: &[u8] = b"storage record v1";

fn with_spare(len: usize, use_output: impl FnOnce(&mut [MaybeUninit<u8>])) {
  let mut bytes = vec![MaybeUninit::uninit(); len.strict_add(2)];
  bytes[0].write(0x51);
  bytes[len.strict_add(1)].write(0xA3);
  use_output(&mut bytes[1..=len]);
  // SAFETY: both guard bytes were initialized before the exclusive interior borrow.
  let guards = unsafe { (bytes[0].assume_init(), bytes[len.strict_add(1)].assume_init()) };
  assert_eq!(guards, (0x51, 0xA3));
}

fn check_records<C: AeadDirect>(
  cipher: &C,
  wrong_key: &C,
  nonce: &C::Nonce,
  wrong_nonce: &C::Nonce,
  oracle: impl Fn(&[u8]) -> (Vec<u8>, Vec<u8>),
) {
  for len in [
    0usize, 1, 15, 16, 17, 63, 64, 65, 127, 255, 256, 511, 512, 513, 1023, 1024, 1025, 4096, 4097, 65_536,
  ] {
    let original: Vec<_> = (0..len.strict_add(3))
      .map(|i| u8::try_from(i % 251).expect("byte"))
      .collect();
    let source = original.clone();
    let plaintext = &source[3..];
    let (expected, tag_bytes) = oracle(plaintext);
    let tag = C::tag_from_slice(&tag_bytes).expect("oracle tag");
    let mut stored = Vec::with_capacity(len.strict_add(5));
    stored.extend_from_slice(&[0xAB; 5]);
    stored.extend_from_slice(&expected);
    let ciphertext = &stored[5..];

    with_spare(len, |spare| {
      let (actual, initialized) = cipher
        .encrypt_into_uninit(nonce, AAD, plaintext, spare)
        .expect("direct seal");
      assert_eq!(initialized, expected, "ciphertext at {len}");
      assert_eq!(actual.as_ref(), tag_bytes, "tag at {len}");
    });
    with_spare(len, |spare| {
      let opened = cipher
        .decrypt_into_uninit(nonce, AAD, ciphertext, &tag, spare)
        .expect("direct open");
      assert_eq!(opened, plaintext, "plaintext at {len}");
    });
    assert_eq!(source, original);
    assert_eq!(ciphertext, expected);

    if len == 513 {
      for wrong_len in [len.strict_sub(1), len.strict_add(1)] {
        let mut dest = vec![0x81; wrong_len];
        assert_eq!(
          cipher
            .encrypt_into(nonce, AAD, plaintext, &mut dest)
            .expect_err("wrong destination length"),
          SealError::buffer()
        );
        assert_eq!(
          cipher.decrypt_into(nonce, AAD, ciphertext, &tag, &mut dest),
          Err(OpenError::buffer())
        );
        assert!(dest.iter().all(|&b| b == 0x81));
        let mut spare = vec![MaybeUninit::new(0x81); wrong_len];
        assert_eq!(
          cipher
            .encrypt_into_uninit(nonce, AAD, plaintext, &mut spare)
            .expect_err("wrong destination length"),
          SealError::buffer()
        );
        assert_eq!(
          cipher.decrypt_into_uninit(nonce, AAD, ciphertext, &tag, &mut spare),
          Err(OpenError::buffer())
        );
        // SAFETY: each byte started initialized. A public length error preserves it.
        assert!(unsafe { spare.assume_init_ref() }.iter().all(|&b| b == 0x81));
      }
      let mut changed = expected.clone();
      changed[512] ^= 1;
      let mut wrong_tag = tag_bytes;
      wrong_tag[0] ^= 1;
      let wrong_tag = C::tag_from_slice(&wrong_tag).expect("same tag length");
      for (key, iv, aad, input, supplied) in [
        (wrong_key, nonce, AAD, ciphertext, &tag),
        (cipher, wrong_nonce, AAD, ciphertext, &tag),
        (cipher, nonce, b"other".as_slice(), ciphertext, &tag),
        (cipher, nonce, AAD, changed.as_slice(), &tag),
        (cipher, nonce, AAD, ciphertext, &wrong_tag),
      ] {
        let mut guarded = vec![0x81; len.strict_add(2)];
        assert_eq!(
          key.decrypt_into(iv, aad, input, supplied, &mut guarded[1..=len]),
          Err(OpenError::verification())
        );
        assert!(guarded[1..=len].iter().all(|&byte| byte == 0));
        assert_eq!([guarded[0], guarded[len.strict_add(1)]], [0x81; 2]);
      }
      let mut spare = vec![MaybeUninit::uninit(); len];
      assert_eq!(
        cipher.decrypt_into_uninit(nonce, AAD, ciphertext, &wrong_tag, &mut spare),
        Err(OpenError::verification())
      );
      // SAFETY: an authentication failure clears the entire destination, including spare capacity.
      assert!(unsafe { spare.assume_init_ref() }.iter().all(|&byte| byte == 0));
      assert_eq!(
        cipher
          .decrypt_into_uninit(nonce, AAD, ciphertext, &tag, &mut spare)
          .expect("valid record after rejection"),
        plaintext
      );
      assert_eq!(ciphertext, expected);
    }
  }
}

#[cfg(feature = "aegis256")]
#[test]
fn direct_aegis256_records_match_reference() {
  use rscrypto::{Aegis256, Aegis256Key, aead::Nonce256};
  let key = [0x39; 32];
  let nonce = [0xCA; 32];
  check_records(
    &Aegis256::new(&Aegis256Key::from_bytes(key)),
    &Aegis256::new(&Aegis256Key::from_bytes([1; 32])),
    &Nonce256::from_bytes(nonce),
    &Nonce256::from_bytes([2; 32]),
    |plaintext| {
      let (ciphertext, tag) = aegis::aegis256::Aegis256::<16>::new(&key, &nonce).encrypt(plaintext, AAD);
      (ciphertext, tag.to_vec())
    },
  );
}

#[cfg(feature = "xchacha20poly1305")]
#[test]
fn direct_xchacha20poly1305_records_match_reference() {
  use chacha20poly1305::{
    KeyInit, XChaCha20Poly1305 as Oracle,
    aead::{Aead as _, Payload, array::Array},
  };
  use rscrypto::{XChaCha20Poly1305, XChaCha20Poly1305Key, aead::Nonce192};
  let key = [0x39; 32];
  let nonce = [0xCA; 24];
  let oracle = Oracle::new(&Array(key));
  check_records(
    &XChaCha20Poly1305::new(&XChaCha20Poly1305Key::from_bytes(key)),
    &XChaCha20Poly1305::new(&XChaCha20Poly1305Key::from_bytes([1; 32])),
    &Nonce192::from_bytes(nonce),
    &Nonce192::from_bytes([2; 24]),
    |plaintext| {
      let mut combined = oracle
        .encrypt(
          &Array(nonce),
          Payload {
            msg: plaintext,
            aad: AAD,
          },
        )
        .expect("oracle seal");
      let tag = combined.split_off(plaintext.len());
      (combined, tag)
    },
  );
}
