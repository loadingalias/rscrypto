use aes_siv::{KeyInit as _, siv::Aes128Siv};
use rscrypto::{
  AesSivCmac256, AesSivCmac256Key, AesSivCmac256Nonce,
  aead::{OpenError, SealError},
};
use rscrypto_fuzz::{FuzzInput, opened, some_or_return, split_at_ratio, tamper};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let key: [u8; 32] = some_or_return!(input.bytes());
  let [nonce_len, aad_ratio, control]: [u8; 3] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let rest = input.rest();
  if rest.is_empty() {
    return;
  }
  let nonce_len = usize::from(nonce_len).rem_euclid(rest.len().min(64)).strict_add(1);
  let (nonce, payload) = rest.split_at(nonce_len);
  let (aad, plaintext) = split_at_ratio(payload, aad_ratio);

  let cipher = AesSivCmac256::new(&AesSivCmac256Key::from_bytes(key));
  let typed = |nonce| AesSivCmac256Nonce::try_from(nonce).expect("the nonce holds at least one byte");
  let mut oracle = Aes128Siv::new(&key.into());
  let sealed = oracle
    .encrypt([aad, nonce], plaintext)
    .expect("two headers are within the limit of S2V");

  let mut out = vec![0; sealed.len()];
  assert_eq!(cipher.seal(typed(nonce), aad, plaintext, &mut out), Ok(()));
  assert_eq!(out, sealed, "combined seal");
  let mut out = plaintext.to_vec();
  let tag = cipher.seal_in_place(typed(nonce), aad, &mut out);
  assert_eq!([tag.as_bytes(), &out[..]].concat(), sealed, "in-place seal");
  let error = cipher.seal(typed(nonce), aad, plaintext, &mut out);
  assert_eq!(error, Err(SealError::buffer()));

  // The oracle judges the genuine message, one hostile change of it, and the plaintext as if it were a sealed message.
  let (mut bad_nonce, mut bad_aad, mut bad) = (nonce.to_vec(), aad.to_vec(), sealed.clone());
  tamper(
    control,
    &mutation,
    &mut bad_nonce,
    &mut bad_aad,
    &mut bad,
    0..AesSivCmac256::TAG_SIZE,
  );
  for (nonce, aad, sealed) in [
    (nonce, aad, &sealed[..]),
    (&bad_nonce, &bad_aad, &bad),
    (nonce, aad, plaintext),
  ] {
    let verdict = oracle.decrypt([aad, nonce], sealed).ok();
    let nonce = typed(nonce);
    let Some((tag, ciphertext)) = sealed.split_at_checked(AesSivCmac256::TAG_SIZE) else {
      assert_eq!(verdict, None, "the oracle opened a message that is shorter than a tag");
      assert_eq!(cipher.open(nonce, aad, sealed, &mut []), Err(OpenError::buffer()));
      continue;
    };
    let tag = AesSivCmac256::tag_from_slice(tag).expect("the start of the message is one tag");
    let expected = opened(verdict, ciphertext.len());

    let mut out = vec![0xa5; ciphertext.len()];
    assert_eq!(
      (cipher.open(nonce, aad, sealed, &mut out), out),
      expected,
      "combined open"
    );
    let mut out = ciphertext.to_vec();
    assert_eq!(
      (cipher.open_in_place(nonce, aad, &mut out, &tag), out),
      expected,
      "in-place open"
    );
    let mut wrong = vec![0xa5; ciphertext.len().strict_add(1)];
    assert_eq!(cipher.open(nonce, aad, sealed, &mut wrong), Err(OpenError::buffer()));
  }
}
