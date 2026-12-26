use aegis::aegis256::Aegis256 as Oracle;
use rscrypto::{Aegis256, Aegis256Key};
use rscrypto_fuzz::{AeadForms, FuzzInput, assert_aead, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let key: [u8; 32] = some_or_return!(input.bytes());
  let nonce: [u8; 32] = some_or_return!(input.bytes());
  assert_aead(
    &Aegis256::new(&Aegis256Key::from_bytes(key)),
    nonce,
    input,
    |nonce, aad, plaintext| {
      let (mut sealed, tag) = Oracle::<16>::new(&key, &nonce).encrypt(plaintext, aad);
      sealed.extend_from_slice(&tag);
      sealed
    },
    |nonce, aad, sealed| {
      let (ciphertext, tag) = sealed.split_last_chunk()?;
      Oracle::<16>::new(&key, &nonce).decrypt(ciphertext, tag, aad).ok()
    },
    Some(AeadForms::DIRECT),
  );
}
