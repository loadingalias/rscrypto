rscrypto_fuzz::aead_target!(
  ChaCha20Poly1305,
  chacha20poly1305::ChaCha20Poly1305,
  Some(rscrypto_fuzz::AeadForms::GATHER)
);
