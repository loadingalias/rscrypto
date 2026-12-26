rscrypto_fuzz::aead_target!(
  XChaCha20Poly1305,
  chacha20poly1305::XChaCha20Poly1305,
  Some(rscrypto_fuzz::AeadForms::DIRECT)
);
