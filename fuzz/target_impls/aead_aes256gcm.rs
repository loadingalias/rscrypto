rscrypto_fuzz::aead_target!(Aes256Gcm, aes_gcm::Aes256Gcm, Some(rscrypto_fuzz::AeadForms::GATHER));
