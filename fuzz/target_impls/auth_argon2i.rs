use rscrypto::Argon2i as Hasher;

const ALGORITHM: argon2::Algorithm = argon2::Algorithm::Argon2i;

include!("common/argon2.rs");
