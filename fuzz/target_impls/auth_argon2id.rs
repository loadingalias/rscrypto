use rscrypto::Argon2id as Hasher;

const ALGORITHM: argon2::Algorithm = argon2::Algorithm::Argon2id;

include!("common/argon2.rs");
