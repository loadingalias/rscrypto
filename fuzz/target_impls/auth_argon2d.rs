use rscrypto::Argon2d as Hasher;

const ALGORITHM: argon2::Algorithm = argon2::Algorithm::Argon2d;

include!("common/argon2.rs");
