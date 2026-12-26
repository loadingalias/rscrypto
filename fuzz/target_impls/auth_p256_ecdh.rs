use p256 as oracle;
use rscrypto::{P256EphemeralSecret as Secret, P256KeyGenerationError as GenerationError, P256PublicKey as PublicKey};

include!("common/ecdh.rs");
