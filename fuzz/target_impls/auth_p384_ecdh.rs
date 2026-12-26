use p384 as oracle;
use rscrypto::{P384EphemeralSecret as Secret, P384KeyGenerationError as GenerationError, P384PublicKey as PublicKey};

include!("common/ecdh.rs");
