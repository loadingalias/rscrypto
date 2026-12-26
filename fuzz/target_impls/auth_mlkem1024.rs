use ml_kem::MlKem1024 as Params;
use rscrypto::{
  MlKem1024 as Profile, MlKem1024Ciphertext as Ciphertext, MlKem1024DecapsulationKey as DecapsulationKey,
  MlKem1024EncapsulationKey as EncapsulationKey, MlKem1024PreparedDecapsulationKey as PreparedDecapsulationKey,
  MlKem1024PreparedEncapsulationKey as PreparedEncapsulationKey, MlKem1024Seed as Seed,
  MlKem1024SharedSecret as SharedSecret,
};

/// The last arc of the identifier `2.16.840.1.101.3.4.4.n`.
const ARC: u8 = 3;

include!("common/mlkem.rs");
