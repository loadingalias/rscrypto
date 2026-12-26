use ml_kem::MlKem512 as Params;
use rscrypto::{
  MlKem512 as Profile, MlKem512Ciphertext as Ciphertext, MlKem512DecapsulationKey as DecapsulationKey,
  MlKem512EncapsulationKey as EncapsulationKey, MlKem512PreparedDecapsulationKey as PreparedDecapsulationKey,
  MlKem512PreparedEncapsulationKey as PreparedEncapsulationKey, MlKem512Seed as Seed,
  MlKem512SharedSecret as SharedSecret,
};

/// The last arc of the identifier `2.16.840.1.101.3.4.4.n`.
const ARC: u8 = 1;

include!("common/mlkem.rs");
