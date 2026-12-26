use ml_kem::MlKem768 as Params;
use rscrypto::{
  MlKem768 as Profile, MlKem768Ciphertext as Ciphertext, MlKem768DecapsulationKey as DecapsulationKey,
  MlKem768EncapsulationKey as EncapsulationKey, MlKem768PreparedDecapsulationKey as PreparedDecapsulationKey,
  MlKem768PreparedEncapsulationKey as PreparedEncapsulationKey, MlKem768Seed as Seed,
  MlKem768SharedSecret as SharedSecret,
};

/// The last arc of the identifier `2.16.840.1.101.3.4.4.n`.
const ARC: u8 = 2;

include!("common/mlkem.rs");
