//! Operating-system entropy through [`rscrypto::entropy`].

use rustls::crypto::{GetRandomFailed, SecureRandom};

/// Operating-system entropy. A failed fill clears any partial output.
pub static SECURE_RANDOM: &dyn SecureRandom = &OsRandom;

#[derive(Debug)]
struct OsRandom;

impl SecureRandom for OsRandom {
  fn fill(&self, output: &mut [u8]) -> Result<(), GetRandomFailed> {
    rscrypto::entropy::fill(output).map_err(|_| GetRandomFailed)
  }
}
