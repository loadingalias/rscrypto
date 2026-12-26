use core::convert::Infallible;

use hpke::rand_core::{TryCryptoRng, TryRng};

/// The random bytes of the input, for the oracle.
struct Random([u8; 64]);

impl TryRng for Random {
  type Error = Infallible;

  fn try_next_u32(&mut self) -> Result<u32, Infallible> {
    let mut bytes = [0; 4];
    self.try_fill_bytes(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
  }

  fn try_next_u64(&mut self) -> Result<u64, Infallible> {
    let mut bytes = [0; 8];
    self.try_fill_bytes(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
  }

  fn try_fill_bytes(&mut self, out: &mut [u8]) -> Result<(), Infallible> {
    out.copy_from_slice(&self.0[..out.len()]);
    Ok(())
  }
}

impl TryCryptoRng for Random {}

include!("x25519.rs");
