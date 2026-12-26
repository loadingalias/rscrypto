use core::cell::RefCell;

use rustls::crypto::{GetRandomFailed, SecureRandom};

std::thread_local! {
  static DRAWS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// The random source of the provider: the bytes in `DRAWS`. A draw fails when too few of them remain.
#[derive(Debug)]
struct Draws;

impl SecureRandom for Draws {
  fn fill(&self, out: &mut [u8]) -> Result<(), GetRandomFailed> {
    DRAWS.with_borrow_mut(|draws| {
      out.copy_from_slice(draws.get(..out.len()).ok_or(GetRandomFailed)?);
      drop(draws.drain(..out.len()));
      Ok(())
    })
  }
}
