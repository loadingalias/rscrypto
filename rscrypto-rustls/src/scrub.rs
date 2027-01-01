//! Dead-stack scrub for secret workers.
//!
//! Each secret call of rscrypto overwrites the stack that it used. But a move of a secret leaves one more copy, in a
//! frame of this crate or of rustls. So such a move runs in a worker, and its caller then overwrites the stack below
//! itself. `just stack-frames` checks on each reviewed target that the depth of every worker fits its scrub.

/// Runs `work` below the caller's frame, and then overwrites `WORDS` eight-byte words of the stack that it used, also
/// when it unwinds.
///
/// `work` captures its secrets by reference. A secret that it returns goes straight to the memory of the caller.
#[inline(always)]
pub(crate) fn scrubbed<const WORDS: usize, T>(work: impl FnOnce() -> T) -> T {
  /// `just stack-frames` finds each worker by this name.
  #[inline(never)]
  fn worker<const WORDS: usize, T>(work: impl FnOnce() -> T) -> T {
    work()
  }

  // The guard drops after the tail expression has written the result.
  let _scrub = core::mem::DropGuard::new((), |()| scrub_dead_stack::<WORDS>());
  worker::<WORDS, T>(work)
}

/// Overwrites `WORDS` eight-byte words of the stack below the caller's frame.
#[inline(never)]
fn scrub_dead_stack<const WORDS: usize>() {
  // The compiler clears a smaller array without a call. Its frame then does not reach the first word below the caller.
  const { assert!(WORDS >= 72) };
  let mut stack = [[0u8; 8]; WORDS];
  rscrypto::traits::ct::zeroize(stack.as_flattened_mut());
}
