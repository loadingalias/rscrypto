//! Dead-stack scrub for secret workers.
//!
//! A secret worker runs out of line, and its caller then calls a scrub from
//! the same frame. The scrub's buffer occupies the
//! stack the worker just released, so it overwrites register spills and other
//! compiler-created copies that no named owner can clear. `just stack-frames`
//! checks on each reviewed target that every registered worker's linked depth
//! fits within its scrub.

use core::mem::MaybeUninit;

/// Overwrite `WORDS` eight-byte words of dead stack below the caller's frame.
#[cfg(any(
  feature = "ml-kem",
  feature = "ml-dsa",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  all(feature = "aegis256", test),
))]
#[inline(never)]
pub(crate) fn scrub_dead_stack<const WORDS: usize>() {
  // The widest register that each CPU of the target can store.
  cfg_select! {
    all(target_arch = "x86_64", target_feature = "sse2") => {
      // SAFETY: SSE2 is a target feature of this build.
      let zero = unsafe { core::arch::x86_64::_mm_setzero_si128() };
    }
    all(target_arch = "aarch64", target_feature = "neon") => {
      // SAFETY: NEON is a target feature of this build.
      let zero = unsafe { core::arch::aarch64::vdupq_n_u8(0) };
    }
    _ => {
      let zero = 0u64;
    }
  }
  overwrite::<_, WORDS>(zero);
}

/// [`scrub_dead_stack`] with 64-byte stores, for x86-64 workers that run only
/// with AVX-512.
///
/// # Safety
///
/// The caller must ensure that AVX512F is available.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(
    feature = "aes-gcm",
    feature = "chacha20poly1305",
    feature = "xchacha20poly1305",
    feature = "chacha20-rng"
  )
))]
#[inline(never)]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn scrub_dead_stack_avx512<const WORDS: usize>() {
  overwrite::<_, WORDS>(core::arch::x86_64::_mm512_setzero_si512());
}

/// Overwrite a local buffer of `WORDS` eight-byte words with copies of `zero`, a register that holds
/// only zero bits.
///
/// The buffer keeps eight-byte alignment, so the frame needs no realignment and the buffer starts
/// where the dead frames did. Words before its first and after its last register boundary take
/// eight-byte stores.
#[inline(always)]
fn overwrite<Register: Copy, const WORDS: usize>(zero: Register) {
  // Leave the buffer uninitialized so only the volatile stores write it.
  // Volatile stores cannot be elided, and no later access depends on their
  // order, so no fence is needed.
  let mut buffer = [const { MaybeUninit::<u64>::uninit() }; WORDS];
  // SAFETY: `MaybeUninit` accepts any contents, so the words can also hold uninitialized registers.
  let (head, registers, tail) = unsafe { buffer.align_to_mut::<MaybeUninit<Register>>() };
  for word in head.iter_mut().chain(tail) {
    // SAFETY: the exclusive slot is valid for an aligned write, which needs no prior contents.
    unsafe { word.as_mut_ptr().write_volatile(0) };
  }
  // Four stores per iteration let cores with two store ports retire the
  // scrub faster than a one-store loop.
  let (groups, rest) = registers.as_chunks_mut::<4>();
  for group in groups {
    for register in group {
      // SAFETY: as for the words above.
      unsafe { register.as_mut_ptr().write_volatile(zero) };
    }
  }
  for register in rest {
    // SAFETY: as for the words above.
    unsafe { register.as_mut_ptr().write_volatile(zero) };
  }
}
