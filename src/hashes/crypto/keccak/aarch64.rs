//! Keccak-f[1600] assembly for AArch64.
//!
//! `scripts/asm/keccak_aarch64.py` generates the kernels for one, two, and three states, and explains their structure.
//! Two states share the vector registers, one in each 64-bit lane. A third state uses the general registers. A kernel
//! uses the frame pointer and the link register for two of its lanes there, so it is only for Linux.
//!
//! The `narrow` kernels are for a core that runs the SHA3 instructions on one of its vector pipes. The `wide` kernels are
//! for a core that runs them on each vector pipe.

/// The round constants in the order in which the kernels read them. Each two rounds take six words: both constants
/// twice, for the two vector lanes, then both in the frame of lane 0 of the general registers. A zero ends the table.
static ROUND_CONSTANTS: [u64; 73] = round_constants();

const fn round_constants() -> [u64; 73] {
  /// Lane 0 in the general registers is `register.rotate_left(FRAME)` before and after each round.
  const FRAME: u32 = 52;

  let mut table = [0; 73];
  let (rounds, _) = super::RC.as_chunks::<2>();
  let (groups, _) = table.as_chunks_mut::<6>();
  let mut at = 0usize;
  while at < rounds.len() {
    let [a, b] = rounds[at];
    groups[at] = [a, a, b, b, a.rotate_right(FRAME), b.rotate_right(FRAME)];
    at = at.strict_add(1);
  }
  table
}

/// Defines a function for each generated kernel.
macro_rules! kernels {
  ($($(#[$attribute:meta])* $name:ident($($state:ident),+) = $source:literal;)+) => {$(
    $(#[$attribute])*
    ///
    /// # Safety
    ///
    /// The CPU has the SHA3 instructions, or the kernel is `x1_narrow` or `x1_wide`.
    #[inline(always)]
    pub(super) unsafe fn $name($($state: &mut [u64; 25]),+) {
      /// # Safety
      ///
      /// The CPU has the instructions of the kernel, and `constants` is [`ROUND_CONSTANTS`].
      #[unsafe(naked)]
      unsafe extern "C" fn kernel($($state: &mut [u64; 25],)+ constants: &[u64; 73]) {
        core::arch::naked_asm!(include_str!($source))
      }
      // SAFETY: The kernel is valid here because:
      // 1. The caller guarantees its instructions.
      // 2. It reads and writes the 25 lanes of each state, and reads the table up to its zero.
      // 3. It follows the procedure call standard, and uses only the stack of its own frame.
      unsafe { kernel($($state,)+ &ROUND_CONSTANTS) }
    }
  )+};
}

kernels! {
  /// Permutes one state in the general registers.
  #[cfg(all(target_os = "linux", not(feature = "portable-only")))]
  x1_narrow(state) = "aarch64_x1_narrow.S";

  /// Permutes one state in the general registers.
  #[cfg(all(target_os = "linux", not(feature = "portable-only")))]
  x1_wide(state) = "aarch64_x1_wide.S";

  /// Permutes one state in the vector registers.
  #[cfg(target_vendor = "apple")]
  x1_vector(state) = "aarch64_x1_vector.S";

  /// Permutes two states.
  #[cfg(target_os = "linux")]
  x2_narrow(a, b) = "aarch64_x2_narrow.S";

  /// Permutes two states.
  x2_wide(a, b) = "aarch64_x2_wide.S";

  /// Permutes three states. The third one uses the general registers.
  #[cfg(all(target_os = "linux", any(feature = "ml-kem", feature = "ml-dsa")))]
  x3_narrow(a, b, c) = "aarch64_x3_narrow.S";

  /// Permutes three states. The third one uses the general registers.
  #[cfg(all(target_os = "linux", any(feature = "ml-kem", feature = "ml-dsa")))]
  x3_wide(a, b, c) = "aarch64_x3_wide.S";
}
