//! Keccak-f[1600] assembly for AArch64.
//!
//! `scripts/asm/keccak_aarch64.py` generates the kernels for one, two, and three states, and explains their structure.
//! Two states share the vector registers, one in each 64-bit lane. A third state uses the general registers.
//!
//! The `narrow` kernels suit a core that runs the SHA3 instructions on one of its vector pipes. The `wide` kernels suit
//! a core that runs them on each vector pipe.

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

/// Permutes one state in the general registers.
///
/// Two of the lanes use the frame pointer and the link register, so the kernel is only for Linux.
#[cfg(all(target_os = "linux", not(feature = "portable-only")))]
#[inline(always)]
pub(super) fn x1(state: &mut [u64; 25]) {
  /// # Safety
  ///
  /// `constants` is [`ROUND_CONSTANTS`].
  #[unsafe(naked)]
  unsafe extern "C" fn kernel(state: &mut [u64; 25], constants: &[u64; 73]) {
    core::arch::naked_asm!(include_str!("aarch64_x1.S"))
  }
  // SAFETY: The kernel is valid here because:
  // 1. Each AArch64 CPU has its instructions.
  // 2. It reads and writes the 25 lanes of `state`, and reads the table up to its zero.
  // 3. It follows the procedure call standard, and uses only the stack of its own frame.
  unsafe { kernel(state, &ROUND_CONSTANTS) }
}

/// Defines a function for each generated kernel that needs the SHA3 instructions.
macro_rules! sha3_kernels {
  ($($(#[$attribute:meta])* $name:ident($($state:ident),+) = $source:literal;)+) => {$(
    $(#[$attribute])*
    ///
    /// # Safety
    ///
    /// The CPU has the SHA3 instructions.
    #[inline(always)]
    pub(super) unsafe fn $name($($state: &mut [u64; 25]),+) {
      /// # Safety
      ///
      /// The CPU has the SHA3 instructions, and `constants` is [`ROUND_CONSTANTS`].
      #[unsafe(naked)]
      unsafe extern "C" fn kernel($($state: &mut [u64; 25],)+ constants: &[u64; 73]) {
        core::arch::naked_asm!(include_str!($source))
      }
      // SAFETY: The kernel is valid here because:
      // 1. The caller guarantees the SHA3 instructions.
      // 2. It reads and writes the 25 lanes of each state, and reads the table up to its zero.
      // 3. It follows the procedure call standard, and uses only the stack of its own frame.
      unsafe { kernel($($state,)+ &ROUND_CONSTANTS) }
    }
  )+};
}

sha3_kernels! {
  /// Permutes one state in the vector registers.
  #[cfg(target_vendor = "apple")]
  x1_wide(state) = "aarch64_x1_wide.S";

  /// Permutes two states.
  #[cfg(target_os = "linux")]
  x2_narrow(a, b) = "aarch64_x2_narrow.S";

  /// Permutes two states.
  x2_wide(a, b) = "aarch64_x2_wide.S";

  /// Permutes three states. The third one uses the registers of `x1`.
  #[cfg(all(target_os = "linux", any(feature = "ml-kem", feature = "ml-dsa")))]
  x3_narrow(a, b, c) = "aarch64_x3_narrow.S";

  /// Permutes three states. The third one uses the registers of `x1`.
  #[cfg(all(target_os = "linux", any(feature = "ml-kem", feature = "ml-dsa")))]
  x3_wide(a, b, c) = "aarch64_x3_wide.S";
}

/// Permutes four Keccak-f[1600] states and returns 1, or returns 0 when the SVE vector length is
/// below four 64-bit lanes.
///
/// # Safety
///
/// The CPU supports SVE2-SHA3. Each pointer references a distinct, readable, and writable
/// `[u64; 25]`.
#[cfg(all(target_os = "linux", feature = "ml-kem"))]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_keccakf1600_aarch64_sve2_sha3_x4(
  state_a: *mut u64,
  state_b: *mut u64,
  state_c: *mut u64,
  state_d: *mut u64,
) -> u32 {
  core::arch::naked_asm!(
    include_str!("aarch64_sve2_sha3.S"),
    me = sym rscrypto_keccakf1600_aarch64_sve2_sha3_x4,
  )
}

/// Try to permute four Keccak-f[1600] states using SVE2-SHA3.
///
/// Returns `false` when the runtime SVE vector length is too small for four
/// 64-bit lanes. Callers must still gate this on `aarch64::SVE2_SHA3`.
#[cfg(all(target_os = "linux", feature = "ml-kem"))]
#[inline]
pub(crate) fn keccakf_aarch64_sve2_sha3_x4(
  state_a: &mut [u64; 25],
  state_b: &mut [u64; 25],
  state_c: &mut [u64; 25],
  state_d: &mut [u64; 25],
) -> bool {
  // SAFETY: SVE2-SHA3 x4 assembly call because:
  // 1. Callers gate this wrapper on the runtime `aarch64::SVE2_SHA3` capability.
  // 2. Each state is a distinct initialized `[u64; 25]` mutable reference.
  // 3. The kernel checks `cntd >= 4` before activating four 64-bit lanes; it returns `0` without
  //    touching memory when the vector length is too small.
  // 4. The kernel reads and writes exactly 25 u64 lanes per state.
  unsafe {
    rscrypto_keccakf1600_aarch64_sve2_sha3_x4(
      state_a.as_mut_ptr(),
      state_b.as_mut_ptr(),
      state_c.as_mut_ptr(),
      state_d.as_mut_ptr(),
    ) != 0
  }
}
