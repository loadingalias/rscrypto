use core::arch::asm;

/// AES round keys stored as `N` × 16-byte arrays for Zvkned: 11 for AES-128 and 15 for AES-256.
///
/// Round keys are loaded from memory into vector registers per call
/// since RISC-V `vreg` is clobber-only (cannot be used as input/output).
#[repr(C, align(64))]
pub(super) struct RvRoundKeys<const N: usize> {
  rk: [[u8; 16]; N],
}

/// The AES-128 schedule: 11 round keys, 10 rounds.
pub(super) type Rv128RoundKeys = RvRoundKeys<11>;
/// The AES-256 schedule: 15 round keys, 14 rounds.
pub(super) type Rv256RoundKeys = RvRoundKeys<15>;

impl<const N: usize> RvRoundKeys<N> {
  /// Zeroize all round keys via volatile writes.
  pub(super) fn zeroize(&mut self) {
    // SAFETY: [[u8; 16]; N] is layout-compatible with [u8; N * 16].
    let bytes = unsafe { core::slice::from_raw_parts_mut(self.rk.as_mut_ptr().cast::<u8>(), N.strict_mul(16)) };
    crate::traits::ct::zeroize(bytes);
  }
}

/// Expand an AES-256 key into the Zvkned schedule (FIPS 197 section 5.2).
///
/// `vaeskf2.vi vd, vs2, i` reads round key `i - 2` from `vd` and round key `i - 1` from `vs2`, and
/// writes round key `i` to `vd` (RISC-V vector crypto 1.0, Zvkned). Each element group holds a
/// round key in AES byte order, as the round instructions read it.
///
/// # Safety
/// Caller must ensure Zvkned vector crypto extension is available.
#[target_feature(enable = "v", enable = "zvkned")]
pub(super) unsafe fn expand_key(key: &[u8; 32]) -> Rv256RoundKeys {
  let mut keys = Rv256RoundKeys { rk: [[0; 16]; 15] };
  // SAFETY: target_feature gate guarantees Zvkned availability. The byte loads read the 32 key
  // bytes, which need no alignment, and the 15 stores fill the 240-byte schedule in order.
  unsafe {
    asm!(
      "vsetivli zero, 16, e8, m1, ta, ma",
      "vle8.v v1, ({key})",
      "vle8.v v2, ({key_hi})",
      "vsetivli zero, 4, e32, m1, ta, ma",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v1, v2, 2",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v2, v1, 3",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v1, v2, 4",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v2, v1, 5",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v1, v2, 6",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v2, v1, 7",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v1, v2, 8",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v2, v1, 9",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v1, v2, 10",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v2, v1, 11",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v1, v2, 12",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v2, v1, 13",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf2.vi v1, v2, 14",
      "vse32.v v1, ({rk})",
      key = in(reg) key.as_ptr(),
      key_hi = in(reg) key[16..].as_ptr(),
      rk = inout(reg) keys.rk.as_mut_ptr() => _,
      out("v1") _,
      out("v2") _,
      options(nostack),
    );
  }
  keys
}

/// Encrypt one block with Zvkned in one asm block, because vector registers cannot cross asm
/// statements. Round key `i` is positional operand `{i}`; the list names the middle rounds.
macro_rules! encrypt_block_asm {
  ($block:ident, $rk:ident, [$($mid:literal)+], $last:literal) => {
    asm!(
      // Set vl=4 elements of e32 (= 128 bits) in a single vector register.
      "vsetivli zero, 4, e32, m1, ta, ma",
      // Load plaintext into v1.
      "vle32.v v1, ({block})",
      // Initial AddRoundKey (XOR with K0).
      "vle32.v v2, ({0})",
      "vaesz.vs v1, v2",
      // Middle rounds: SubBytes + ShiftRows + MixColumns + AddRoundKey.
      $(concat!("vle32.v v2, ({", $mid, "})"), "vaesem.vs v1, v2",)+
      // Final round: SubBytes + ShiftRows + AddRoundKey (no MixColumns).
      concat!("vle32.v v2, ({", $last, "})"),
      "vaesef.vs v1, v2",
      // Store ciphertext.
      "vse32.v v1, ({block})",
      in(reg) $rk[0].as_ptr(),
      $(in(reg) $rk[$mid].as_ptr(),)+
      in(reg) $rk[$last].as_ptr(),
      block = in(reg) $block,
      out("v1") _,
      out("v2") _,
      options(nostack),
    )
  };
}

/// Encrypt a single 16-byte block using AES with Zvkned.
///
/// Performs all `N - 1` rounds in a single asm block, keeping state in v1
/// and loading round keys into v2 from memory. This avoids the vreg
/// input/output limitation since everything goes through memory.
///
/// # Safety
/// Caller must ensure Zvkned vector crypto extension is available.
#[target_feature(enable = "v", enable = "zvkned")]
pub(super) unsafe fn encrypt_block<const N: usize>(keys: &RvRoundKeys<N>, block: &mut [u8; 16]) {
  const { assert!(N == 11 || N == 15, "an AES-128 or AES-256 schedule") };
  // SAFETY: target_feature gate guarantees Zvkned availability. Each round-key pointer comes from
  // `keys.rk`, which holds all `N` round keys, and the block pointer covers one writable block.
  unsafe {
    let block_ptr = block.as_mut_ptr();
    let rk = &keys.rk;
    if N == 11 {
      encrypt_block_asm!(block_ptr, rk, [1 2 3 4 5 6 7 8 9], 10);
    } else {
      encrypt_block_asm!(block_ptr, rk, [1 2 3 4 5 6 7 8 9 10 11 12 13], 14);
    }
  }
}

/// Encrypt four blocks with Zvkned in one asm block, as `encrypt_block_asm` does for one.
macro_rules! encrypt_4blocks_asm {
  ($b0:ident, $b1:ident, $b2:ident, $b3:ident, $rk:ident, [$($mid:literal)+], $last:literal) => {
    asm!(
      "vsetivli zero, 4, e32, m1, ta, ma",
      "vle32.v v1, ({b0})",
      "vle32.v v2, ({b1})",
      "vle32.v v3, ({b2})",
      "vle32.v v4, ({b3})",
      "vle32.v v5, ({0})",
      "vaesz.vs v1, v5",
      "vaesz.vs v2, v5",
      "vaesz.vs v3, v5",
      "vaesz.vs v4, v5",
      $(
        concat!("vle32.v v5, ({", $mid, "})"),
        "vaesem.vs v1, v5",
        "vaesem.vs v2, v5",
        "vaesem.vs v3, v5",
        "vaesem.vs v4, v5",
      )+
      concat!("vle32.v v5, ({", $last, "})"),
      "vaesef.vs v1, v5",
      "vaesef.vs v2, v5",
      "vaesef.vs v3, v5",
      "vaesef.vs v4, v5",
      "vse32.v v1, ({b0})",
      "vse32.v v2, ({b1})",
      "vse32.v v3, ({b2})",
      "vse32.v v4, ({b3})",
      in(reg) $rk[0].as_ptr(),
      $(in(reg) $rk[$mid].as_ptr(),)+
      in(reg) $rk[$last].as_ptr(),
      b0 = in(reg) $b0,
      b1 = in(reg) $b1,
      b2 = in(reg) $b2,
      b3 = in(reg) $b3,
      out("v1") _,
      out("v2") _,
      out("v3") _,
      out("v4") _,
      out("v5") _,
      options(nostack),
    )
  };
}

/// Encrypt four independent 16-byte blocks using AES with Zvkned.
///
/// CTR mode feeds AES independent counter blocks. Running four states in one
/// target-feature scope exposes the same instruction-level parallelism that
/// the fallback vperm/fixslice kernels already use for large buffers.
///
/// # Safety
/// Caller must ensure Zvkned vector crypto extension is available.
#[target_feature(enable = "v", enable = "zvkned")]
pub(super) unsafe fn encrypt_4blocks<const N: usize>(keys: &RvRoundKeys<N>, blocks: &mut [[u8; 16]; 4]) {
  const { assert!(N == 11 || N == 15, "an AES-128 or AES-256 schedule") };
  // SAFETY: four-block Zvkned AES because:
  // 1. The caller guarantees `v` + `zvkned` are available for this target-feature scope.
  // 2. `blocks` is exactly four initialized 16-byte AES states and each pointer stays in bounds.
  // 3. Round-key pointers come from `keys.rk`, which contains all `N` round keys.
  unsafe {
    let b0 = blocks[0].as_mut_ptr();
    let b1 = blocks[1].as_mut_ptr();
    let b2 = blocks[2].as_mut_ptr();
    let b3 = blocks[3].as_mut_ptr();
    let rk = &keys.rk;
    if N == 11 {
      encrypt_4blocks_asm!(b0, b1, b2, b3, rk, [1 2 3 4 5 6 7 8 9], 10);
    } else {
      encrypt_4blocks_asm!(b0, b1, b2, b3, rk, [1 2 3 4 5 6 7 8 9 10 11 12 13], 14);
    }
  }
}

// AES-128 (11 round keys, 10 rounds)

/// Expand an AES-128 key into the Zvkned schedule (FIPS 197 section 5.2).
///
/// `vaeskf1.vi vd, vs2, i` reads round key `i - 1` from `vs2` and writes round key `i` to `vd`
/// (RISC-V vector crypto 1.0, Zvkned).
///
/// # Safety
/// Caller must ensure Zvkned vector crypto extension is available.
#[target_feature(enable = "v", enable = "zvkned")]
pub(super) unsafe fn expand_key_128(key: &[u8; 16]) -> Rv128RoundKeys {
  let mut keys = Rv128RoundKeys { rk: [[0; 16]; 11] };
  // SAFETY: target_feature gate guarantees Zvkned availability. The byte load reads the 16 key
  // bytes, which need no alignment, and the 11 stores fill the 176-byte schedule in order.
  unsafe {
    asm!(
      "vsetivli zero, 16, e8, m1, ta, ma",
      "vle8.v v1, ({key})",
      "vsetivli zero, 4, e32, m1, ta, ma",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v2, v1, 1",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v1, v2, 2",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v2, v1, 3",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v1, v2, 4",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v2, v1, 5",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v1, v2, 6",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v2, v1, 7",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v1, v2, 8",
      "vse32.v v1, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v2, v1, 9",
      "vse32.v v2, ({rk})",
      "addi {rk}, {rk}, 16",
      "vaeskf1.vi v1, v2, 10",
      "vse32.v v1, ({rk})",
      key = in(reg) key.as_ptr(),
      rk = inout(reg) keys.rk.as_mut_ptr() => _,
      out("v1") _,
      out("v2") _,
      options(nostack),
    );
  }
  keys
}

/// Decrypt a single 16-byte block using AES-128 with Zvkned.
///
/// `vaesdm` applies InvShiftRows, InvSubBytes, the round key, then InvMixColumns, so the inverse
/// cipher of FIPS 197 section 5.3 runs on the encryption schedule in reverse order.
///
/// # Safety
/// Caller must ensure Zvkned vector crypto extension is available.
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "v", enable = "zvkned")]
pub(super) unsafe fn decrypt_block_128(keys: &Rv128RoundKeys, block: &mut [u8; 16]) {
  // SAFETY: target_feature gate guarantees Zvkned availability. Every vector load and store
  // covers one complete 16-byte block or round key, and `vl` is set to four 32-bit elements.
  unsafe {
    let block_ptr = block.as_mut_ptr();
    let rk = &keys.rk;

    asm!(
      "vsetivli zero, 4, e32, m1, ta, ma",
      "vle32.v v1, ({block})",
      "vle32.v v2, ({rk10})",
      "vaesz.vs v1, v2",
      // Rounds 9 down to 1.
      "vle32.v v2, ({rk9})",
      "vaesdm.vs v1, v2",
      "vle32.v v2, ({rk8})",
      "vaesdm.vs v1, v2",
      "vle32.v v2, ({rk7})",
      "vaesdm.vs v1, v2",
      "vle32.v v2, ({rk6})",
      "vaesdm.vs v1, v2",
      "vle32.v v2, ({rk5})",
      "vaesdm.vs v1, v2",
      "vle32.v v2, ({rk4})",
      "vaesdm.vs v1, v2",
      "vle32.v v2, ({rk3})",
      "vaesdm.vs v1, v2",
      "vle32.v v2, ({rk2})",
      "vaesdm.vs v1, v2",
      "vle32.v v2, ({rk1})",
      "vaesdm.vs v1, v2",
      // Final round.
      "vle32.v v2, ({rk0})",
      "vaesdf.vs v1, v2",
      "vse32.v v1, ({block})",
      block = in(reg) block_ptr,
      rk0 = in(reg) rk[0].as_ptr(),
      rk1 = in(reg) rk[1].as_ptr(),
      rk2 = in(reg) rk[2].as_ptr(),
      rk3 = in(reg) rk[3].as_ptr(),
      rk4 = in(reg) rk[4].as_ptr(),
      rk5 = in(reg) rk[5].as_ptr(),
      rk6 = in(reg) rk[6].as_ptr(),
      rk7 = in(reg) rk[7].as_ptr(),
      rk8 = in(reg) rk[8].as_ptr(),
      rk9 = in(reg) rk[9].as_ptr(),
      rk10 = in(reg) rk[10].as_ptr(),
      out("v1") _,
      out("v2") _,
      options(nostack),
    );
  }
}
