use core::arch::naked_asm;

use super::{GAMMAS_MONT, Poly};

/// # Safety
/// `acc` is a readable and writable 256-coefficient polynomial. `a` and `b` are readable
/// 256-coefficient polynomials that do not overlap `acc`. `gammas_mont` holds the 128
/// Montgomery gammas.
#[cfg(target_os = "macos")]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_mlkem_basemul_accumulate_aarch64_apple_darwin(
  acc: *mut u16,
  a: *const u16,
  b: *const u16,
  gammas_mont: *const i16,
) {
  naked_asm!(
    include_str!("../asm/rscrypto_mlkem_basemul_aarch64_apple_darwin.s"),
    k = const 1,
    me = sym rscrypto_mlkem_basemul_accumulate_aarch64_apple_darwin,
  );
}

/// # Safety
/// `acc` is a readable and writable 256-coefficient polynomial. `a` and `b` each hold 2
/// contiguous 256-coefficient polynomials that do not overlap `acc`. `gammas_mont` holds the
/// 128 Montgomery gammas.
#[cfg(target_os = "macos")]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_mlkem_basemul_accumulate_k2_aarch64_apple_darwin(
  acc: *mut u16,
  a: *const u16,
  b: *const u16,
  gammas_mont: *const i16,
) {
  naked_asm!(
    include_str!("../asm/rscrypto_mlkem_basemul_aarch64_apple_darwin.s"),
    k = const 2,
    me = sym rscrypto_mlkem_basemul_accumulate_k2_aarch64_apple_darwin,
  );
}

/// # Safety
/// `acc` is a readable and writable 256-coefficient polynomial. `a` and `b` each hold 3
/// contiguous 256-coefficient polynomials that do not overlap `acc`. `gammas_mont` holds the
/// 128 Montgomery gammas.
#[cfg(target_os = "macos")]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_mlkem_basemul_accumulate_k3_aarch64_apple_darwin(
  acc: *mut u16,
  a: *const u16,
  b: *const u16,
  gammas_mont: *const i16,
) {
  naked_asm!(
    include_str!("../asm/rscrypto_mlkem_basemul_aarch64_apple_darwin.s"),
    k = const 3,
    me = sym rscrypto_mlkem_basemul_accumulate_k3_aarch64_apple_darwin,
  );
}

/// # Safety
/// `acc` is a readable and writable 256-coefficient polynomial. `a` and `b` each hold 4
/// contiguous 256-coefficient polynomials that do not overlap `acc`. `gammas_mont` holds the
/// 128 Montgomery gammas.
#[cfg(target_os = "macos")]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_mlkem_basemul_accumulate_k4_aarch64_apple_darwin(
  acc: *mut u16,
  a: *const u16,
  b: *const u16,
  gammas_mont: *const i16,
) {
  naked_asm!(
    include_str!("../asm/rscrypto_mlkem_basemul_aarch64_apple_darwin.s"),
    k = const 4,
    me = sym rscrypto_mlkem_basemul_accumulate_k4_aarch64_apple_darwin,
  );
}

/// # Safety
/// `acc` is a readable and writable 256-coefficient polynomial. `a` and `b` each hold 2
/// contiguous 256-coefficient polynomials that do not overlap `acc`. `gammas_mont` holds the
/// 128 Montgomery gammas.
#[cfg(target_os = "linux")]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_mlkem_basemul_accumulate_k2_aarch64_linux(
  acc: *mut u16,
  a: *const u16,
  b: *const u16,
  gammas_mont: *const i16,
) {
  naked_asm!(
    include_str!("../asm/rscrypto_mlkem_basemul_aarch64_linux.s"),
    k = const 2,
    me = sym rscrypto_mlkem_basemul_accumulate_k2_aarch64_linux,
  );
}

/// # Safety
/// `acc` is a readable and writable 256-coefficient polynomial. `a` and `b` each hold 3
/// contiguous 256-coefficient polynomials that do not overlap `acc`. `gammas_mont` holds the
/// 128 Montgomery gammas.
#[cfg(target_os = "linux")]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_mlkem_basemul_accumulate_k3_aarch64_linux(
  acc: *mut u16,
  a: *const u16,
  b: *const u16,
  gammas_mont: *const i16,
) {
  naked_asm!(
    include_str!("../asm/rscrypto_mlkem_basemul_aarch64_linux.s"),
    k = const 3,
    me = sym rscrypto_mlkem_basemul_accumulate_k3_aarch64_linux,
  );
}

/// # Safety
/// `acc` is a readable and writable 256-coefficient polynomial. `a` and `b` each hold 4
/// contiguous 256-coefficient polynomials that do not overlap `acc`. `gammas_mont` holds the
/// 128 Montgomery gammas.
#[cfg(target_os = "linux")]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_mlkem_basemul_accumulate_k4_aarch64_linux(
  acc: *mut u16,
  a: *const u16,
  b: *const u16,
  gammas_mont: *const i16,
) {
  naked_asm!(
    include_str!("../asm/rscrypto_mlkem_basemul_aarch64_linux.s"),
    k = const 4,
    me = sym rscrypto_mlkem_basemul_accumulate_k4_aarch64_linux,
  );
}

#[inline]
#[cfg(target_os = "macos")]
/// # Safety
///
/// The active platform must provide the matching ML-KEM AArch64 assembly
/// backend. `acc`, `a`, and `b` must be valid, non-overlapping polynomials.
pub(super) unsafe fn basemul_accumulate_asm(acc: &mut Poly, a: &Poly, b: &Poly) {
  // SAFETY: ML-KEM aarch64 base-multiply assembly call because:
  // 1. `acc`, `a`, and `b` are fixed 256-coefficient polynomials matching the assembly ABI.
  // 2. `GAMMAS_MONT` is a fixed 128-lane i16 table matching the 128 ML-KEM base-case products.
  // 3. This function is compiled only for aarch64 macOS with baseline Advanced SIMD support.
  // 4. The assembly performs 16 fixed chunks with memory addresses determined only by public ML-KEM
  //    dimensions.
  unsafe {
    rscrypto_mlkem_basemul_accumulate_aarch64_apple_darwin(
      acc.as_mut_ptr(),
      a.as_ptr(),
      b.as_ptr(),
      GAMMAS_MONT.as_ptr(),
    );
  }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[inline]
/// # Safety
///
/// The active platform must provide the matching ML-KEM AArch64 assembly
/// backend. `a` and `b` must each reference at least `2 * N` readable,
/// contiguous coefficients and must not overlap the uniquely borrowed `acc`.
pub(super) unsafe fn basemul_accumulate_k2_asm_ptr(acc: &mut Poly, a: *const u16, b: *const u16) {
  #[cfg(target_os = "macos")]
  {
    // SAFETY: ML-KEM aarch64 Darwin K=2 dot-product assembly call because:
    // 1. `acc` is a fixed 256-coefficient polynomial matching the assembly ABI.
    // 2. `a` and `b` point to contiguous `[[u16; 256]; 2]` polynomial vectors supplied by production
    //    `PolyVec<2>` storage.
    // 3. `GAMMAS_MONT` is a fixed 128-lane i16 table matching the 128 ML-KEM base-case products.
    // 4. This module is compiled only for aarch64 macOS with baseline Advanced SIMD support.
    // 5. The assembly performs fixed public loops with no coefficient-dependent memory addresses.
    unsafe {
      rscrypto_mlkem_basemul_accumulate_k2_aarch64_apple_darwin(acc.as_mut_ptr(), a, b, GAMMAS_MONT.as_ptr());
    }
  }

  #[cfg(target_os = "linux")]
  {
    // SAFETY: ML-KEM aarch64 Linux K=2 dot-product assembly call because:
    // 1. `acc` is a fixed 256-coefficient polynomial matching the assembly ABI.
    // 2. `a` and `b` point to contiguous `[[u16; 256]; 2]` polynomial vectors supplied by production
    //    `PolyVec<2>` storage.
    // 3. `GAMMAS_MONT` is a fixed 128-lane i16 table matching the 128 ML-KEM base-case products.
    // 4. This module is compiled only for aarch64 Linux with baseline Advanced SIMD support.
    // 5. The assembly performs fixed public loops with no coefficient-dependent memory addresses.
    unsafe {
      rscrypto_mlkem_basemul_accumulate_k2_aarch64_linux(acc.as_mut_ptr(), a, b, GAMMAS_MONT.as_ptr());
    }
  }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[inline]
/// # Safety
///
/// The active platform must provide the matching ML-KEM AArch64 assembly
/// backend. `a` and `b` must each reference at least `3 * N` readable,
/// contiguous coefficients and must not overlap the uniquely borrowed `acc`.
pub(super) unsafe fn basemul_accumulate_k3_asm_ptr(acc: &mut Poly, a: *const u16, b: *const u16) {
  #[cfg(target_os = "macos")]
  {
    // SAFETY: ML-KEM aarch64 Darwin K=3 dot-product assembly call because:
    // 1. `acc` is a fixed 256-coefficient polynomial matching the assembly ABI.
    // 2. `a` and `b` point to contiguous `[[u16; 256]; 3]` polynomial vectors supplied by production
    //    `PolyVec<3>` storage.
    // 3. `GAMMAS_MONT` is a fixed 128-lane i16 table matching the 128 ML-KEM base-case products.
    // 4. This module is compiled only for aarch64 macOS with baseline Advanced SIMD support.
    // 5. The assembly performs fixed public loops with no coefficient-dependent memory addresses.
    unsafe {
      rscrypto_mlkem_basemul_accumulate_k3_aarch64_apple_darwin(acc.as_mut_ptr(), a, b, GAMMAS_MONT.as_ptr());
    }
  }

  #[cfg(target_os = "linux")]
  {
    // SAFETY: ML-KEM aarch64 Linux K=3 dot-product assembly call because:
    // 1. `acc` is a fixed 256-coefficient polynomial matching the assembly ABI.
    // 2. `a` and `b` point to contiguous `[[u16; 256]; 3]` polynomial vectors supplied by production
    //    `PolyVec<3>` storage.
    // 3. `GAMMAS_MONT` is a fixed 128-lane i16 table matching the 128 ML-KEM base-case products.
    // 4. This module is compiled only for aarch64 Linux with baseline Advanced SIMD support.
    // 5. The assembly performs fixed public loops with no coefficient-dependent memory addresses.
    unsafe {
      rscrypto_mlkem_basemul_accumulate_k3_aarch64_linux(acc.as_mut_ptr(), a, b, GAMMAS_MONT.as_ptr());
    }
  }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[inline]
/// # Safety
///
/// The active platform must provide the matching ML-KEM AArch64 assembly
/// backend. `a` and `b` must each reference at least `4 * N` readable,
/// contiguous coefficients and must not overlap the uniquely borrowed `acc`.
pub(super) unsafe fn basemul_accumulate_k4_asm_ptr(acc: &mut Poly, a: *const u16, b: *const u16) {
  #[cfg(target_os = "macos")]
  {
    // SAFETY: ML-KEM aarch64 Darwin K=4 dot-product assembly call because:
    // 1. `acc` is a fixed 256-coefficient polynomial matching the assembly ABI.
    // 2. `a` and `b` point to contiguous `[[u16; 256]; 4]` polynomial vectors supplied by production
    //    `PolyVec<4>` storage.
    // 3. `GAMMAS_MONT` is a fixed 128-lane i16 table matching the 128 ML-KEM base-case products.
    // 4. This module is compiled only for aarch64 macOS with baseline Advanced SIMD support.
    // 5. The assembly performs fixed public loops with no coefficient-dependent memory addresses.
    unsafe {
      rscrypto_mlkem_basemul_accumulate_k4_aarch64_apple_darwin(acc.as_mut_ptr(), a, b, GAMMAS_MONT.as_ptr());
    }
  }

  #[cfg(target_os = "linux")]
  {
    // SAFETY: ML-KEM aarch64 Linux K=4 dot-product assembly call because:
    // 1. `acc` is a fixed 256-coefficient polynomial matching the assembly ABI.
    // 2. `a` and `b` point to contiguous `[[u16; 256]; 4]` polynomial vectors supplied by production
    //    `PolyVec<4>` storage.
    // 3. `GAMMAS_MONT` is a fixed 128-lane i16 table matching the 128 ML-KEM base-case products.
    // 4. This module is compiled only for aarch64 Linux with baseline Advanced SIMD support.
    // 5. The assembly performs fixed public loops with no coefficient-dependent memory addresses.
    unsafe {
      rscrypto_mlkem_basemul_accumulate_k4_aarch64_linux(acc.as_mut_ptr(), a, b, GAMMAS_MONT.as_ptr());
    }
  }
}
