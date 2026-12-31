//! Argon2 BlaMka compression kernel dispatch.
//!
//! Exposes the [`KernelId`] enum and the runtime selector that picks the
//! first configured kernel whose required caps are present on the host.
//!
//! The dispatcher is invoked once per [`super::argon2_hash`] call. The fill
//! engine then calls [`KernelId::compress`] for each 1 KiB block. Its direct
//! calls let `just stack-frames` bound the stack of each kernel.

use super::{BLOCK_WORDS, kernels};
use crate::{
  backend::cache::OnceCache,
  platform::{Caps, caps},
};

/// Compression kernel identifier.
///
/// Every shipped kernel has a variant here plus a per-kernel test that
/// pins it against the portable oracle. Variants are `#[cfg]`-gated by
/// target architecture: the enum width stays minimal on each target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KernelId {
  /// Pure-Rust portable implementation. Always available.
  Portable,

  /// aarch64 NEON (4-way parallel BlaMka) diagnostic kernel.
  ///
  /// Production dispatch uses [`Self::Portable`] on AArch64. The NEON
  /// implementation remains available for differential evidence.
  #[cfg(target_arch = "aarch64")]
  Aarch64Neon,

  /// x86_64 AVX2 (4-way parallel BlaMka across YMM registers).
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx2,

  /// x86_64 AVX-512F + AVX-512VL (asymmetric ZMM/YMM design: 8-way
  /// 2-row batched row pass + 4-way YMM column pass with native VPRORQ).
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx512,

  /// powerpc64 VSX with POWER8 vector instructions (4-way parallel BlaMka
  /// over `core::simd::u64x2`).
  #[cfg(target_arch = "powerpc64")]
  PowerVsx,

  /// s390x z/Vector facility (4-way parallel BlaMka with native
  /// `verllg` rotations).
  #[cfg(target_arch = "s390x")]
  S390xVector,

  /// riscv64 RVV (4-way parallel BlaMka via compiler auto-vectorisation
  /// at VL=2 / SEW=64).
  #[cfg(target_arch = "riscv64")]
  Riscv64V,

  /// wasm32 simd128 (4-way parallel BlaMka over `v128`).
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  WasmSimd128,
}

impl KernelId {
  /// Kernel name for diagnostics and per-kernel test plumbing.
  #[must_use]
  pub const fn as_str(self) -> &'static str {
    match self {
      Self::Portable => "portable",
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Neon => "aarch64-neon",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => "x86-avx2",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512 => "x86-avx512",
      #[cfg(target_arch = "powerpc64")]
      Self::PowerVsx => "power-vsx",
      #[cfg(target_arch = "s390x")]
      Self::S390xVector => "s390x-vector",
      #[cfg(target_arch = "riscv64")]
      Self::Riscv64V => "riscv64-v",
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Self::WasmSimd128 => "wasm-simd128",
    }
  }

  /// Compute `dst = G(x, y)`, or `dst ^= G(x, y)` with `xor_into` (RFC 9106
  /// v1.3, pass > 0).
  ///
  /// # Safety
  ///
  /// The host has the [`required_caps`] of this kernel.
  #[inline]
  pub(super) unsafe fn compress(
    self,
    dst: &mut [u64; BLOCK_WORDS],
    x: &[u64; BLOCK_WORDS],
    y: &[u64; BLOCK_WORDS],
    xor_into: bool,
  ) {
    match self {
      Self::Portable => kernels::compress_portable(dst, x, y, xor_into),
      // SAFETY: the caller guarantees the capabilities of this kernel.
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Neon => unsafe { super::aarch64::compress_neon(dst, x, y, xor_into) },
      // SAFETY: the caller guarantees the capabilities of this kernel.
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => unsafe { super::x86_64::compress_avx2(dst, x, y, xor_into) },
      // SAFETY: the caller guarantees the capabilities of this kernel.
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512 => unsafe { super::x86_64::compress_avx512(dst, x, y, xor_into) },
      // SAFETY: the caller guarantees the capabilities of this kernel.
      #[cfg(all(target_arch = "powerpc64", feature = "nightly", not(feature = "portable-only")))]
      Self::PowerVsx => unsafe { super::power::compress_vsx(dst, x, y, xor_into) },
      // SAFETY: the caller guarantees the capabilities of this kernel.
      #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
      Self::S390xVector => unsafe { super::s390x::compress_vector(dst, x, y, xor_into) },
      // SAFETY: the caller guarantees the capabilities of this kernel.
      #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
      Self::Riscv64V => unsafe { super::riscv64::compress_rvv(dst, x, y, xor_into) },
      // SAFETY: the caller guarantees the capabilities of this kernel.
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Self::WasmSimd128 => unsafe { super::wasm::compress_simd128(dst, x, y, xor_into) },
      // Only a `nightly` build without `portable-only` holds the kernels of these targets.
      #[cfg(all(
        any(not(feature = "nightly"), feature = "portable-only"),
        any(target_arch = "powerpc64", target_arch = "s390x", target_arch = "riscv64")
      ))]
      _ => kernels::compress_portable(dst, x, y, xor_into),
    }
  }
}

/// All compiled-in kernels, ordered best-first.
///
/// The dispatcher walks this slice and picks the first entry whose
/// [`required_caps`] is a subset of the host's [`crate::platform::caps()`].
/// Portable is always the last entry — it has empty caps, so it always
/// matches.
pub const ALL_KERNELS: &[KernelId] = &[
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  KernelId::X86Avx512,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  KernelId::X86Avx2,
  #[cfg(target_arch = "aarch64")]
  KernelId::Aarch64Neon,
  #[cfg(all(target_arch = "powerpc64", feature = "nightly", not(feature = "portable-only")))]
  KernelId::PowerVsx,
  #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
  KernelId::S390xVector,
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  KernelId::Riscv64V,
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  KernelId::WasmSimd128,
  KernelId::Portable,
];

/// Whether production dispatch may select `kernel`.
///
/// Keep diagnostic kernels in [`ALL_KERNELS`] so its public compiled-kernel
/// inventory remains stable. Selection policy belongs here instead.
#[inline]
const fn production_dispatch_enabled(kernel: KernelId) -> bool {
  match kernel {
    #[cfg(target_arch = "aarch64")]
    KernelId::Aarch64Neon => false,
    _ => true,
  }
}

/// Capabilities required for `kernel` to be callable on the current host.
#[must_use]
pub const fn required_caps(kernel: KernelId) -> Caps {
  match kernel {
    KernelId::Portable => Caps::from_words([0; 4]),
    #[cfg(target_arch = "aarch64")]
    // NEON is baseline on aarch64 — the cap is always present, but we
    // encode it explicitly so the dispatcher treats all kernels uniformly.
    KernelId::Aarch64Neon => crate::platform::caps::aarch64::NEON,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    KernelId::X86Avx2 => crate::platform::caps::x86::AVX2,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // AVX-512F powers the ZMM-wide row pass; AVX-512VL gives the YMM-form
    // VPRORQ used by the 4-way column pass. Both are required.
    KernelId::X86Avx512 => crate::platform::caps::x86::AVX512F.union(crate::platform::caps::x86::AVX512VL),
    #[cfg(target_arch = "powerpc64")]
    // `vmulouw` and the doubleword adds and rotations are POWER8 vector instructions.
    KernelId::PowerVsx => crate::platform::caps::power::VSX.union(crate::platform::caps::power::POWER8_VECTOR),
    #[cfg(target_arch = "s390x")]
    KernelId::S390xVector => crate::platform::caps::s390x::VECTOR,
    #[cfg(target_arch = "riscv64")]
    KernelId::Riscv64V => crate::platform::caps::riscv::V,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    KernelId::WasmSimd128 => crate::platform::caps::wasm::SIMD128,
  }
}

/// Cached active kernel id. The first call to [`active_kernel`] walks
/// `ALL_KERNELS` against [`crate::platform::caps()`]; every subsequent call
/// returns the cached result directly. Mirrors the CRC64 / Blake2 / Keccak
/// dispatch pattern; saves a linear cap-set walk on every Argon2 hash.
static ACTIVE_KERNEL: OnceCache<KernelId> = OnceCache::new();

/// Select the best kernel available on the current host.
///
/// The first call detects capabilities. Later calls return
/// without re-walking `ALL_KERNELS`. The cache value is `KernelId` (Copy),
/// so the cached read is a single atomic-acquire load.
///
/// # Gate: aarch64
///
/// Production dispatch selects the portable authority. On the exact 19 MiB,
/// two-pass Argon2id workload, it was faster than the NEON kernel on Neoverse
/// V1, Neoverse V3, and Apple M1. The NEON implementation remains a diagnostic
/// differential target, but it must not re-enter production dispatch without
/// representative target-native evidence.
///
/// # Gate: x86_64
///
/// AVX-512 sits ahead of AVX2 in `ALL_KERNELS`. The dispatcher only picks
/// it when the host has both AVX-512F and AVX-512VL caps — see
/// [`required_caps`]. If `AVX-512` is unavailable, AVX2 is the fallback;
/// only when neither is present does the dispatcher fall through to the
/// portable kernel.
#[must_use]
pub fn active_kernel() -> KernelId {
  ACTIVE_KERNEL.get_or_init(|| {
    let host = caps();
    for &id in ALL_KERNELS {
      if production_dispatch_enabled(id) && host.has(required_caps(id)) {
        return id;
      }
    }
    KernelId::Portable
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn portable_has_no_required_caps() {
    assert!(required_caps(KernelId::Portable).is_empty());
  }

  #[test]
  fn all_kernels_terminate_on_portable() {
    assert_eq!(
      *ALL_KERNELS
        .last()
        .expect("Argon2 kernel table must contain the portable fallback"),
      KernelId::Portable
    );
  }

  #[test]
  fn portable_kernel_name() {
    assert_eq!(KernelId::Portable.as_str(), "portable");
  }

  #[cfg(target_arch = "aarch64")]
  #[test]
  fn aarch64_neon_kernel_name() {
    assert_eq!(KernelId::Aarch64Neon.as_str(), "aarch64-neon");
  }

  #[cfg(target_arch = "aarch64")]
  #[test]
  fn aarch64_neon_required_caps_are_neon() {
    assert_eq!(
      required_caps(KernelId::Aarch64Neon),
      crate::platform::caps::aarch64::NEON
    );
  }

  #[cfg(target_arch = "aarch64")]
  #[test]
  fn aarch64_production_dispatch_excludes_neon() {
    assert!(ALL_KERNELS.contains(&KernelId::Aarch64Neon));
    assert!(!production_dispatch_enabled(KernelId::Aarch64Neon));
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn x86_avx2_kernel_name() {
    assert_eq!(KernelId::X86Avx2.as_str(), "x86-avx2");
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn x86_avx2_required_caps_are_avx2() {
    assert_eq!(required_caps(KernelId::X86Avx2), crate::platform::caps::x86::AVX2);
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn x86_avx512_kernel_name() {
    assert_eq!(KernelId::X86Avx512.as_str(), "x86-avx512");
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn x86_avx512_required_caps_are_f_and_vl() {
    let caps = required_caps(KernelId::X86Avx512);
    assert!(caps.has(crate::platform::caps::x86::AVX512F));
    assert!(caps.has(crate::platform::caps::x86::AVX512VL));
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[test]
  fn x86_kernels_ordered_avx512_then_avx2_then_portable() {
    // The dispatcher walks ALL_KERNELS in order and picks the first whose
    // caps are present on the host. AVX-512 must precede AVX2 must precede
    // portable so the configured preference order is preserved.
    let avx512_pos = ALL_KERNELS
      .iter()
      .position(|&k| k == KernelId::X86Avx512)
      .expect("avx-512 in table");
    let avx2_pos = ALL_KERNELS
      .iter()
      .position(|&k| k == KernelId::X86Avx2)
      .expect("avx2 in table");
    let portable_pos = ALL_KERNELS
      .iter()
      .position(|&k| k == KernelId::Portable)
      .expect("portable in table");
    assert!(avx512_pos < avx2_pos);
    assert!(avx2_pos < portable_pos);
  }

  #[cfg(target_arch = "powerpc64")]
  #[test]
  fn power_vsx_kernel_name_and_caps() {
    assert_eq!(KernelId::PowerVsx.as_str(), "power-vsx");
    assert_eq!(
      required_caps(KernelId::PowerVsx),
      crate::platform::caps::power::VSX.union(crate::platform::caps::power::POWER8_VECTOR)
    );
  }

  #[cfg(target_arch = "s390x")]
  #[test]
  fn s390x_vector_kernel_name_and_caps() {
    assert_eq!(KernelId::S390xVector.as_str(), "s390x-vector");
    assert_eq!(
      required_caps(KernelId::S390xVector),
      crate::platform::caps::s390x::VECTOR
    );
  }

  #[cfg(target_arch = "riscv64")]
  #[test]
  fn riscv64_v_kernel_name_and_caps() {
    assert_eq!(KernelId::Riscv64V.as_str(), "riscv64-v");
    assert_eq!(required_caps(KernelId::Riscv64V), crate::platform::caps::riscv::V);
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  #[test]
  fn wasm_simd128_kernel_name_and_caps() {
    assert_eq!(KernelId::WasmSimd128.as_str(), "wasm-simd128");
    assert_eq!(
      required_caps(KernelId::WasmSimd128),
      crate::platform::caps::wasm::SIMD128
    );
  }

  #[test]
  fn active_kernel_is_in_all_kernels() {
    let id = active_kernel();
    assert!(ALL_KERNELS.contains(&id));
  }

  #[test]
  fn forced_kernels_match_portable() {
    // Correctness-spot-check: every kernel applied to the same input must
    // produce the same output. The full RFC 9106 Appendix A vectors run
    // in tests/argon2_vectors.rs against the active kernel; this test is
    // the per-kernel differential.
    let x: [u64; BLOCK_WORDS] = core::array::from_fn(|i| i as u64 * 0x0101_0101_0101_0101);
    let y: [u64; BLOCK_WORDS] = core::array::from_fn(|i| (i as u64).wrapping_mul(0xdead_beef_feed_face));
    let mut expected = [0u64; BLOCK_WORDS];
    kernels::compress_portable(&mut expected, &x, &y, false);

    for &id in ALL_KERNELS {
      let host = crate::platform::caps();
      if !host.has(required_caps(id)) {
        continue;
      }
      let mut got = [0u64; BLOCK_WORDS];
      // SAFETY: cap check above confirms the kernel's required_caps
      // are present on the host.
      unsafe { id.compress(&mut got, &x, &y, false) };
      assert_eq!(got, expected, "kernel {} diverged from portable", id.as_str());

      // XOR-into variant.
      let mut acc = [0xa5a5_a5a5_a5a5_a5a5u64; BLOCK_WORDS];
      let mut expected_xor = acc;
      kernels::compress_portable(&mut expected_xor, &x, &y, true);
      // SAFETY: kernel caps already validated.
      unsafe { id.compress(&mut acc, &x, &y, true) };
      assert_eq!(
        acc,
        expected_xor,
        "kernel {} xor_into diverged from portable",
        id.as_str()
      );
    }
  }
  #[test]
  #[cfg(not(feature = "portable-only"))]
  fn active_kernel_is_reported_correctly() {
    let active = active_kernel();

    cfg_select! {
      target_arch = "aarch64" => {
        assert_eq!(active, KernelId::Portable, "expected portable AArch64 dispatch");
      }
      target_arch = "x86_64" => {{
        let host = crate::platform::caps();
        let avx512_caps = required_caps(KernelId::X86Avx512);
        let avx2_caps = required_caps(KernelId::X86Avx2);

        if host.has(avx512_caps) {
          assert_eq!(active, KernelId::X86Avx512, "expected AVX-512 to win dispatch");
        } else if host.has(avx2_caps) {
          assert_eq!(active, KernelId::X86Avx2, "expected AVX2 to win dispatch");
        } else {
          assert_eq!(active, KernelId::Portable);
        }
      }}
      target_arch = "powerpc64" => {
        if crate::platform::caps().has(required_caps(KernelId::PowerVsx)) {
          assert_eq!(active, KernelId::PowerVsx, "expected POWER VSX to win dispatch");
        } else {
          assert_eq!(active, KernelId::Portable);
        }
      }
      target_arch = "s390x" => {
        if crate::platform::caps().has(required_caps(KernelId::S390xVector)) {
          assert_eq!(active, KernelId::S390xVector, "expected s390x z/Vector to win dispatch");
        } else {
          assert_eq!(active, KernelId::Portable);
        }
      }
      target_arch = "riscv64" => {
        if crate::platform::caps().has(required_caps(KernelId::Riscv64V)) {
          assert_eq!(active, KernelId::Riscv64V, "expected RVV to win dispatch");
        } else {
          assert_eq!(active, KernelId::Portable);
        }
      }
      all(target_arch = "wasm32", target_feature = "simd128") => {
        if crate::platform::caps().has(required_caps(KernelId::WasmSimd128)) {
          assert_eq!(active, KernelId::WasmSimd128, "expected wasm simd128 to win dispatch");
        } else {
          assert_eq!(active, KernelId::Portable);
        }
      }
      _ => {
        assert_eq!(active, KernelId::Portable);
      }
    }
  }
}
