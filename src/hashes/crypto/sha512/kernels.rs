use super::Sha512;
#[cfg(feature = "hmac")]
use crate::backend::stack::scrub_dead_stack;
use crate::hashes::crypto::{Compress, WithCompress};
use crate::platform::Caps;
#[cfg(target_arch = "aarch64")]
use crate::platform::caps::aarch64;
#[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
use crate::platform::caps::riscv;
#[cfg(target_arch = "s390x")]
use crate::platform::caps::s390x;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::platform::caps::wasm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::platform::caps::x86;

/// Compression through the selected kernel.
///
/// [`Self::with`] reaches each kernel through a direct call, so no code
/// pointer is stored or called, and a static stack review bounds every path.
impl Sha512KernelId {
  /// Run `op` with the selected kernel.
  ///
  /// Each kernel gets its own copy of `op`, so each compression in `op` is
  /// one direct call.
  #[inline(always)]
  pub(crate) fn with<O: WithCompress<[u64; 8]>>(self, op: O) -> O::Output {
    match self {
      Self::Portable => op.run(Sha512::compress_blocks_portable),
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Sha512 => op.run(compress_blocks_aarch64_sha512),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Sha512 => op.run(compress_blocks_x86_sha512),
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      Self::Riscv64Zknh => op.run(compress_blocks_riscv_zknh),
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Self::WasmSimd128 => op.run(compress_blocks_wasm_simd128),
      #[cfg(target_arch = "s390x")]
      Self::S390xKimd => op.run(compress_blocks_s390x_kimd),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => op.run(compress_blocks_x86_avx2),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512vl => op.run(compress_blocks_x86_avx512vl),
    }
  }

  /// Compress the whole blocks of `blocks` into `state`.
  #[inline(always)]
  pub(crate) fn call(self, state: &mut [u64; 8], blocks: &[u8]) {
    self.with(Compress(state, blocks));
  }

  /// Overwrite what this kernel left on the stack below the caller's frame.
  ///
  /// The SHA-512 instructions keep every word in registers, so their kernels leave nothing. The Windows x64
  /// calling convention is the exception: there the kernel saves ten vector registers of its caller.
  #[inline(always)]
  #[cfg(feature = "hmac")]
  pub(crate) fn scrub(self) {
    match self {
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Sha512 => {}
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Sha512 => {
        #[cfg(any(windows, target_os = "uefi"))]
        scrub_dead_stack::<X86_SHA512_SCRUB_WORDS>();
      }
      #[cfg(target_arch = "s390x")]
      Self::S390xKimd => {}
      _ => scrub_dead_stack::<STACK_SCRUB_WORDS>(),
    }
  }
}

/// Eight-byte stack words that a software kernel and the hasher operation above it can use. The x86-64
/// vector kernels use the most, for the message schedule of two blocks.
#[cfg(feature = "hmac")]
const STACK_SCRUB_WORDS: usize = cfg_select! {
  all(target_arch = "x86_64", any(windows, target_os = "uefi")) => 152,
  target_pointer_width = "32" => 176,
  _ => 136,
};
/// The same for the kernel that uses the SHA-512 instructions under the Windows x64 calling convention.
#[cfg(all(
  feature = "hmac",
  target_arch = "x86_64",
  target_feature = "sse2",
  any(windows, target_os = "uefi")
))]
const X86_SHA512_SCRUB_WORDS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub(crate) enum Sha512KernelId {
  Portable = 0,
  #[cfg(target_arch = "aarch64")]
  Aarch64Sha512 = 1,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Sha512 = 2,
  #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
  Riscv64Zknh = 3,
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  WasmSimd128 = 4,
  #[cfg(target_arch = "s390x")]
  S390xKimd = 7,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx2 = 11,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx512vl = 12,
}

impl Sha512KernelId {
  #[inline]
  #[must_use]
  pub(crate) const fn as_str(self) -> &'static str {
    match self {
      Self::Portable => "portable",
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Sha512 => "aarch64-sha512",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Sha512 => "x86-sha512",
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      Self::Riscv64Zknh => "riscv/zknh",
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Self::WasmSimd128 => "wasm/simd128",
      #[cfg(target_arch = "s390x")]
      Self::S390xKimd => "s390x/kimd",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => "x86-avx2",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512vl => "x86-avx512vl",
    }
  }
}

// Safe wrappers — dispatch validates caps before calling. Each wrapper is
// one out-of-line function, so no caller gets its own copy of a kernel.

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn compress_blocks_aarch64_sha512(state: &mut [u64; 8], blocks: &[u8]) {
  // SAFETY: Dispatch-gated AArch64 SHA-512 compression because:
  // 1. `required_caps(Aarch64Sha512)` is `aarch64::SHA512`.
  // 2. `dispatch_policy::select_runtime_kernel` selects this kernel only when that cap is present.
  // 3. All callers pass a byte slice containing whole 128-byte SHA-512 blocks.
  unsafe { super::aarch64::compress_blocks_aarch64_sha512(state, blocks) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(never)]
fn compress_blocks_x86_sha512(state: &mut [u64; 8], blocks: &[u8]) {
  // SAFETY: Only called when dispatch has verified `x86::SHA512` is available.
  unsafe { super::x86_64::compress_blocks_sha512_ni(state, blocks) }
}

#[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
#[inline(never)]
fn compress_blocks_riscv_zknh(state: &mut [u64; 8], blocks: &[u8]) {
  // SAFETY: Only called when dispatch has verified `riscv::ZKNH` is available.
  unsafe { super::riscv64::compress_blocks_zknh(state, blocks) }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
fn compress_blocks_wasm_simd128(state: &mut [u64; 8], blocks: &[u8]) {
  // SAFETY: Only called when dispatch has verified `wasm::SIMD128` is available.
  unsafe { super::wasm::compress_blocks_wasm_simd(state, blocks) }
}

#[cfg(target_arch = "s390x")]
#[inline(never)]
fn compress_blocks_s390x_kimd(state: &mut [u64; 8], blocks: &[u8]) {
  // SAFETY: Only called when dispatch has verified `s390x::MSA` is available.
  unsafe { super::s390x::compress_blocks_kimd(state, blocks) }
}

// The two vector kernels are out-of-line assembly, so their wrappers can be inline.

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn compress_blocks_x86_avx2(state: &mut [u64; 8], blocks: &[u8]) {
  // SAFETY: Only called when dispatch has verified `required_caps(X86Avx2)`.
  unsafe { super::x86_64_vector::compress_blocks_avx2(state, blocks) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn compress_blocks_x86_avx512vl(state: &mut [u64; 8], blocks: &[u8]) {
  // SAFETY: Only called when dispatch has verified `required_caps(X86Avx512vl)`.
  unsafe { super::x86_64_vector::compress_blocks_avx512vl(state, blocks) }
}

#[inline]
#[must_use]
pub(crate) const fn required_caps(id: Sha512KernelId) -> Caps {
  match id {
    Sha512KernelId::Portable => Caps::NONE,
    #[cfg(target_arch = "aarch64")]
    Sha512KernelId::Aarch64Sha512 => aarch64::SHA512,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Sha512KernelId::X86Sha512 => x86::SHA512.union(x86::AVX2),
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    Sha512KernelId::Riscv64Zknh => riscv::ZKNH,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Sha512KernelId::WasmSimd128 => wasm::SIMD128,
    #[cfg(target_arch = "s390x")]
    Sha512KernelId::S390xKimd => s390x::MSA,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Sha512KernelId::X86Avx2 => x86::AVX2.union(x86::BMI1).union(x86::BMI2),
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Sha512KernelId::X86Avx512vl => x86::AVX512F.union(x86::AVX512VL).union(x86::BMI1).union(x86::BMI2),
  }
}
