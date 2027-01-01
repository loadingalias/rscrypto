//! The kernels, and the functions that each kernel provides.
//!
//! [`dispatch::kernel`](super::dispatch::kernel) selects one kernel for the CPU. It serves each input length:
//! vectors take groups of inputs, and one block takes the fastest code of the target. That code uses vector
//! rows or general registers on x86-64, assembly on Arm64, and the portable compression on each other target.

use core::mem::MaybeUninit;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use super::x86_64::one_lane;
use super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_END, CHUNK_LEN, CHUNK_START, CvBytes, DERIVE_KEY_MATERIAL, KEYED_HASH, OUT_LEN,
  PARENT, SecretBlock, SecretWords, portable, split_chunk, words8_from_le_bytes_32, words8_to_le_bytes,
};
use crate::{backend::stack, platform::Caps};

/// Whether `flags` select keyed hashing or key derivation. Both modes hold secret state.
#[inline(always)]
pub(super) const fn secret(flags: u32) -> bool {
  flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0
}

/// One implementation of BLAKE3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
  Portable,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Sse41,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx2,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx512,
  /// AVX-512, with general registers for one lane.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Zen5,
  #[cfg(target_arch = "aarch64")]
  Aarch64Neon,
  /// NEON, with SVE2 for groups of four complete chunks.
  #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
  Aarch64Sve2,
  /// Portable SIMD with the vector feature of IBM Z, POWER, or RISC-V.
  #[cfg(all(
    any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
    feature = "nightly",
    not(feature = "portable-only")
  ))]
  Vector,
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
  WasmSimd128,
}

impl Kernel {
  /// The kernels of this target, from the widest.
  pub(crate) const ALL: &[Self] = &[
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Self::X86Zen5,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Self::X86Avx512,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Self::X86Avx2,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Self::X86Sse41,
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    Self::Aarch64Sve2,
    #[cfg(target_arch = "aarch64")]
    Self::Aarch64Neon,
    #[cfg(all(
      any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
      feature = "nightly",
      not(feature = "portable-only")
    ))]
    Self::Vector,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
    Self::WasmSimd128,
    Self::Portable,
  ];

  #[inline]
  #[must_use]
  pub(crate) const fn as_str(self) -> &'static str {
    match self {
      Self::Portable => "portable",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Sse41 => "x86_64/sse4.1",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => "x86_64/avx2",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512 => "x86_64/avx512",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Zen5 => "x86_64/avx512-zen5",
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Neon => "aarch64/neon",
      #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
      Self::Aarch64Sve2 => "aarch64/sve2",
      #[cfg(all(
        any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
        feature = "nightly",
        not(feature = "portable-only")
      ))]
      Self::Vector => cfg_select! {
        target_arch = "s390x" => "s390x/vector",
        target_arch = "powerpc64" => "powerpc64/vsx",
        _ => "riscv64/v",
      },
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
      Self::WasmSimd128 => "wasm32/simd128",
    }
  }

  /// The number of inputs in one group.
  #[inline]
  #[must_use]
  pub(crate) const fn simd_degree(self) -> usize {
    match self {
      Self::Portable => 1,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => 8,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512 | Self::X86Zen5 => 16,
      #[cfg(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        all(
          any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
          feature = "nightly",
          not(feature = "portable-only")
        ),
        all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only"))
      ))]
      _ => 4,
    }
  }

  /// The CPU features that the kernel requires.
  #[must_use]
  pub(crate) const fn required_caps(self) -> Caps {
    #[cfg(target_arch = "aarch64")]
    use crate::platform::caps::aarch64;
    #[cfg(all(target_arch = "powerpc64", feature = "nightly", not(feature = "portable-only")))]
    use crate::platform::caps::power;
    #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
    use crate::platform::caps::riscv;
    #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
    use crate::platform::caps::s390x;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
    use crate::platform::caps::wasm;
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    use crate::platform::caps::x86;

    match self {
      Self::Portable => Caps::NONE,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Sse41 => x86::SSE41.union(x86::SSSE3),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => x86::AVX2.union(x86::SSE41).union(x86::SSSE3),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512 => x86::AVX512_READY
        .union(x86::BMI2)
        .union(x86::AVX2)
        .union(x86::SSE41)
        .union(x86::SSSE3),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Zen5 => Self::X86Avx512.required_caps().union(x86::AMD_ZEN5),
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Neon => aarch64::NEON,
      #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
      Self::Aarch64Sve2 => aarch64::NEON.union(aarch64::SVE2),
      #[cfg(all(
        any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
        feature = "nightly",
        not(feature = "portable-only")
      ))]
      Self::Vector => cfg_select! {
        target_arch = "s390x" => s390x::VECTOR,
        target_arch = "powerpc64" => power::VSX,
        _ => riscv::V,
      },
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
      Self::WasmSimd128 => wasm::SIMD128,
    }
  }
}

// The stack that a kernel leaves behind.
//
// A kernel does not clear its own frame. In the secret modes, a scrub follows the call. So each kernel function
// stays out of line. `just stack-frames` checks each size. A function saves ten more vector registers under the Windows
// x64 calling convention.

/// Eight-byte words that cover the code for one lane.
const LANE_SCRUB_WORDS: usize = cfg_select! {
  target_arch = "s390x" => 88,
  all(target_arch = "x86_64", any(windows, target_os = "uefi")) => 72,
  _ => 64,
};
/// Eight-byte words that cover the code for one lane of Zen 5.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const ZEN5_SCRUB_WORDS: usize = 72;
/// Eight-byte words that cover the code for groups of lanes, and the tree code between two scrubs.
const GROUP_SCRUB_WORDS: usize = cfg_select! {
  all(target_arch = "x86_64", any(windows, target_os = "uefi")) => 544,
  target_arch = "x86_64" => 512,
  any(target_arch = "aarch64", target_arch = "s390x") => 288,
  target_arch = "powerpc64" => 224,
  _ => 176,
};
/// Eight-byte words that cover a one-shot tree of up to [`SMALL_TREE`](super::SMALL_TREE) chunks, with its chaining
/// values.
const SMALL_TREE_SCRUB_WORDS: usize = cfg_select! {
  target_arch = "x86_64" => 576,
  any(target_arch = "powerpc64", target_arch = "s390x") => 360,
  _ => 288,
};

/// Runs `work`, which holds groups of lanes or tree code, below the caller's frame. When `secret` is set,
/// this then overwrites the stack that `work` used.
#[inline(always)]
pub(super) fn scrubbed<T>(kernel: Kernel, secret: bool, work: impl FnOnce() -> T) -> T {
  scrubbed_words::<GROUP_SCRUB_WORDS, T>(kernel, secret, work)
}

/// As [`scrubbed`], for `work` that holds a complete small tree.
#[inline(always)]
pub(super) fn scrubbed_small_tree<T>(kernel: Kernel, secret: bool, work: impl FnOnce() -> T) -> T {
  scrubbed_words::<SMALL_TREE_SCRUB_WORDS, T>(kernel, secret, work)
}

#[inline(always)]
fn scrubbed_words<const WORDS: usize, T>(kernel: Kernel, secret: bool, work: impl FnOnce() -> T) -> T {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if kernel.has_avx512() {
    // This scrub takes a quarter of the stores.
    let _scrub = core::mem::DropGuard::new(secret, |secret| {
      if secret {
        // SAFETY: dispatch selects these kernels only when AVX-512 is available.
        unsafe { stack::scrub_dead_stack_avx512::<WORDS>() };
      }
    });
    return stack::scrubbed::<WORDS, T>(false, work);
  }
  let _ = kernel;
  stack::scrubbed::<WORDS, T>(secret, work)
}

impl Kernel {
  /// Whether the code for one lane leaves secret words on the stack.
  ///
  /// The vector rows for AVX-512 and the assembly for AArch64 keep each secret word in registers.
  #[inline(always)]
  pub(super) fn spills(self, flags: u32) -> bool {
    let in_registers = cfg_select! {
      all(target_arch = "x86_64", target_feature = "sse2") => self == Self::X86Avx512,
      target_arch = "aarch64" => self != Self::Portable,
      _ => false,
    };
    secret(flags) && !in_registers
  }

  /// Overwrites what the code for one lane left on the stack below the caller's frame.
  #[inline(always)]
  pub(super) fn scrub_lane(self, flags: u32) {
    if !self.spills(flags) {
      return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self == Self::X86Zen5 {
      // SAFETY: dispatch selects this kernel only when AVX-512 is available.
      unsafe { stack::scrub_dead_stack_avx512::<ZEN5_SCRUB_WORDS>() };
      return;
    }
    stack::scrub_dead_stack::<LANE_SCRUB_WORDS>();
  }

  /// Whether this is one of the two kernels with AVX-512.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[inline(always)]
  pub(super) const fn has_avx512(self) -> bool {
    matches!(self, Self::X86Avx512 | Self::X86Zen5)
  }
}

// One lane.

/// The flags of the blocks of one input. The first and the last block add their own flags.
#[derive(Clone, Copy)]
pub(super) struct InputFlags {
  pub each: u32,
  pub first: u32,
  pub last: u32,
}

impl InputFlags {
  /// The flags of an input of `LEN` bytes: a chunk or a parent block.
  #[inline(always)]
  pub(super) const fn new<const LEN: usize>(each: u32) -> Self {
    Self {
      each,
      first: first_flags::<LEN>(),
      last: last_flags::<LEN>(),
    }
  }
}

/// Compresses one encoded block in place. Its bytes after `block_len` are zero.
#[inline(always)]
pub(crate) fn compress_block(
  kernel: Kernel,
  cv: &mut [u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  compress_block_unscrubbed(kernel, cv, block, counter, block_len, flags);
  kernel.scrub_lane(flags);
}

/// [`compress_block`] for a caller that scrubs the stack of this call.
///
/// The match stays in the caller, so a block has one direct call to its kernel.
#[inline(always)]
fn compress_block_unscrubbed(
  kernel: Kernel,
  cv: &mut [u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  match kernel {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when SSE4.1 is available, and `block` is complete.
    Kernel::X86Sse41 => unsafe {
      super::x86_64::compress_in_place_sse41_bytes(cv, block.as_ptr(), counter, block_len, flags);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX2 is available, and `block` is complete.
    Kernel::X86Avx2 => unsafe {
      super::x86_64::compress_in_place_avx2_bytes(cv, block.as_ptr(), counter, block_len, flags);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects these kernels only when AVX-512 is available.
    Kernel::X86Avx512 | Kernel::X86Zen5 => unsafe {
      one_lane::compress_block(kernel, cv, block, counter, block_len, flags);
    },
    #[cfg(target_arch = "aarch64")]
    kernel if kernel != Kernel::Portable => {
      super::aarch64::compress_block(cv, block, counter, block_len, flags);
    }
    _ => {
      let flags = InputFlags {
        each: flags,
        first: 0,
        last: 0,
      };
      compress_blocks_portable(cv, core::slice::from_ref(block), counter, block_len, flags);
    }
  }
}

/// Compresses complete blocks of one input into `cv`.
#[inline(always)]
pub(super) fn compress_blocks(
  kernel: Kernel,
  cv: &mut [u32; 8],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  flags: InputFlags,
) {
  compress_blocks_unscrubbed(kernel, cv, blocks, counter, flags);
  kernel.scrub_lane(flags.each);
}

/// [`compress_blocks`] for a caller that scrubs the stack of this call.
#[inline(always)]
fn compress_blocks_unscrubbed(
  kernel: Kernel,
  cv: &mut [u32; 8],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  flags: InputFlags,
) {
  match kernel {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when SSE4.1 is available.
    Kernel::X86Sse41 => unsafe { super::x86_64::compress_blocks_sse41(cv, blocks, counter, flags) },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX2 is available.
    Kernel::X86Avx2 => unsafe { super::x86_64::compress_blocks_avx2(cv, blocks, counter, flags) },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects these kernels only when AVX-512 is available.
    Kernel::X86Avx512 | Kernel::X86Zen5 => unsafe {
      let cv = cv.as_mut_ptr().cast();
      one_lane::compress_input(kernel, cv, blocks.as_flattened(), counter, flags, cv);
    },
    #[cfg(target_arch = "aarch64")]
    kernel if kernel != Kernel::Portable => {
      super::aarch64::compress_blocks(cv, blocks, counter, BLOCK_LEN_U32, flags);
    }
    _ => compress_blocks_portable(cv, blocks, counter, BLOCK_LEN_U32, flags),
  }
}

/// Compresses one input of at most one chunk into `cv`. An empty input has one empty block.
#[cfg(feature = "std")]
#[inline(always)]
pub(super) fn compress_input(kernel: Kernel, cv: &mut [u32; 8], input: &[u8], counter: u64, flags: InputFlags) {
  compress_input_unscrubbed(kernel, cv, input, counter, flags);
  kernel.scrub_lane(flags.each);
}

/// [`compress_input`] for a caller that scrubs the stack of this call.
#[inline(always)]
fn compress_input_unscrubbed(kernel: Kernel, cv: &mut [u32; 8], input: &[u8], counter: u64, flags: InputFlags) {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if kernel.has_avx512() {
    let cv = cv.as_mut_ptr().cast();
    // SAFETY: dispatch selects these kernels only when AVX-512 is available. `cv` holds one chaining value.
    unsafe { one_lane::compress_input(kernel, cv, input, counter, flags, cv) };
    return;
  }
  let (prefix, tail) = split_chunk(input);
  // Pad a short last block before the other blocks. The wide loads of a kernel wait for its narrow stores.
  // The block fills in its final place, because the move of a filled block leaves a copy.
  let mut padded;
  let last = match tail.try_into() {
    Ok(block) => block,
    Err(_) => {
      padded = SecretBlock([0; BLOCK_LEN], flags.each);
      buffer_block(kernel, &mut padded.0, tail);
      &padded.0
    }
  };
  let mut last_flags = flags.each | flags.last;
  if prefix.is_empty() {
    last_flags |= flags.first;
  } else {
    let flags = InputFlags { last: 0, ..flags };
    compress_blocks_unscrubbed(kernel, cv, prefix.as_chunks().0, counter, flags);
  }
  let last_len = u32::try_from(tail.len()).expect("a BLAKE3 block length fits in u32");
  compress_block_unscrubbed(kernel, cv, last, counter, last_len, last_flags);
}

/// Writes the chaining value of one input of at most one chunk to `out`. `key` and `out` hold words in little-endian
/// bytes. An empty input has one empty block.
#[inline(always)]
pub(super) fn hash_input(
  kernel: Kernel,
  key: &[u8; OUT_LEN],
  input: &[u8],
  counter: u64,
  flags: InputFlags,
  out: &mut [u8; OUT_LEN],
) {
  hash_input_unscrubbed(kernel, key, input, counter, flags, out);
  kernel.scrub_lane(flags.each);
}

/// [`hash_input`] for a caller that scrubs the stack of this call.
#[inline(always)]
pub(super) fn hash_input_unscrubbed(
  kernel: Kernel,
  key: &[u8; OUT_LEN],
  input: &[u8],
  counter: u64,
  flags: InputFlags,
  out: &mut [u8; OUT_LEN],
) {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if kernel.has_avx512() {
    // SAFETY: dispatch selects these kernels only when AVX-512 is available. Each array holds one chaining value.
    unsafe { one_lane::compress_input(kernel, key.as_ptr(), input, counter, flags, out.as_mut_ptr()) };
    return;
  }
  let mut cv = SecretWords(words8_from_le_bytes_32(key), flags.each);
  compress_input_unscrubbed(kernel, &mut cv.0, input, counter, flags);
  *out = words8_to_le_bytes(&cv.0);
}

/// Copies `input`, at most one block, to the start of `block`. Each byte of `block` is zero before the copy.
#[inline(always)]
pub(super) fn buffer_block(kernel: Kernel, block: &mut [u8; BLOCK_LEN], input: &[u8]) {
  let _ = kernel;
  // The copy of no bytes is a slow call on some systems.
  if input.is_empty() {
    return;
  }
  if let Ok(input) = <&[u8; BLOCK_LEN]>::try_from(input) {
    *block = *input;
    return;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if kernel.has_avx512() {
    // SAFETY: dispatch selects these kernels only when AVX-512 is available.
    unsafe { one_lane::store_padded(block, input) };
    return;
  }
  block[..input.len()].copy_from_slice(input);
}

/// Replaces `right` with the parent of `left` and `right`.
#[inline(always)]
pub(crate) fn parent_cv(kernel: Kernel, left: &[u32; 8], right: &mut [u32; 8], key: &[u32; 8], flags: u32) {
  #[cfg(any(all(target_arch = "x86_64", target_feature = "sse2"), target_arch = "aarch64"))]
  if kernel != Kernel::Portable {
    let out = right.as_mut_ptr().cast();
    // SAFETY: each array holds the 32 bytes of one chaining value. The words have the layout of the
    // little-endian bytes.
    unsafe { parent_cv_in_bytes(kernel, left.as_ptr().cast(), out, key, flags, out) };
    return;
  }
  parent_cv_portable(left, right, key, flags);
  kernel.scrub_lane(flags);
}

/// Writes the parent of `left` and `right` to `out`. All three are chaining values in little-endian bytes.
#[inline(always)]
pub(super) fn parent_cv_from_bytes(
  kernel: Kernel,
  left: &[u8; OUT_LEN],
  right: &[u8; OUT_LEN],
  key: &[u32; 8],
  flags: u32,
  out: &mut [u8; OUT_LEN],
) {
  #[cfg(any(all(target_arch = "x86_64", target_feature = "sse2"), target_arch = "aarch64"))]
  if kernel != Kernel::Portable {
    // SAFETY: each array holds the 32 bytes of one chaining value.
    unsafe { parent_cv_in_bytes(kernel, left.as_ptr(), right.as_ptr(), key, flags, out.as_mut_ptr()) };
    return;
  }
  let left = SecretWords(words8_from_le_bytes_32(left), flags);
  let mut right = SecretWords(words8_from_le_bytes_32(right), flags);
  parent_cv_portable(&left.0, &mut right.0, key, flags);
  kernel.scrub_lane(flags);
  for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(&right.0) {
    *bytes = word.to_le_bytes();
  }
}

/// Writes the parent of `left` and `right` to `out`, with a kernel other than the portable one.
///
/// # Safety
///
/// `left` and `right` are readable for 32 bytes, and `out` is writable for 32 bytes. `out` can be one of the
/// children.
#[cfg(any(all(target_arch = "x86_64", target_feature = "sse2"), target_arch = "aarch64"))]
#[inline(always)]
unsafe fn parent_cv_in_bytes(
  kernel: Kernel,
  left: *const u8,
  right: *const u8,
  key: &[u32; 8],
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: the caller provides the chaining values, and dispatch checked the CPU features of each kernel.
  unsafe {
    cfg_select! {
      target_arch = "x86_64" => match kernel {
        Kernel::X86Avx512 | Kernel::X86Zen5 => one_lane::parent_cv(kernel, left, right, key, flags, out),
        Kernel::X86Avx2 => super::x86_64::parent_cv_avx2(left, right, key, flags, out),
        _ => super::x86_64::parent_cv_sse41(left, right, key, flags, out),
      },
      _ => super::aarch64::parent_cv(left, right, key, flags, out),
    }
  }
  kernel.scrub_lane(flags);
}

/// Writes consecutive root-output blocks of one node. The first block has `counter`.
#[inline]
pub(crate) fn root_output_blocks(
  kernel: Kernel,
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  mut counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if kernel.has_avx512() {
    // SAFETY: dispatch selects these kernels only when AVX-512 is available, and the last arm has a block.
    unsafe {
      match out {
        [] => return,
        [out] => one_lane::root_output_block(kernel, cv, block, counter, block_len, flags, out),
        _ => super::x86_64::root_output_blocks_avx512(cv, block, counter, block_len, flags, out),
      }
    }
    kernel.scrub_lane(flags);
    return;
  }
  let (groups, rest) = out.split_at_mut(out.len().strict_sub(out.len() % 4));
  if !groups.is_empty() {
    let blocks = groups.len() as u64;
    scrubbed(kernel, secret(flags), || {
      root_output_groups(kernel, cv, block, counter, block_len, flags, groups);
    });
    counter = counter.wrapping_add(blocks);
  }
  if rest.is_empty() {
    return;
  }
  // The loop keeps the chaining value in registers and can spill it, so the loop also runs below the scrub.
  stack::scrubbed::<LANE_SCRUB_WORDS, _>(kernel.spills(flags), || {
    for out in rest {
      match kernel {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        // SAFETY: dispatch selects this kernel only when SSE4.1 is available.
        Kernel::X86Sse41 => unsafe {
          super::x86_64::root_output_block_sse41(cv, block, counter, block_len, flags, out);
        },
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        // SAFETY: dispatch selects this kernel only when AVX2 is available.
        Kernel::X86Avx2 => unsafe {
          super::x86_64::root_output_block_avx2(cv, block, counter, block_len, flags, out);
        },
        #[cfg(target_arch = "aarch64")]
        kernel if kernel != Kernel::Portable => {
          super::aarch64::root_output_block(cv, block, counter, block_len, flags, out);
        }
        _ => root_output_block_portable(cv, block, counter, block_len, flags, out),
      }
      counter = counter.wrapping_add(1);
    }
  });
}

/// Writes groups of four consecutive root-output blocks.
fn root_output_groups(
  kernel: Kernel,
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  match kernel {
    Kernel::Portable => {
      for (out, counter) in out.iter_mut().zip(counter..) {
        root_output_block_portable(cv, block, counter, block_len, flags, out);
      }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when SSE4.1 is available.
    Kernel::X86Sse41 => unsafe {
      super::x86_64::root_output_blocks_sse41(cv, block, counter, block_len, flags, out);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: AVX2 is available with this kernel and with AVX-512.
    _ => unsafe { super::x86_64::root_output_blocks_avx2(cv, block, counter, block_len, flags, out) },
    #[cfg(target_arch = "aarch64")]
    // SAFETY: dispatch selects each kernel only when NEON is available.
    _ => unsafe { super::aarch64::root_output_blocks(cv, block, counter, block_len, flags, out) },
    #[cfg(all(
      any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
      feature = "nightly",
      not(feature = "portable-only")
    ))]
    // SAFETY: dispatch selects this kernel only when the vector feature is available.
    Kernel::Vector => unsafe { super::vector::root_output_blocks(cv, block, counter, block_len, flags, out) },
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
    Kernel::WasmSimd128 => super::wasm32::root_output_blocks(cv, block, counter, block_len, flags, out),
  }
}

// Many inputs of one length: complete chunks with consecutive counters, or parent blocks.

/// The flag of the first block in an input of `LEN` bytes: a chunk or a parent block.
#[inline(always)]
pub(super) const fn first_flags<const LEN: usize>() -> u32 {
  if LEN == CHUNK_LEN { CHUNK_START } else { 0 }
}

/// The flag of the last block in an input of `LEN` bytes: a chunk or a parent block.
#[inline(always)]
pub(super) const fn last_flags<const LEN: usize>() -> u32 {
  if LEN == CHUNK_LEN { CHUNK_END } else { 0 }
}

/// The counter after `inputs` inputs of `LEN` bytes. Chunks count up, and each parent has counter zero.
#[inline(always)]
pub(super) const fn counter_after<const LEN: usize>(counter: u64, inputs: usize) -> u64 {
  if LEN == CHUNK_LEN {
    counter.wrapping_add(inputs as u64)
  } else {
    counter
  }
}

/// Writes the chaining value of each input to `out`, in little-endian bytes.
///
/// The inputs are complete chunks, and the first has `counter`. Or they are parent blocks: `flags` holds
/// `PARENT`, and `counter` is zero.
///
/// The caller runs in [`scrubbed`].
///
/// # Safety
///
/// The CPU supports `kernel`. `out` is writable for one chaining value per input and overlaps neither inputs nor key.
#[inline(never)]
pub(crate) unsafe fn hash_many<const LEN: usize>(
  kernel: Kernel,
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  const { assert!(LEN == CHUNK_LEN || LEN == BLOCK_LEN) }
  // SAFETY: each kernel has the contract of this function.
  unsafe {
    match kernel {
      Kernel::Portable => hash_many_portable(inputs, key, counter, flags, out),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Sse41 => super::x86_64::hash_many_sse41(inputs, key, counter, flags, out),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Avx2 => super::x86_64::hash_many_avx2(inputs, key, counter, flags, out),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Avx512 | Kernel::X86Zen5 => {
        super::x86_64::hash_many_avx512(kernel, inputs, key, counter, flags, out);
      }
      #[cfg(target_arch = "aarch64")]
      Kernel::Aarch64Neon => super::aarch64::hash_many(inputs, key, counter, flags, out),
      #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
      Kernel::Aarch64Sve2 => super::aarch64::hash_many_sve2(inputs, key, counter, flags, out),
      #[cfg(all(
        any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
        feature = "nightly",
        not(feature = "portable-only")
      ))]
      Kernel::Vector => super::vector::hash_many(inputs, key, counter, flags, out),
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
      Kernel::WasmSimd128 => super::wasm32::hash_many(inputs, key, counter, flags, out),
    }
  }
}

/// Computes the parent of each pair of adjacent children.
#[inline]
pub(crate) fn parent_cvs_from_words(
  kernel: Kernel,
  children: &[[u32; 8]],
  key: &[u32; 8],
  flags: u32,
  out: &mut [[u32; 8]],
) {
  assert_eq!(children.len(), out.len().strict_mul(2));
  cfg_select! {
    target_endian = "little" => {
      // The words have the layout of the little-endian bytes that the kernels read and write.
      let parents = children.as_flattened().as_chunks::<16>().0;
      // SAFETY: `[u32; 16]` and `[u8; BLOCK_LEN]` have the same size, and each bit pattern is valid for bytes.
      // `out` is a separate borrow with one chaining value for each parent, and dispatch checked the CPU features.
      unsafe {
        let parents = core::slice::from_raw_parts(parents.as_ptr().cast::<[u8; BLOCK_LEN]>(), parents.len());
        hash_many(kernel, parents, key, 0, PARENT | flags, out.as_mut_ptr().cast());
      }
    }
    _ => {
      for ([left, right], out) in children.as_chunks::<2>().0.iter().zip(out) {
        *out = *right;
        parent_cv(kernel, left, out, key, flags);
      }
    }
  }
}

/// Writes the parent of each pair of adjacent `nodes`, and then an odd last node, to the first slots of `out`.
/// Returns these slots.
///
/// The caller runs in [`scrubbed`].
#[inline]
pub(super) fn parent_level<'a>(
  kernel: Kernel,
  nodes: &[CvBytes],
  key: &[u32; 8],
  flags: u32,
  out: &'a mut [MaybeUninit<CvBytes>],
) -> &'a mut [CvBytes] {
  const { assert!(BLOCK_LEN == 2 * OUT_LEN) }
  let (blocks, odd) = nodes.as_flattened().as_chunks::<BLOCK_LEN>();
  let out = &mut out[..nodes.len().div_ceil(2)];
  if let Some(odd) = odd.first_chunk::<OUT_LEN>() {
    out[blocks.len()].write(*odd);
  }
  // SAFETY: dispatch checked the CPU features. Each block initializes one disjoint output slot.
  // The only possible remainder is one chaining value, copied above.
  unsafe {
    hash_many(kernel, blocks, key, 0, PARENT | flags, out.as_mut_ptr().cast());
    out.assume_init_mut()
  }
}

// Portable code. Each function that holds message or state words stays out of line, so that a scrub covers its
// frame.

/// Compresses one decoded block in place.
#[inline(never)]
pub(super) const fn compress_in_place_portable(
  cv: &mut [u32; 8],
  words: &[u32; 16],
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  *cv = portable::compress_cv(cv, words, counter, block_len, flags);
}

/// A kernel for the blocks of one input. The last block holds the given number of input bytes.
pub(super) type CompressBlocks = fn(&mut [u32; 8], &[[u8; BLOCK_LEN]], u64, u32, InputFlags);

/// Compresses the blocks of one input into `cv`. The last block holds `last_len` bytes of the input.
#[inline(never)]
pub(super) fn compress_blocks_portable(
  cv: &mut [u32; 8],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  last_len: u32,
  flags: InputFlags,
) {
  let mut block_len = BLOCK_LEN_U32;
  let mut block_flags = flags.each | flags.first;
  for (index, block) in blocks.iter().enumerate() {
    if index.strict_add(1) == blocks.len() {
      block_len = last_len;
      block_flags |= flags.last;
    }
    *cv = portable::compress_cv(cv, &portable::block_words(block), counter, block_len, block_flags);
    block_flags = flags.each;
  }
}

/// Replaces `right` with the parent of `left` and `right`.
#[inline(never)]
fn parent_cv_portable(left: &[u32; 8], right: &mut [u32; 8], key: &[u32; 8], flags: u32) {
  let mut words = [0; 16];
  words[..8].copy_from_slice(left);
  words[8..].copy_from_slice(right);
  *right = *key;
  compress_in_place_portable(right, &words, 0, BLOCK_LEN_U32, PARENT | flags);
}

/// Hashes the inputs one by one with a kernel for one lane.
///
/// # Safety
///
/// `out` is writable for one chaining value for each input, and it does not overlap an input.
#[inline(always)]
pub(super) unsafe fn hash_each<const LEN: usize>(
  one_lane: CompressBlocks,
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  for input in inputs {
    let mut cv = *key;
    let blocks = input.as_chunks().0;
    one_lane(&mut cv, blocks, counter, BLOCK_LEN_U32, InputFlags::new::<LEN>(flags));
    counter = counter_after::<LEN>(counter, 1);
    // SAFETY: the caller provides one writable chaining value for each input.
    unsafe {
      out.cast::<[u8; OUT_LEN]>().write(words8_to_le_bytes(&cv));
      out = out.add(OUT_LEN);
    }
  }
}

/// Hashes the inputs one by one.
///
/// # Safety
///
/// `out` is writable for one chaining value for each input, and it does not overlap an input.
unsafe fn hash_many_portable<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: the caller has the contract of `hash_each`.
  unsafe { hash_each(compress_blocks_portable, inputs, key, counter, flags, out) }
}

/// Writes one root-output block of one node.
#[inline(never)]
fn root_output_block_portable(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; BLOCK_LEN],
) {
  let words = portable::compress(cv, block, counter, block_len, flags);
  for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
    *bytes = word.to_le_bytes();
  }
}
