//! The kernels, and the functions that each kernel provides.
//!
//! [`dispatch::kernel`](super::dispatch::kernel) selects one kernel for the CPU. It serves each input length:
//! vectors take groups of inputs, and one block takes the fastest code of the target. That code uses row
//! vectors on x86-64, and it is the portable compression on each other target.

use super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_END, CHUNK_LEN, CHUNK_START, DERIVE_KEY_MATERIAL, KEYED_HASH, OUT_LEN, PARENT,
  portable,
};
use crate::{platform::Caps, traits::ct};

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
  #[cfg(target_arch = "aarch64")]
  Aarch64Neon,
  /// Portable SIMD with the vector feature of IBM Z, POWER, or RISC-V.
  #[cfg(all(
    any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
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
    Self::X86Avx512,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Self::X86Avx2,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Self::X86Sse41,
    #[cfg(target_arch = "aarch64")]
    Self::Aarch64Neon,
    #[cfg(all(
      any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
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
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Neon => "aarch64/neon",
      #[cfg(all(
        any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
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
      Self::X86Avx512 => 16,
      #[cfg(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        all(
          any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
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
    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    use crate::platform::caps::power;
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    use crate::platform::caps::riscv;
    #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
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
      Self::X86Avx512 => x86::AVX512F
        .union(x86::AVX512VL)
        .union(x86::AVX512DQ)
        .union(x86::AVX2)
        .union(x86::SSE41)
        .union(x86::SSSE3),
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Neon => aarch64::NEON,
      #[cfg(all(
        any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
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

// One block.

/// Compresses one encoded block in place.
///
/// The match stays in the caller, so a block has one direct call to its kernel.
#[inline(always)]
pub(crate) fn compress_block(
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
    // SAFETY: dispatch selects this kernel only when AVX-512 is available, and `block` is complete.
    Kernel::X86Avx512 => unsafe {
      cfg_select! {
        any(target_os = "linux", target_os = "macos", target_os = "windows") => {
          super::x86_64::asm::compress_in_place_avx512(cv, block.as_ptr(), counter, block_len, flags);
        }
        _ => super::x86_64::compress_in_place_avx512_bytes(cv, block.as_ptr(), counter, block_len, flags),
      }
    },
    _ => compress_block_portable(cv, block, counter, block_len, flags),
  }
}

/// Replaces `right` with the parent of `left` and `right`.
#[inline(always)]
pub(crate) fn parent_cv(kernel: Kernel, left: &[u32; 8], right: &mut [u32; 8], key: &[u32; 8], flags: u32) {
  match kernel {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when SSE4.1 is available.
    Kernel::X86Sse41 => unsafe { super::x86_64::parent_cv_sse41(left, right, key, flags) },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX2 is available.
    Kernel::X86Avx2 => unsafe { super::x86_64::parent_cv_avx2(left, right, key, flags) },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX-512 is available.
    Kernel::X86Avx512 => unsafe { super::x86_64::parent_cv_avx512(left, right, key, flags) },
    _ => {
      let mut words = [0u32; 16];
      words[..8].copy_from_slice(left);
      words[8..].copy_from_slice(right);
      *right = *key;
      compress_in_place_portable(right, &words, 0, BLOCK_LEN_U32, PARENT | flags);
      if secret(flags) {
        ct::zeroize_words(&mut words);
      }
    }
  }
}

/// Compresses the next complete blocks of one chunk.
#[inline(always)]
pub(crate) fn chunk_compress_blocks(
  kernel: Kernel,
  cv: &mut [u32; 8],
  counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  match kernel {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when SSE4.1 is available.
    Kernel::X86Sse41 => unsafe {
      super::x86_64::chunk_compress_blocks_sse41(cv, counter, flags, blocks_compressed, blocks);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX2 is available.
    Kernel::X86Avx2 => unsafe {
      super::x86_64::chunk_compress_blocks_avx2(cv, counter, flags, blocks_compressed, blocks);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX-512 is available.
    Kernel::X86Avx512 => unsafe {
      super::x86_64::chunk_compress_blocks_avx512(cv, counter, flags, blocks_compressed, blocks);
    },
    _ => chunk_compress_blocks_portable(cv, counter, flags, blocks_compressed, blocks),
  }
}

/// Writes consecutive root-output blocks of one node. The first block has `counter`.
#[inline]
pub(crate) fn root_output_blocks(
  kernel: Kernel,
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  if out.is_empty() {
    return;
  }
  match kernel {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when SSE4.1 is available.
    Kernel::X86Sse41 => unsafe {
      super::x86_64::root_output_blocks_sse41(cv, block, counter, block_len, flags, out);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX2 is available.
    Kernel::X86Avx2 => unsafe {
      super::x86_64::root_output_blocks_avx2(cv, block, counter, block_len, flags, out);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX-512 is available, and `out` holds a block.
    Kernel::X86Avx512 => unsafe {
      super::x86_64::root_output_blocks_avx512(cv, block, counter, block_len, flags, out);
    },
    #[cfg(target_arch = "aarch64")]
    // SAFETY: dispatch selects this kernel only when NEON is available.
    Kernel::Aarch64Neon => unsafe {
      super::aarch64::root_output_blocks(cv, block, counter, block_len, flags, out);
    },
    #[cfg(all(
      any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
      not(feature = "portable-only")
    ))]
    // SAFETY: dispatch selects this kernel only when the vector feature of the target is available.
    Kernel::Vector => unsafe {
      super::vector::root_output_blocks(cv, block, counter, block_len, flags, out);
    },
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
    Kernel::WasmSimd128 => super::wasm32::root_output_blocks(cv, block, counter, block_len, flags, out),
    Kernel::Portable => root_output_blocks_portable(cv, block, counter, block_len, flags, out),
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
/// # Safety
///
/// The CPU supports `kernel`. `out` is writable for one chaining value for each input, and it does not
/// overlap an input.
#[inline]
pub(crate) unsafe fn hash_many<const LEN: usize>(
  kernel: Kernel,
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: each kernel has the contract of this function.
  unsafe {
    match kernel {
      Kernel::Portable => hash_many_portable(inputs, key, counter, flags, out),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Sse41 => super::x86_64::hash_many_sse41(inputs, key, counter, flags, out),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Avx2 => super::x86_64::hash_many_avx2(inputs, key, counter, flags, out),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Avx512 => super::x86_64::hash_many_avx512(inputs, key, counter, flags, out),
      #[cfg(target_arch = "aarch64")]
      Kernel::Aarch64Neon => super::aarch64::hash_many(inputs, key, counter, flags, out),
      #[cfg(all(
        any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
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

/// Computes the parent of each pair of adjacent children in little-endian bytes.
#[inline]
pub(crate) fn parent_cvs_from_bytes(
  kernel: Kernel,
  children: &[[u8; OUT_LEN]],
  key: &[u32; 8],
  flags: u32,
  out: &mut [[u8; OUT_LEN]],
) {
  assert_eq!(children.len(), out.len().strict_mul(2));
  let parents = children.as_flattened().as_chunks::<BLOCK_LEN>().0;
  // SAFETY: `out` is a separate borrow with one chaining value for each parent, and dispatch checked the CPU
  // features.
  unsafe { hash_many(kernel, parents, key, 0, PARENT | flags, out.as_mut_ptr().cast()) }
}

// Portable code.

/// Compresses one decoded block in place.
// Keep the unrolled rounds out of tiny one-shot callers.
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

#[inline]
fn compress_block_portable(cv: &mut [u32; 8], block: &[u8; BLOCK_LEN], counter: u64, block_len: u32, flags: u32) {
  let mut words = portable::block_words(block);
  compress_in_place_portable(cv, &words, counter, block_len, flags);
  if secret(flags) {
    ct::zeroize_words(&mut words);
  }
}

/// Compresses complete blocks of one input. `first` and `last` are the added flags of the first and the
/// last block. `SECRET` clears the message words after the last block.
// Keep one copy of the rounds in the loop of each mode. A call per block spills the message and CV on Arm.
#[inline(never)]
fn compress_blocks_portable<const SECRET: bool>(
  cv: &mut [u32; 8],
  counter: u64,
  flags: u32,
  first: u32,
  last: u32,
  blocks: &[[u8; BLOCK_LEN]],
) {
  let mut words = [0u32; 16];
  let mut block_flags = flags | first;
  for (index, block) in blocks.iter().enumerate() {
    if index.strict_add(1) == blocks.len() {
      block_flags |= last;
    }
    words = portable::block_words(block);
    *cv = portable::compress_cv(cv, &words, counter, BLOCK_LEN_U32, block_flags);
    block_flags = flags;
  }
  if SECRET {
    ct::zeroize_words(&mut words);
  }
}

fn chunk_compress_blocks_portable(
  cv: &mut [u32; 8],
  counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  let (blocks, remainder) = blocks.as_chunks::<BLOCK_LEN>();
  debug_assert!(remainder.is_empty());

  let first = if *blocks_compressed == 0 { CHUNK_START } else { 0 };
  let count = u8::try_from(blocks.len()).expect("a BLAKE3 chunk holds at most 16 blocks");
  *blocks_compressed = blocks_compressed.strict_add(count);
  if secret(flags) {
    compress_blocks_portable::<true>(cv, counter, flags, first, 0, blocks);
  } else {
    compress_blocks_portable::<false>(cv, counter, flags, first, 0, blocks);
  }
}

/// Hashes the inputs one by one.
///
/// # Safety
///
/// `out` is writable for one chaining value for each input, and it does not overlap an input.
pub(super) unsafe fn hash_many_portable<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  let compress_blocks = if secret(flags) {
    compress_blocks_portable::<true>
  } else {
    compress_blocks_portable::<false>
  };
  let mut cv = [0u32; 8];
  for input in inputs {
    cv = *key;
    let (first, last) = (first_flags::<LEN>(), last_flags::<LEN>());
    compress_blocks(&mut cv, counter, flags, first, last, input.as_chunks().0);
    counter = counter_after::<LEN>(counter, 1);
    for word in &mut cv {
      *word = word.to_le();
    }
    // SAFETY: the caller provides one writable chaining value for each input.
    unsafe {
      core::ptr::copy_nonoverlapping(cv.as_ptr().cast(), out, OUT_LEN);
      out = out.add(OUT_LEN);
    }
  }
  if secret(flags) {
    ct::zeroize_words(&mut cv);
  }
}

/// Writes consecutive root-output blocks of one node with the portable compression.
pub(super) fn root_output_blocks_portable(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  mut counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  let mut block_words = portable::block_words(block);
  for out in out {
    let mut words = portable::compress_words(cv, &block_words, counter, block_len, flags);
    for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
      *bytes = word.to_le_bytes();
    }
    if secret(flags) {
      ct::zeroize_words(&mut words);
    }
    counter = counter.wrapping_add(1);
  }
  if secret(flags) {
    ct::zeroize_words(&mut block_words);
  }
}
