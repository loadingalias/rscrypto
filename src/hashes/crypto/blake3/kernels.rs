use super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_END, CHUNK_LEN, CHUNK_START, DERIVE_KEY_MATERIAL, KEYED_HASH, OUT_LEN, PARENT,
  portable,
};
#[cfg(any(
  test,
  all(target_arch = "x86_64", target_feature = "sse2"),
  target_arch = "aarch64",
  all(target_arch = "s390x", not(feature = "portable-only")),
  all(target_arch = "powerpc64", not(feature = "portable-only")),
  all(target_arch = "riscv64", not(feature = "portable-only")),
  all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only"))
))]
use crate::platform::Caps;
#[cfg(target_arch = "aarch64")]
use crate::platform::caps::aarch64;
#[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
use crate::platform::caps::power;
#[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
use crate::platform::caps::riscv;
#[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
use crate::platform::caps::s390x;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::platform::caps::x86;
use crate::traits::ct;

/// Whether `flags` select keyed hashing or key derivation. Both modes hold secret state.
#[inline(always)]
pub(super) const fn secret(flags: u32) -> bool {
  flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0
}

// Kernel function types

/// Multi-chunk hashing for contiguous input (hot path for large inputs).
///
/// Hashes `num_chunks` contiguous `CHUNK_LEN`-byte chunks from `input`, writing
/// `OUT_LEN * num_chunks` bytes to `out`.
///
/// # Safety
///
/// - `input` must point to at least `CHUNK_LEN * num_chunks` readable bytes.
/// - `out` must point to at least `OUT_LEN * num_chunks` writable bytes.
/// - The input and output ranges must not overlap.
pub(crate) type HashManyContiguousFn =
  unsafe fn(input: *const u8, num_chunks: usize, key: &[u32; 8], counter: u64, flags: u32, out: *mut u8);

/// Compress one or more full 64-byte blocks into a chaining value.
pub(crate) type ChunkCompressBlocksFn = fn(&mut [u32; 8], u64, u32, &mut u8, &[u8]);

// Kernel struct

#[derive(Clone, Copy)]
pub(crate) struct Kernel {
  pub(crate) id: Blake3KernelId,
  /// Compress full blocks (used by tiny/oneshot paths to avoid per-call id dispatch).
  pub(crate) chunk_compress_blocks: ChunkCompressBlocksFn,
  /// Hash many contiguous full chunks (for throughput, no pointer chasing).
  pub(crate) hash_many_contiguous: HashManyContiguousFn,
}

// Kernel IDs

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub(crate) enum Blake3KernelId {
  Portable = 0,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Sse41 = 2,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx2 = 3,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx512 = 4,
  #[cfg(target_arch = "aarch64")]
  Aarch64Neon = 5,
  #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
  S390xVector = 6,
  #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
  PowerVsx = 7,
  #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
  RiscvV = 8,
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
  WasmSimd128 = 9,
}

impl Blake3KernelId {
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
      #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
      Self::S390xVector => "s390x/vector",
      #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
      Self::PowerVsx => "powerpc64/vsx",
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      Self::RiscvV => "riscv64/v",
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
      Self::WasmSimd128 => "wasm32/simd128",
    }
  }

  /// Returns the SIMD degree for this kernel.
  #[inline]
  #[must_use]
  pub(crate) const fn simd_degree(self) -> usize {
    match self {
      Self::Portable => 1,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Sse41 => 4,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => 8,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512 => 16,
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Neon => 4, // NEON processes 4 lanes
      #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
      Self::S390xVector => 4,
      #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
      Self::PowerVsx => 4,
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      Self::RiscvV => 4,
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
      Self::WasmSimd128 => 4,
    }
  }
}

#[must_use]
pub(crate) fn kernel(id: Blake3KernelId) -> Kernel {
  match id {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
    Blake3KernelId::WasmSimd128 => Kernel {
      id,
      chunk_compress_blocks: chunk_compress_blocks_portable,
      hash_many_contiguous: super::wasm32::hash_many_contiguous,
    },
    Blake3KernelId::Portable => Kernel {
      id,
      chunk_compress_blocks: chunk_compress_blocks_portable,
      hash_many_contiguous: hash_many_contiguous_portable,
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Sse41 => Kernel {
      id,
      chunk_compress_blocks: chunk_compress_blocks_sse41_wrapper,
      hash_many_contiguous: hash_many_contiguous_sse41_wrapper,
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx2 => Kernel {
      id,
      // AVX2 accelerates multi-chunk hashing, and we also use an AVX2-enabled
      // per-block compressor to avoid AVX<->SSE transition penalties in mixed
      // streaming workloads.
      chunk_compress_blocks: chunk_compress_blocks_avx2_wrapper,
      hash_many_contiguous: hash_many_contiguous_avx2_wrapper,
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx512 => Kernel {
      id,
      // AVX-512 accelerates contiguous multi-chunk hashing; per-block compression
      // uses an AVX-512-enabled per-block entrypoint to avoid transition
      // penalties in mixed workloads.
      chunk_compress_blocks: chunk_compress_blocks_avx512_wrapper,
      hash_many_contiguous: hash_many_contiguous_avx512_wrapper,
    },
    #[cfg(target_arch = "aarch64")]
    Blake3KernelId::Aarch64Neon => Kernel {
      id,
      chunk_compress_blocks: chunk_compress_blocks_neon_wrapper,
      hash_many_contiguous: hash_many_contiguous_neon_wrapper,
    },
    #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
    Blake3KernelId::S390xVector => Kernel {
      id,
      chunk_compress_blocks: chunk_compress_blocks_portable,
      hash_many_contiguous: super::vector::hash_many_contiguous,
    },
    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    Blake3KernelId::PowerVsx => Kernel {
      id,
      chunk_compress_blocks: chunk_compress_blocks_portable,
      hash_many_contiguous: super::vector::hash_many_contiguous,
    },
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    Blake3KernelId::RiscvV => Kernel {
      id,
      chunk_compress_blocks: chunk_compress_blocks_portable,
      hash_many_contiguous: super::vector::hash_many_contiguous,
    },
  }
}

#[inline(always)]
pub(crate) fn chunk_compress_blocks_inline(
  id: Blake3KernelId,
  chaining_value: &mut [u32; 8],
  chunk_counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  match id {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Sse41 => {
      chunk_compress_blocks_sse41_wrapper(chaining_value, chunk_counter, flags, blocks_compressed, blocks)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx2 => {
      chunk_compress_blocks_avx2_wrapper(chaining_value, chunk_counter, flags, blocks_compressed, blocks)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx512 => {
      chunk_compress_blocks_avx512_wrapper(chaining_value, chunk_counter, flags, blocks_compressed, blocks)
    }
    #[cfg(target_arch = "aarch64")]
    Blake3KernelId::Aarch64Neon => {
      chunk_compress_blocks_neon_wrapper(chaining_value, chunk_counter, flags, blocks_compressed, blocks)
    }
    // The other kernels have vector code only for several inputs.
    _ => chunk_compress_blocks_portable(chaining_value, chunk_counter, flags, blocks_compressed, blocks),
  }
}

/// Compresses one encoded block in place.
///
/// The match stays in the caller, so a block has one direct call to its kernel.
#[inline(always)]
pub(crate) fn compress_block_inline(
  id: Blake3KernelId,
  cv: &mut [u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  match id {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when SSE4.1 is available, and `block` is complete.
    Blake3KernelId::X86Sse41 => unsafe {
      super::x86_64::compress_in_place_sse41_bytes(cv, block.as_ptr(), counter, block_len, flags);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX2 is available, and `block` is complete.
    Blake3KernelId::X86Avx2 => unsafe {
      super::x86_64::compress_in_place_avx2_bytes(cv, block.as_ptr(), counter, block_len, flags);
    },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX-512 is available, and `block` is complete.
    Blake3KernelId::X86Avx512 => unsafe {
      cfg_select! {
        any(target_os = "linux", target_os = "macos", target_os = "windows") => {
          super::x86_64::asm::compress_in_place_avx512(cv, block.as_ptr(), counter, block_len, flags);
        }
        _ => super::x86_64::compress_in_place_avx512_bytes(cv, block.as_ptr(), counter, block_len, flags),
      }
    },
    #[cfg(target_arch = "aarch64")]
    // SAFETY: dispatch selects this kernel only when NEON is available, and `block` is complete.
    Blake3KernelId::Aarch64Neon => unsafe {
      super::aarch64::compress_in_place_neon(cv, block.as_ptr(), counter, block_len, flags);
    },
    #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
    // SAFETY: dispatch selects this kernel only when the vector facility is available.
    Blake3KernelId::S390xVector => unsafe {
      super::vector::compress_in_place(cv, block, counter, block_len, flags);
    },
    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    // SAFETY: dispatch selects this kernel only when VSX is available.
    Blake3KernelId::PowerVsx => unsafe {
      super::vector::compress_in_place(cv, block, counter, block_len, flags);
    },
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    // SAFETY: dispatch selects this kernel only when the V extension is available.
    Blake3KernelId::RiscvV => unsafe {
      super::vector::compress_in_place(cv, block, counter, block_len, flags);
    },
    // The other kernels have vector code only for several inputs.
    _ => compress_block_portable(cv, block, counter, block_len, flags),
  }
}

#[inline(always)]
/// Dispatches contiguous full chunks through a selected kernel.
///
/// # Safety
///
/// `input` must reference `num_chunks * CHUNK_LEN` readable bytes, `out` must
/// reference `num_chunks * OUT_LEN` writable bytes, and the CPU must support
/// every target feature required by `id`.
pub(crate) unsafe fn hash_many_contiguous_inline(
  id: Blake3KernelId,
  input: *const u8,
  num_chunks: usize,
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  match id {
    Blake3KernelId::Portable => {
      // SAFETY: caller upholds the contiguous-input and output-buffer contract.
      unsafe { hash_many_contiguous_portable(input, num_chunks, key, counter, flags, out) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
    Blake3KernelId::WasmSimd128 => {
      // SAFETY: caller supplies disjoint readable chunks and writable CVs.
      unsafe { super::wasm32::hash_many_contiguous(input, num_chunks, key, counter, flags, out) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Sse41 => {
      // SAFETY: caller upholds the contiguous-input and output-buffer contract.
      unsafe { hash_many_contiguous_sse41_wrapper(input, num_chunks, key, counter, flags, out) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx2 => {
      // SAFETY: caller upholds the contiguous-input and output-buffer contract.
      unsafe { hash_many_contiguous_avx2_wrapper(input, num_chunks, key, counter, flags, out) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx512 => {
      // SAFETY: caller upholds the contiguous-input and output-buffer contract.
      unsafe { hash_many_contiguous_avx512_wrapper(input, num_chunks, key, counter, flags, out) }
    }
    #[cfg(target_arch = "aarch64")]
    Blake3KernelId::Aarch64Neon => {
      // SAFETY: caller upholds the contiguous-input and output-buffer contract.
      unsafe { hash_many_contiguous_neon_wrapper(input, num_chunks, key, counter, flags, out) }
    }
    #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
    Blake3KernelId::S390xVector => {
      // SAFETY: caller upholds the contiguous-input and output-buffer contract.
      unsafe { super::vector::hash_many_contiguous(input, num_chunks, key, counter, flags, out) }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    Blake3KernelId::PowerVsx => {
      // SAFETY: caller upholds the contiguous-input and output-buffer contract.
      unsafe { super::vector::hash_many_contiguous(input, num_chunks, key, counter, flags, out) }
    }
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    Blake3KernelId::RiscvV => {
      // SAFETY: caller upholds the contiguous-input and output-buffer contract.
      unsafe { super::vector::hash_many_contiguous(input, num_chunks, key, counter, flags, out) }
    }
  }
}

/// Replaces `right` with the parent of `left` and `right`.
#[inline(always)]
pub(crate) fn parent_cv_inline(
  id: Blake3KernelId,
  left: &[u32; 8],
  right: &mut [u32; 8],
  key_words: &[u32; 8],
  flags: u32,
) {
  match id {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when SSE4.1 is available.
    Blake3KernelId::X86Sse41 => unsafe { super::x86_64::parent_cv_sse41(left, right, key_words, flags) },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX2 is available.
    Blake3KernelId::X86Avx2 => unsafe { super::x86_64::parent_cv_avx2(left, right, key_words, flags) },
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: dispatch selects this kernel only when AVX-512 is available.
    Blake3KernelId::X86Avx512 => unsafe { super::x86_64::parent_cv_avx512(left, right, key_words, flags) },
    #[cfg(target_arch = "aarch64")]
    // SAFETY: dispatch selects this kernel only when NEON is available.
    Blake3KernelId::Aarch64Neon => unsafe { super::aarch64::parent_cv_neon(left, right, key_words, flags) },
    #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
    // SAFETY: dispatch selects this kernel only when the vector facility is available.
    Blake3KernelId::S390xVector => unsafe { super::vector::parent_cv(left, right, key_words, flags) },
    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    // SAFETY: dispatch selects this kernel only when VSX is available.
    Blake3KernelId::PowerVsx => unsafe { super::vector::parent_cv(left, right, key_words, flags) },
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    // SAFETY: dispatch selects this kernel only when the V extension is available.
    Blake3KernelId::RiscvV => unsafe { super::vector::parent_cv(left, right, key_words, flags) },
    // The other kernels have vector code only for several parents.
    _ => {
      let mut words = [0u32; 16];
      words[..8].copy_from_slice(left);
      words[8..].copy_from_slice(right);
      *right = *key_words;
      compress_in_place_portable(right, &words, 0, BLOCK_LEN_U32, PARENT | flags);
      if secret(flags) {
        ct::zeroize_words(&mut words);
      }
    }
  }
}

#[inline]
pub(crate) fn root_output_block_bytes(
  id: Blake3KernelId,
  chaining_value: &[u32; 8],
  block_bytes: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; 2 * OUT_LEN],
) {
  root_output_block_bytes_inline(id, chaining_value, block_bytes, counter, block_len, flags, out);
}

#[inline(always)]
fn write_root_output_words(out: &mut [u8; 2 * OUT_LEN], words: &[u32; 16]) {
  if cfg!(target_endian = "little") {
    // SAFETY: `words` is exactly 16 u32s = 64 bytes and `out` is exactly 64 bytes.
    unsafe { core::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), out.as_mut_ptr(), 2 * OUT_LEN) };
    return;
  }

  for (idx, word) in words.iter().copied().enumerate() {
    let offset = idx.strict_mul(4);
    out[offset..offset.strict_add(4)].copy_from_slice(&word.to_le_bytes());
  }
}

#[inline(always)]
fn root_output_block_words_inline(
  id: Blake3KernelId,
  chaining_value: &[u32; 8],
  block_words: &[u32; 16],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; 2 * OUT_LEN],
) {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    match id {
      Blake3KernelId::X86Avx512 => {
        // SAFETY: dispatch only selects this kernel when the required CPU
        // features are present, and `out` is exactly one output block.
        unsafe {
          super::x86_64::avx512::root_output_blocks1(
            chaining_value,
            block_words,
            counter,
            block_len,
            flags,
            out.as_mut_ptr(),
          );
        }
        return;
      }
      Blake3KernelId::X86Avx2 => {
        // SAFETY: dispatch only selects this kernel when the required CPU
        // features are present, and `out` is exactly one output block.
        unsafe {
          super::x86_64::avx2::root_output_blocks1(
            chaining_value,
            block_words,
            counter,
            block_len,
            flags,
            out.as_mut_ptr(),
          );
        }
        return;
      }
      Blake3KernelId::X86Sse41 => {
        // SAFETY: dispatch only selects this kernel when the required CPU
        // features are present, and `out` is exactly one output block.
        unsafe {
          super::x86_64::sse41::root_output_blocks1(
            chaining_value,
            block_words,
            counter,
            block_len,
            flags,
            out.as_mut_ptr(),
          );
        }
        return;
      }
      _ => {}
    }
  }

  #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
  if id == Blake3KernelId::S390xVector {
    // SAFETY: dispatch only selects this kernel when the vector facility is present.
    unsafe { super::vector::root_output_block(chaining_value, block_words, counter, block_len, flags, out) };
    return;
  }

  #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
  if id == Blake3KernelId::PowerVsx {
    // SAFETY: dispatch only selects this kernel when VSX is available.
    unsafe { super::vector::root_output_block(chaining_value, block_words, counter, block_len, flags, out) };
    return;
  }

  #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
  if id == Blake3KernelId::RiscvV {
    // SAFETY: dispatch only selects this kernel when RVV is available.
    unsafe { super::vector::root_output_block(chaining_value, block_words, counter, block_len, flags, out) };
    return;
  }

  // The NEON and WASM kernels have vector code only for several blocks.
  let _ = id;
  let mut words = portable::compress_words(chaining_value, block_words, counter, block_len, flags);
  write_root_output_words(out, &words);
  if secret(flags) {
    ct::zeroize_words(&mut words);
  }
}

#[inline(always)]
fn root_output_block_bytes_inline(
  id: Blake3KernelId,
  chaining_value: &[u32; 8],
  block_bytes: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; 2 * OUT_LEN],
) {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if matches!(id, Blake3KernelId::X86Avx2 | Blake3KernelId::X86Sse41) {
    // SAFETY: both kernels imply SSE4.1 and SSSE3, and `out` is exactly one 64-byte output block.
    unsafe {
      super::x86_64::sse41::root_output_blocks1_bytes(
        chaining_value,
        block_bytes,
        counter,
        block_len,
        flags,
        out.as_mut_ptr(),
      );
    }
    return;
  }

  let mut block_words = portable::block_words(block_bytes);
  root_output_block_words_inline(id, chaining_value, &block_words, counter, block_len, flags, out);
  if secret(flags) {
    ct::zeroize_words(&mut block_words);
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn root_output_tail_block_mut(out: &mut [u8]) -> &mut [u8; 2 * OUT_LEN] {
  debug_assert!(out.len() >= 2 * OUT_LEN);
  // SAFETY: callers only use this helper when at least one full 64-byte root
  // output block remains. The cast reinterprets the first 64 bytes of `out`.
  unsafe { &mut *out.as_mut_ptr().cast::<[u8; 2 * OUT_LEN]>() }
}

#[inline(always)]
fn root_output_blocks_bytes_into_inline(
  id: Blake3KernelId,
  chaining_value: &[u32; 8],
  block_words: &[u32; 16],
  mut output_block_counter: u64,
  block_len: u32,
  flags: u32,
  mut out: &mut [u8],
) {
  debug_assert!(out.len().is_multiple_of(2 * OUT_LEN));

  while !out.is_empty() {
    let blocks_remaining = out.len() / (2 * OUT_LEN);
    cfg_select! {
      all(target_arch = "x86_64", target_feature = "sse2") => {
        match id {
          Blake3KernelId::X86Avx512 if blocks_remaining >= 16 => {
            // SAFETY: dispatch only selects this kernel when the required CPU
            // features are present, and `out` has at least 16 output blocks.
            unsafe {
              super::x86_64::avx512::root_output_blocks16(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(16);
            out = &mut out[16 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Avx512 if blocks_remaining >= 8 => {
            // SAFETY: AVX-512 implies AVX2 on the supported targets.
            unsafe {
              super::x86_64::avx2::root_output_blocks8(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(8);
            out = &mut out[8 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Avx512 if blocks_remaining >= 4 => {
            // SAFETY: AVX-512 implies SSE4.1 on the supported targets.
            unsafe {
              super::x86_64::sse41::root_output_blocks4(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(4);
            out = &mut out[4 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Avx512 if blocks_remaining >= 2 => {
            // SAFETY: dispatch validates AVX-512 availability.
            unsafe {
              super::x86_64::avx512::root_output_blocks2(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(2);
            out = &mut out[2 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Avx512 => {
            let block_out = root_output_tail_block_mut(out);
            root_output_block_words_inline(
              id,
              chaining_value,
              block_words,
              output_block_counter,
              block_len,
              flags,
              block_out,
            );
            output_block_counter = output_block_counter.wrapping_add(1);
            out = &mut out[2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Avx2 if blocks_remaining >= 8 => {
            // SAFETY: dispatch validates AVX2 availability.
            unsafe {
              super::x86_64::avx2::root_output_blocks8(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(8);
            out = &mut out[8 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Avx2 if blocks_remaining >= 4 => {
            // SAFETY: AVX2 implies SSE4.1 on the supported targets.
            unsafe {
              super::x86_64::sse41::root_output_blocks4(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(4);
            out = &mut out[4 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Avx2 if blocks_remaining >= 2 => {
            // SAFETY: dispatch validates AVX2 availability.
            unsafe {
              super::x86_64::avx2::root_output_blocks2(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(2);
            out = &mut out[2 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Avx2 => {
            let block_out = root_output_tail_block_mut(out);
            root_output_block_words_inline(
              id,
              chaining_value,
              block_words,
              output_block_counter,
              block_len,
              flags,
              block_out,
            );
            output_block_counter = output_block_counter.wrapping_add(1);
            out = &mut out[2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Sse41 if blocks_remaining >= 4 => {
            // SAFETY: dispatch validates SSE4.1 availability.
            unsafe {
              super::x86_64::sse41::root_output_blocks4(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(4);
            out = &mut out[4 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Sse41 if blocks_remaining >= 2 => {
            // SAFETY: dispatch validates SSE4.1 availability.
            unsafe {
              super::x86_64::sse41::root_output_blocks2(
                chaining_value,
                block_words,
                output_block_counter,
                block_len,
                flags,
                out.as_mut_ptr(),
              );
            }
            output_block_counter = output_block_counter.wrapping_add(2);
            out = &mut out[2 * 2 * OUT_LEN..];
            continue;
          }
          Blake3KernelId::X86Sse41 => {
            let block_out = root_output_tail_block_mut(out);
            root_output_block_words_inline(
              id,
              chaining_value,
              block_words,
              output_block_counter,
              block_len,
              flags,
              block_out,
            );
            output_block_counter = output_block_counter.wrapping_add(1);
            out = &mut out[2 * OUT_LEN..];
            continue;
          }
          _ => {}
        }
      }
      _ => {
        let _ = blocks_remaining;
      }
    }

    #[cfg(target_arch = "aarch64")]
    {
      if id == Blake3KernelId::Aarch64Neon && blocks_remaining >= 4 {
        // SAFETY: dispatch validates NEON availability.
        unsafe {
          super::aarch64::root_output_blocks4_neon(
            chaining_value,
            block_words,
            output_block_counter,
            block_len,
            flags,
            out.as_mut_ptr(),
          );
        }
        output_block_counter = output_block_counter.wrapping_add(4);
        out = &mut out[4 * 2 * OUT_LEN..];
        continue;
      }
    }

    // SAFETY: the loop only reaches this path when at least one full 64-byte
    // root output block remains in `out`.
    let block_out = unsafe { &mut *out.as_mut_ptr().cast::<[u8; 2 * OUT_LEN]>() };
    root_output_block_words_inline(
      id,
      chaining_value,
      block_words,
      output_block_counter,
      block_len,
      flags,
      block_out,
    );
    output_block_counter = output_block_counter.wrapping_add(1);
    out = &mut out[2 * OUT_LEN..];
  }
}

#[inline(always)]
pub(crate) fn root_output_blocks_from_block_bytes_into_inline(
  id: Blake3KernelId,
  chaining_value: &[u32; 8],
  block_bytes: &[u8; BLOCK_LEN],
  output_block_counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8],
) {
  debug_assert!(out.len().is_multiple_of(2 * OUT_LEN));

  #[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
  ))]
  if id == Blake3KernelId::X86Avx512 && !out.is_empty() {
    // SAFETY: Dispatch checked AVX-512. The assembly reads one unaligned block directly.
    // The output is disjoint and holds exactly the requested number of complete blocks.
    unsafe {
      super::x86_64::avx512::root_output_blocks(
        chaining_value,
        block_bytes,
        output_block_counter,
        block_len,
        flags,
        out.as_mut_ptr(),
        out.len() / BLOCK_LEN,
      );
    }
    return;
  }

  if out.len() == 2 * OUT_LEN {
    // SAFETY: `out.len() == 64`, so the first 64 bytes can be reinterpreted as
    // exactly one output block.
    let block_out: &mut [u8; 2 * OUT_LEN] = unsafe { &mut *out.as_mut_ptr().cast::<[u8; 2 * OUT_LEN]>() };
    root_output_block_bytes_inline(
      id,
      chaining_value,
      block_bytes,
      output_block_counter,
      block_len,
      flags,
      block_out,
    );
    return;
  }

  let mut block_words = portable::block_words(block_bytes);
  root_output_blocks_bytes_into_inline(
    id,
    chaining_value,
    &block_words,
    output_block_counter,
    block_len,
    flags,
    out,
  );
  if secret(flags) {
    ct::zeroize_words(&mut block_words);
  }
}

/// Computes the parent of each pair of adjacent children.
#[inline]
pub(crate) fn parent_cvs_many_from_cvs_inline(
  id: Blake3KernelId,
  children: &[[u32; 8]],
  key_words: &[u32; 8],
  flags: u32,
  out: &mut [[u32; 8]],
) {
  debug_assert_eq!(children.len(), out.len().strict_mul(2));

  if id != Blake3KernelId::Portable {
    cfg_select! {
      target_endian = "little" => {
        // The words have the layout of the little-endian bytes that the kernels read and write.
        // SAFETY: `[u32; 8]` and `[u8; OUT_LEN]` have the same size, bytes have alignment 1, and each bit
        // pattern is valid for both. Both slices keep their element counts.
        let (children, out) = unsafe {
          (
            core::slice::from_raw_parts(children.as_ptr().cast::<[u8; OUT_LEN]>(), children.len()),
            core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<[u8; OUT_LEN]>(), out.len()),
          )
        };
        parent_cvs_many_from_bytes_inline(id, children, key_words, flags, out);
      }
      _ => {
        for ([left, right], out) in children.as_chunks::<2>().0.iter().zip(out) {
          *out = *right;
          parent_cv_inline(id, left, out, key_words, flags);
        }
      }
    }
    return;
  }

  // The words of two children are the message words of their parent.
  for (words, out) in children.as_flattened().as_chunks::<16>().0.iter().zip(out) {
    *out = *key_words;
    compress_in_place_portable(out, words, 0, BLOCK_LEN_U32, PARENT | flags);
  }
}

/// Computes the parent of each pair of adjacent children in little-endian bytes.
///
/// This is the preferred representation for bulk hashing, because it avoids
/// repeated bytes<->words conversions when interfacing with the `hash_many`
/// primitives (which natively operate on bytes).
#[inline]
pub(crate) fn parent_cvs_many_from_bytes_inline(
  id: Blake3KernelId,
  children: &[[u8; OUT_LEN]],
  key_words: &[u32; 8],
  flags: u32,
  out: &mut [[u8; OUT_LEN]],
) {
  debug_assert_eq!(children.len(), out.len().strict_mul(2));
  let parents = children.as_flattened().as_chunks::<BLOCK_LEN>().0;

  match id {
    #[cfg(target_arch = "aarch64")]
    Blake3KernelId::Aarch64Neon => {
      // SAFETY: dispatch selects this kernel only when NEON is available, and `out` holds one chaining
      // value for each parent block.
      unsafe { super::aarch64::parent_cvs_many_neon(parents, key_words, flags, out) };
      return;
    }
    #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
    Blake3KernelId::S390xVector => {
      // SAFETY: dispatch selects this kernel only when the vector facility is available.
      unsafe { super::vector::parent_cvs_many(parents, key_words, flags, out) };
      return;
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    Blake3KernelId::PowerVsx => {
      // SAFETY: dispatch selects this kernel only when VSX is available.
      unsafe { super::vector::parent_cvs_many(parents, key_words, flags, out) };
      return;
    }
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    Blake3KernelId::RiscvV => {
      // SAFETY: dispatch selects this kernel only when the V extension is available.
      unsafe { super::vector::parent_cvs_many(parents, key_words, flags, out) };
      return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Sse41 => {
      // SAFETY: dispatch selects this kernel only when SSE4.1 is available. `out` is a separate borrow with
      // one chaining value for each parent block.
      unsafe { super::x86_64::hash_many_sse41(parents, key_words, 0, PARENT | flags, out.as_mut_ptr().cast()) };
      return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx2 => {
      // SAFETY: dispatch selects this kernel only when AVX2 is available. `out` is a separate borrow with
      // one chaining value for each parent block.
      unsafe { super::x86_64::hash_many_avx2(parents, key_words, 0, PARENT | flags, out.as_mut_ptr().cast()) };
      return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx512 => {
      // SAFETY: dispatch selects this kernel only when AVX-512 is available. `out` is a separate borrow
      // with one chaining value for each parent block.
      unsafe { super::x86_64::hash_many_avx512(parents, key_words, 0, PARENT | flags, out.as_mut_ptr().cast()) };
      return;
    }
    _ => {}
  }

  #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
  let (parents, out) = if id == Blake3KernelId::WasmSimd128 {
    let (groups, parents) = parents.as_chunks::<4>();
    let (out_groups, out) = out.as_chunks_mut::<4>();
    for (parents, out) in groups.iter().zip(out_groups) {
      super::wasm32::parent_cvs4(parents, key_words, flags, out);
    }
    (parents, out)
  } else {
    (parents, out)
  };

  // Portable code, including incomplete WASM parent groups.
  let mut words = [0u32; 16];
  let mut cv = [0u32; 8];
  for (parent, out) in parents.iter().zip(out) {
    words = portable::block_words(parent);
    cv = *key_words;
    compress_in_place_portable(&mut cv, &words, 0, BLOCK_LEN_U32, PARENT | flags);
    for (out, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(&cv) {
      *out = word.to_le_bytes();
    }
  }
  if secret(flags) {
    ct::zeroize_words_no_fence(&mut words);
    ct::zeroize_words_no_fence(&mut cv);
    ct::zeroize_fence();
  }
}

/// The CPU features that `id` requires.
#[inline]
#[must_use]
#[cfg(any(
  test,
  all(target_arch = "x86_64", target_feature = "sse2"),
  target_arch = "aarch64",
  all(target_arch = "s390x", not(feature = "portable-only")),
  all(target_arch = "powerpc64", not(feature = "portable-only")),
  all(target_arch = "riscv64", not(feature = "portable-only")),
  all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only"))
))]
pub(crate) const fn required_caps(id: Blake3KernelId) -> Caps {
  match id {
    Blake3KernelId::Portable => Caps::NONE,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
    Blake3KernelId::WasmSimd128 => crate::platform::caps::wasm::SIMD128,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Sse41 => x86::SSE41.union(x86::SSSE3),
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Blake3KernelId::X86Avx2 => x86::AVX2.union(x86::SSE41).union(x86::SSSE3),
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // Important: the upstream BLAKE3 asm backend only requires AVX-512 F + VL.
    //
    // However, our non-asm *intrinsics* backend uses AVX-512DQ-only lane
    // extract/insert helpers. On targets where we don't ship the asm backend,
    // we must require AVX-512DQ for correctness.
    Blake3KernelId::X86Avx512 => {
      cfg_select! {
        any(target_os = "linux", target_os = "macos", target_os = "windows") => {{
          x86::AVX512F
            .union(x86::AVX512VL)
            .union(x86::AVX2)
            .union(x86::SSE41)
            .union(x86::SSSE3)
        }}
        _ => {{
          x86::AVX512F
            .union(x86::AVX512VL)
            .union(x86::AVX512DQ)
            .union(x86::AVX2)
            .union(x86::SSE41)
            .union(x86::SSSE3)
        }}
      }
    }
    #[cfg(target_arch = "aarch64")]
    Blake3KernelId::Aarch64Neon => aarch64::NEON,
    #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
    Blake3KernelId::S390xVector => s390x::VECTOR,
    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    Blake3KernelId::PowerVsx => power::VSX,
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    Blake3KernelId::RiscvV => riscv::V,
  }
}

// Portable implementations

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

/// Compresses complete blocks of one chunk. The first block also gets the flags `first`. `SECRET` clears
/// the message words after the last block.
// Keep one copy of the rounds in the loop of each mode. A call per block spills the message and CV on Arm.
#[inline(never)]
fn compress_blocks_portable<const SECRET: bool>(
  cv: &mut [u32; 8],
  counter: u64,
  flags: u32,
  first: u32,
  blocks: &[[u8; BLOCK_LEN]],
) {
  let mut words = [0u32; 16];
  let mut block_flags = flags | first;
  for block in blocks {
    words = portable::block_words(block);
    *cv = portable::compress_cv(cv, &words, counter, BLOCK_LEN_U32, block_flags);
    block_flags = flags;
  }
  if SECRET {
    ct::zeroize_words(&mut words);
  }
}

fn chunk_compress_blocks_portable(
  chaining_value: &mut [u32; 8],
  chunk_counter: u64,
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
    compress_blocks_portable::<true>(chaining_value, chunk_counter, flags, first, blocks);
  } else {
    compress_blocks_portable::<false>(chaining_value, chunk_counter, flags, first, blocks);
  }
}

/// Hashes contiguous chunks with the portable compression function.
///
/// # Safety
///
/// `input` must reference `num_chunks * CHUNK_LEN` readable bytes and `out`
/// must reference `num_chunks * OUT_LEN` writable bytes.
pub(super) unsafe fn hash_many_contiguous_portable(
  input: *const u8,
  num_chunks: usize,
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  debug_assert!(num_chunks != 0);

  // SAFETY: the caller provides `num_chunks` readable chunks, and bytes have alignment 1.
  let chunks = unsafe { core::slice::from_raw_parts(input.cast::<[u8; CHUNK_LEN]>(), num_chunks) };
  let compress_blocks = if secret(flags) {
    compress_blocks_portable::<true>
  } else {
    compress_blocks_portable::<false>
  };
  let mut cv = [0u32; 8];
  for chunk in chunks {
    let (blocks, last) = chunk.as_chunks().0.split_at(CHUNK_LEN / BLOCK_LEN - 1);
    cv = *key;
    compress_blocks(&mut cv, counter, flags, CHUNK_START, blocks);
    compress_blocks(&mut cv, counter, flags, CHUNK_END, last);
    counter = counter.wrapping_add(1);
    for word in &mut cv {
      *word = word.to_le();
    }
    // SAFETY: the caller provides one writable chaining value for each chunk.
    unsafe {
      core::ptr::copy_nonoverlapping(cv.as_ptr().cast(), out, OUT_LEN);
      out = out.add(OUT_LEN);
    }
  }
  if secret(flags) {
    ct::zeroize_words(&mut cv);
  }
}

// x86_64 wrappers

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn chunk_compress_blocks_sse41_wrapper(
  chaining_value: &mut [u32; 8],
  chunk_counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  // SAFETY: This function is only called when SSE4.1 is available (checked by dispatch).
  unsafe { super::x86_64::chunk_compress_blocks_sse41(chaining_value, chunk_counter, flags, blocks_compressed, blocks) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
/// Hashes contiguous chunks with the SSE4.1 kernel.
///
/// # Safety
///
/// The current CPU must support the features of the SSE4.1 kernel. `input` and `out` must satisfy the buffer
/// and non-overlap contract of [`HashManyContiguousFn`].
unsafe fn hash_many_contiguous_sse41_wrapper(
  input: *const u8,
  num_chunks: usize,
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: the caller provides the CPU features, `num_chunks` readable chunks, and separate writable
  // chaining values. Bytes have alignment 1.
  unsafe {
    let chunks = core::slice::from_raw_parts(input.cast::<[u8; CHUNK_LEN]>(), num_chunks);
    super::x86_64::hash_many_sse41(chunks, key, counter, flags, out);
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn chunk_compress_blocks_avx2_wrapper(
  chaining_value: &mut [u32; 8],
  chunk_counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  // SAFETY: This function is only called when AVX2 is available (checked by dispatch).
  unsafe { super::x86_64::chunk_compress_blocks_avx2(chaining_value, chunk_counter, flags, blocks_compressed, blocks) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
/// Hashes contiguous chunks with the AVX2 kernel.
///
/// # Safety
///
/// The current CPU must support the features of the AVX2 kernel. `input` and `out` must satisfy the buffer
/// and non-overlap contract of [`HashManyContiguousFn`].
unsafe fn hash_many_contiguous_avx2_wrapper(
  input: *const u8,
  num_chunks: usize,
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: the caller provides the CPU features, `num_chunks` readable chunks, and separate writable
  // chaining values. Bytes have alignment 1.
  unsafe {
    let chunks = core::slice::from_raw_parts(input.cast::<[u8; CHUNK_LEN]>(), num_chunks);
    super::x86_64::hash_many_avx2(chunks, key, counter, flags, out);
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn chunk_compress_blocks_avx512_wrapper(
  chaining_value: &mut [u32; 8],
  chunk_counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  // SAFETY: This function is only called when AVX-512 is available (checked by dispatch).
  unsafe {
    super::x86_64::chunk_compress_blocks_avx512(chaining_value, chunk_counter, flags, blocks_compressed, blocks)
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
/// Hashes contiguous chunks with the AVX-512 kernel.
///
/// # Safety
///
/// The current CPU must support the features of the AVX-512 kernel. `input` and `out` must satisfy the buffer
/// and non-overlap contract of [`HashManyContiguousFn`].
unsafe fn hash_many_contiguous_avx512_wrapper(
  input: *const u8,
  num_chunks: usize,
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: the caller provides the CPU features, `num_chunks` readable chunks, and separate writable
  // chaining values. Bytes have alignment 1.
  unsafe {
    let chunks = core::slice::from_raw_parts(input.cast::<[u8; CHUNK_LEN]>(), num_chunks);
    super::x86_64::hash_many_avx512(chunks, key, counter, flags, out);
  }
}

/// Whether the owned 16-lane AVX-512 kernels can run.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
pub(crate) fn avx512_owned_lanes_available() -> bool {
  crate::platform::caps().has(x86::AVX512F.union(x86::AVX512VL).union(x86::AVX512DQ).union(x86::AVX2))
}

/// Whether the four-lane AVX-512VL partial-lane chunk kernel can run.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
pub(crate) fn avx512vl_partial_lane_available() -> bool {
  crate::platform::caps().has(x86::AVX512F.union(x86::AVX512VL).union(x86::SSE41).union(x86::SSSE3))
}

// aarch64 NEON wrappers

#[cfg(target_arch = "aarch64")]
fn chunk_compress_blocks_neon_wrapper(
  chaining_value: &mut [u32; 8],
  chunk_counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  // SAFETY: This function is only called when NEON is available (checked by dispatch).
  unsafe { super::aarch64::chunk_compress_blocks_neon(chaining_value, chunk_counter, flags, blocks_compressed, blocks) }
}

#[cfg(target_arch = "aarch64")]
/// Dispatches contiguous chunks through the AArch64 NEON implementation.
///
/// # Safety
///
/// `input` must reference `num_chunks` readable chunks, `out` must reference
/// `num_chunks` writable chaining values, and the current CPU must support
/// NEON.
unsafe fn hash_many_contiguous_neon_wrapper(
  input: *const u8,
  num_chunks: usize,
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: This function is only called when NEON is available (checked by dispatch).
  unsafe { super::aarch64::hash_many_contiguous_neon(input, num_chunks, key, counter, flags, out) }
}
