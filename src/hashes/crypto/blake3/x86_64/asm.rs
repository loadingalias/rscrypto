//! x86_64 assembly backends for BLAKE3.
//!
//! Each routine is a Rust naked function, so rustc mangles its symbol. It cannot collide with the
//! `blake3` crate (a dev-dependency oracle in benches/tests) or with another rscrypto instance.
//!
//! Notes:
//! - The `.s` bodies are derived from upstream BLAKE3 x86_64 AVX2/AVX-512 assembly, with
//!   preprocessor conditionals removed and symbols renamed.
//! - Linux and macOS share each body; `macho` selects the Mach-O constant section.
//! - Each body ends its labels with `me`, its own symbol, so the labels are unique for each crate
//!   instance in one assembler stream.
//! - The bodies are assembled by rustc (no external objects).

use core::arch::naked_asm;

use super::{
  super::{BLOCK_LEN, CHUNK_START},
  HashManyRequest,
};

// On Windows, we intentionally call the upstream-derived assembly using the
// SysV64 calling convention, to avoid the (very expensive) Windows x64 ABI
// callee-saved XMM/YMM register requirements. This is safe because these
// entrypoints are internal to rscrypto and are only called from our own code.
// SysV64 is also the C calling convention of Linux and macOS.

/// AVX2 `hash_many` routine.
///
/// # Safety
///
/// The caller upholds the contract of `hash_many_avx2`.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_blake3_hash_many_avx2(
  inputs: *const *const u8,
  num_inputs: usize,
  blocks: usize,
  key: *const u32,
  counter: u64,
  increment_counter: bool,
  flags: u8,
  flags_start: u8,
  flags_end: u8,
  out: *mut u8,
) {
  #[cfg(any(target_os = "linux", target_os = "macos"))]
  naked_asm!(
    include_str!("asm/rscrypto_blake3_avx2_x86-64.s"),
    macho = const cfg!(target_os = "macos") as u8,
    me = sym rscrypto_blake3_hash_many_avx2,
  );
  #[cfg(target_os = "windows")]
  naked_asm!(
    include_str!("asm/rscrypto_blake3_avx2_x86-64_windows_msvc.s"),
    me = sym rscrypto_blake3_hash_many_avx2,
  );
}

/// AVX-512 `hash_many` routine.
///
/// # Safety
///
/// The caller upholds the contract of `hash_many_avx512`.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_blake3_hash_many_avx512(
  inputs: *const *const u8,
  num_inputs: usize,
  blocks: usize,
  key: *const u32,
  counter: u64,
  increment_counter: bool,
  flags: u8,
  flags_start: u8,
  flags_end: u8,
  out: *mut u8,
) {
  #[cfg(any(target_os = "linux", target_os = "macos"))]
  naked_asm!(
    include_str!("asm/rscrypto_blake3_avx512_hash_many_x86-64.s"),
    macho = const cfg!(target_os = "macos") as u8,
    me = sym rscrypto_blake3_hash_many_avx512,
  );
  #[cfg(target_os = "windows")]
  naked_asm!(
    include_str!("asm/rscrypto_blake3_avx512_hash_many_x86-64_windows_msvc.s"),
    me = sym rscrypto_blake3_hash_many_avx512,
  );
}

/// AVX-512 root-output/XOF routine.
///
/// # Safety
///
/// The caller upholds the contract of `xof_many_avx512`.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_blake3_xof_many_avx512(
  cv: *const u32,
  block: *const u8,
  block_len: u8,
  counter: u64,
  flags: u8,
  out: *mut u8,
  outblocks: usize,
) {
  #[cfg(any(target_os = "linux", target_os = "macos"))]
  naked_asm!(
    include_str!("asm/rscrypto_blake3_avx512_xof_many_x86-64.s"),
    macho = const cfg!(target_os = "macos") as u8,
    me = sym rscrypto_blake3_xof_many_avx512,
  );
  #[cfg(target_os = "windows")]
  naked_asm!(
    include_str!("asm/rscrypto_blake3_avx512_xof_many_x86-64_windows_msvc.s"),
    me = sym rscrypto_blake3_xof_many_avx512,
  );
}

/// AVX-512 single-block routine, which updates `cv` in place.
///
/// # Safety
///
/// The caller upholds the contract of `compress_in_place_avx512`, and `block_len` and `flags` fit in a byte.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_blake3_compress_in_place_avx512(
  cv: *mut u32,
  block: *const u8,
  counter: u64,
  block_len: u8,
  flags: u8,
) {
  #[cfg(any(target_os = "linux", target_os = "macos"))]
  naked_asm!(
    include_str!("asm/rscrypto_blake3_avx512_compress_in_place_x86-64.s"),
    macho = const cfg!(target_os = "macos") as u8,
    me = sym rscrypto_blake3_compress_in_place_avx512,
  );
  #[cfg(target_os = "windows")]
  naked_asm!(
    include_str!("asm/rscrypto_blake3_avx512_compress_in_place_x86-64_windows_msvc.s"),
    me = sym rscrypto_blake3_compress_in_place_avx512,
  );
}

/// Narrows a block length or a set of flags to the type of the assembly ABI.
#[inline(always)]
pub(super) fn abi_byte(value: u32) -> u8 {
  u8::try_from(value).expect("a BLAKE3 block length and flags fit the assembly ABI")
}

/// AVX2 `hash_many` assembly entrypoint. It hashes the first `num_inputs` lanes of `request`.
///
/// # Safety
///
/// The caller must ensure:
/// 1. AVX2 is available on the current CPU.
/// 2. `num_inputs` is at most `DEGREE`.
/// 3. The first `num_inputs` input pointers are readable for `blocks * 64` bytes.
/// 4. `out` is writable for `num_inputs * 32` bytes, and it does not overlap an input or the key.
/// 5. `num_inputs`, `blocks`, counters, and flags are public values.
#[inline(always)]
pub(crate) unsafe fn hash_many_avx2<const DEGREE: usize>(request: HashManyRequest<'_, DEGREE>, num_inputs: usize) {
  // SAFETY: the caller upholds the feature, pointer, and aliasing contracts of the assembly. The assembly
  // branches only on public sizes, counters, and flags.
  unsafe {
    rscrypto_blake3_hash_many_avx2(
      request.inputs.as_ptr(),
      num_inputs,
      request.blocks,
      request.key.as_ptr(),
      request.counter,
      request.increment_counter,
      abi_byte(request.flags),
      abi_byte(request.flags_start),
      abi_byte(request.flags_end),
      request.out,
    );
  }
}

/// AVX-512 `hash_many` assembly entrypoint. It hashes the first `num_inputs` lanes of `request`.
///
/// # Safety
///
/// The caller must ensure:
/// 1. AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and AVX-512CD are available on the current CPU.
/// 2. `num_inputs` is at most `DEGREE`.
/// 3. The first `num_inputs` input pointers are readable for `blocks * 64` bytes.
/// 4. `out` is writable for `num_inputs * 32` bytes, and it does not overlap an input or the key.
/// 5. `num_inputs`, `blocks`, counters, and flags are public values.
#[inline(always)]
pub(crate) unsafe fn hash_many_avx512<const DEGREE: usize>(request: HashManyRequest<'_, DEGREE>, num_inputs: usize) {
  // SAFETY: the caller upholds the feature, pointer, and aliasing contracts of the assembly. The assembly
  // branches only on public sizes, counters, and flags.
  unsafe {
    rscrypto_blake3_hash_many_avx512(
      request.inputs.as_ptr(),
      num_inputs,
      request.blocks,
      request.key.as_ptr(),
      request.counter,
      request.increment_counter,
      abi_byte(request.flags),
      abi_byte(request.flags_start),
      abi_byte(request.flags_end),
      request.out,
    );
  }
}

/// One lane of the AVX-512 `hash_many` assembly, which updates `cv` in place. `blocks` are the first blocks of
/// a chunk, and `last` is the added flags of the last block.
///
/// # Safety
///
/// The caller must ensure:
/// 1. AVX-512F and AVX-512VL are available on the current CPU.
/// 2. `blocks` is not empty.
/// 3. The number of blocks, `counter`, `flags`, and `last` are public values.
#[inline(always)]
pub(super) unsafe fn hash_blocks_avx512(
  cv: &mut [u32; 8],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  flags: u32,
  last: u32,
) {
  let cv = cv.as_mut_ptr();
  // SAFETY: the caller provides the features, and the one lane references complete blocks. The assembly reads
  // the key before its first block, and it writes the output after its last block, so both can be `cv`.
  unsafe {
    rscrypto_blake3_hash_many_avx512(
      &blocks.as_ptr().cast(),
      1,
      blocks.len(),
      cv,
      counter,
      false,
      abi_byte(flags),
      abi_byte(CHUNK_START),
      abi_byte(last),
      cv.cast(),
    );
  }
}

/// AVX-512 root-output assembly entrypoint. It writes consecutive output blocks, the first with `counter`.
///
/// # Safety
///
/// The caller must ensure:
/// 1. AVX-512F and AVX-512VL are available on the current CPU.
/// 2. `out` holds at least one block. The assembly writes the first block without a check.
/// 3. `counter`, `block_len`, `flags`, and the length of `out` are public values.
#[inline(always)]
pub(crate) unsafe fn xof_many_avx512(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  // SAFETY: the caller provides the features and at least one output block. The three references are complete
  // and disjoint. The assembly branches only on public counters, flags, and output block counts.
  unsafe {
    rscrypto_blake3_xof_many_avx512(
      cv.as_ptr(),
      block.as_ptr(),
      abi_byte(block_len),
      counter,
      abi_byte(flags),
      out.as_mut_ptr().cast(),
      out.len(),
    );
  }
}

/// Single-block compress using AVX-512 assembly, mutating the CV in place.
///
/// # Safety
///
/// The caller must ensure:
/// 1. AVX-512F and AVX-512VL are available on the current CPU.
/// 2. `cv` is the mutable chaining value for this call and does not alias `block`.
/// 3. `block` is readable for 64 bytes.
/// 4. `block_len <= 255` and `flags <= 255`.
/// 5. `block`, `counter`, `block_len`, and `flags` are public values.
#[inline(always)]
pub(crate) unsafe fn compress_in_place_avx512(
  cv: &mut [u32; 8],
  block: *const u8,
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  // SAFETY: AVX-512 in-place single-block assembly call because:
  // 1. The caller upholds this wrapper's CPU-feature contract.
  // 2. `cv` is writable for 8 words and the mutable borrow prevents another Rust alias.
  // 3. The caller guarantees `block` is readable for one BLAKE3 block and does not alias `cv`.
  unsafe {
    rscrypto_blake3_compress_in_place_avx512(cv.as_mut_ptr(), block, counter, abi_byte(block_len), abi_byte(flags));
  }
}
