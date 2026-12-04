//! aarch64 assembly backends for BLAKE3 oneshot/chunk hashing.
//!
//! Each routine is a Rust naked function, so rustc mangles its symbol. It cannot collide with the
//! `blake3` crate (a dev-dependency oracle in benches/tests) or with another rscrypto instance.
//!
//! Pointer contract:
//! - one-chunk entrypoints assume 8-byte aligned inputs
//! - the four-chunk SVE2 entrypoint takes a 16-byte aligned input
//! - u32 outputs require 4-byte alignment
//! - last-block byte outputs require 8-byte alignment
//! - unaligned callers must use the NEON paths in `aarch64.rs`.

use core::arch::naked_asm;

pub(crate) const ASM_ALIGN_INPUT: usize = 8;
pub(crate) const ASM_ALIGN_U32_OUT: usize = 4;
pub(crate) const ASM_ALIGN_LAST_BLOCK_OUT: usize = 8;

/// Places a one-chunk body between the shared compression macros and their removal.
///
/// Each macro name ends with `me`, the symbol of the function, so the names are unique for each
/// crate instance in one assembler stream.
macro_rules! hash1_chunk_body {
  ($me:ident, $body:literal) => {
    naked_asm!(
      include_str!("asm/rscrypto_blake3_hash1_chunk_aarch64_macros.s"),
      include_str!($body),
      ".purgem COMPRESS_7ROUNDS_{me}",
      ".purgem LOAD_MSG_{me}",
      ".purgem LOAD_IV_{me}",
      ".purgem G_{me}",
      me = sym $me,
    )
  };
}

/// Hashes one full chunk as the root and writes the 32-byte root hash.
///
/// # Safety
///
/// `input` is 8-byte aligned and readable for 1024 bytes. `key` points to eight readable words.
/// `out` is 4-byte aligned, writable for 32 bytes, and disjoint from the inputs.
#[cfg(target_os = "linux")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_hash1_chunk_root_aarch64_unix_linux(
  input: *const u8,
  key: *const u32,
  flags: u32,
  out: *mut u8,
) {
  hash1_chunk_body!(
    rscrypto_blake3_hash1_chunk_root_aarch64_unix_linux,
    "asm/rscrypto_blake3_hash1_chunk_root_aarch64_unix_linux.s"
  )
}

/// Hashes one full chunk and writes its 32-byte chaining value.
///
/// # Safety
///
/// `input` is 8-byte aligned and readable for 1024 bytes. `key` points to eight readable words.
/// `out` is 4-byte aligned, writable for 32 bytes, and disjoint from the inputs.
#[cfg(target_os = "linux")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_hash1_chunk_cv_aarch64_unix_linux(
  input: *const u8,
  key: *const u32,
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  hash1_chunk_body!(
    rscrypto_blake3_hash1_chunk_cv_aarch64_unix_linux,
    "asm/rscrypto_blake3_hash1_chunk_cv_aarch64_unix_linux.s"
  )
}

/// Compresses the first 15 blocks of one full chunk, then writes the chaining value and the last
/// block.
///
/// # Safety
///
/// `input` is 8-byte aligned and readable for 1024 bytes. `key` points to eight readable words.
/// `out_cv` is 4-byte aligned and writable for eight words. `out_last_block` is 8-byte aligned and
/// writable for 64 bytes. The outputs are disjoint from each other and from the inputs.
#[cfg(target_os = "linux")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_hash1_chunk_state_aarch64_unix_linux(
  input: *const u8,
  key: *const u32,
  counter: u64,
  flags: u32,
  out_cv: *mut u32,
  out_last_block: *mut u8,
) {
  hash1_chunk_body!(
    rscrypto_blake3_hash1_chunk_state_aarch64_unix_linux,
    "asm/rscrypto_blake3_hash1_chunk_state_aarch64_unix_linux.s"
  )
}

/// Compresses `num_blocks` full blocks into a chunk chaining value and advances
/// `*blocks_compressed`.
///
/// # Safety
///
/// `blocks` is 8-byte aligned and readable for `num_blocks * 64` bytes. `chaining_value` is 4-byte
/// aligned, readable, and writable for eight words. `blocks_compressed` is readable and writable
/// for one byte. The writable ranges are disjoint from each other and from `blocks`.
#[cfg(target_os = "linux")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_chunk_compress_blocks_aarch64_unix_linux(
  blocks: *const u8,
  chaining_value: *mut u32,
  chunk_counter: u64,
  flags: u32,
  blocks_compressed: *mut u8,
  num_blocks: usize,
) {
  hash1_chunk_body!(
    rscrypto_blake3_chunk_compress_blocks_aarch64_unix_linux,
    "asm/rscrypto_blake3_chunk_compress_blocks_aarch64.s"
  )
}

/// Hashes one full chunk as the root and writes the 32-byte root hash.
///
/// # Safety
///
/// `input` is 8-byte aligned and readable for 1024 bytes. `key` points to eight readable words.
/// `out` is 4-byte aligned, writable for 32 bytes, and disjoint from the inputs.
#[cfg(target_os = "macos")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_hash1_chunk_root_aarch64_apple_darwin(
  input: *const u8,
  key: *const u32,
  flags: u32,
  out: *mut u8,
) {
  hash1_chunk_body!(
    rscrypto_blake3_hash1_chunk_root_aarch64_apple_darwin,
    "asm/rscrypto_blake3_hash1_chunk_root_aarch64_apple_darwin.s"
  )
}

/// Hashes one full chunk and writes its 32-byte chaining value.
///
/// # Safety
///
/// `input` is 8-byte aligned and readable for 1024 bytes. `key` points to eight readable words.
/// `out` is 4-byte aligned, writable for 32 bytes, and disjoint from the inputs.
#[cfg(target_os = "macos")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_hash1_chunk_cv_aarch64_apple_darwin(
  input: *const u8,
  key: *const u32,
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  hash1_chunk_body!(
    rscrypto_blake3_hash1_chunk_cv_aarch64_apple_darwin,
    "asm/rscrypto_blake3_hash1_chunk_cv_aarch64_apple_darwin.s"
  )
}

/// Compresses the first 15 blocks of one full chunk, then writes the chaining value and the last
/// block.
///
/// # Safety
///
/// `input` is 8-byte aligned and readable for 1024 bytes. `key` points to eight readable words.
/// `out_cv` is 4-byte aligned and writable for eight words. `out_last_block` is 8-byte aligned and
/// writable for 64 bytes. The outputs are disjoint from each other and from the inputs.
#[cfg(target_os = "macos")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_hash1_chunk_state_aarch64_apple_darwin(
  input: *const u8,
  key: *const u32,
  counter: u64,
  flags: u32,
  out_cv: *mut u32,
  out_last_block: *mut u8,
) {
  hash1_chunk_body!(
    rscrypto_blake3_hash1_chunk_state_aarch64_apple_darwin,
    "asm/rscrypto_blake3_hash1_chunk_state_aarch64_apple_darwin.s"
  )
}

/// Compresses `num_blocks` full blocks into a chunk chaining value and advances
/// `*blocks_compressed`.
///
/// # Safety
///
/// `blocks` is 8-byte aligned and readable for `num_blocks * 64` bytes. `chaining_value` is 4-byte
/// aligned, readable, and writable for eight words. `blocks_compressed` is readable and writable
/// for one byte. The writable ranges are disjoint from each other and from `blocks`.
#[cfg(target_os = "macos")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_chunk_compress_blocks_aarch64_apple_darwin(
  blocks: *const u8,
  chaining_value: *mut u32,
  chunk_counter: u64,
  flags: u32,
  blocks_compressed: *mut u8,
  num_blocks: usize,
) {
  hash1_chunk_body!(
    rscrypto_blake3_chunk_compress_blocks_aarch64_apple_darwin,
    "asm/rscrypto_blake3_chunk_compress_blocks_aarch64.s"
  )
}

/// Hashes four contiguous full chunks with SVE2 and writes four 32-byte chaining values.
///
/// # Safety
///
/// The CPU supports SVE2. `input` is 16-byte aligned and readable for 4096 bytes. `key` points to
/// eight readable words. `out` is 4-byte aligned, writable for 128 bytes, and disjoint from the
/// inputs.
#[cfg(all(target_os = "linux", target_endian = "little"))]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn rscrypto_blake3_hash4_chunks_aarch64_sve2(
  input: *const u8,
  key: *const u32,
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  naked_asm!(
    include_str!("asm/rscrypto_blake3_hash4_chunks_aarch64_sve2.s"),
    me = sym rscrypto_blake3_hash4_chunks_aarch64_sve2,
  )
}
