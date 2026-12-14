//! BLAKE3 (hash + XOF).
//!
//! This is a portable, dependency-free implementation suitable for `no_std`.

#[cfg(feature = "std")]
use core::cell::RefCell;
#[cfg(any(feature = "parallel", not(target_endian = "little")))]
use core::slice;
use core::{cmp::min, mem::MaybeUninit, ptr};
#[cfg(feature = "std")]
use std::thread_local;

use crate::traits::{Digest, VerificationError, Xof, ct};

#[cfg(target_arch = "aarch64")]
pub(crate) mod aarch64;
#[cfg(feature = "std")]
pub(crate) mod bao;
mod batch;
mod control;
#[doc(hidden)]
pub(crate) mod dispatch;
#[doc(hidden)]
pub(crate) mod dispatch_tables;
#[cfg(feature = "std")]
mod io;
#[cfg(test)]
mod kernel_test;
pub(crate) mod kernels;
#[cfg(feature = "parallel")]
mod parallel;
mod portable;
pub(crate) mod tree;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
mod wasm32;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod x86_64;
use self::{
  control::ParallelPolicyKind,
  kernels::Kernel,
  portable::{
    CHUNK_END, CHUNK_START, DERIVE_KEY_CONTEXT, DERIVE_KEY_MATERIAL, IV, KEYED_HASH, PARENT, ROOT, compress,
    compress_pre, compress_words,
  },
};

const OUT_LEN: usize = 32;
const KEY_LEN: usize = 32;
const BLOCK_LEN: usize = 64;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const BLOCK_LEN_U8: u8 = 64;
const BLOCK_LEN_U32: u32 = 64;
const CHUNK_LEN: usize = 1024;
const OUTPUT_BLOCK_LEN: usize = 2 * OUT_LEN;
// Max CV stack depth for incremental hashing.
//
// BLAKE3 chunk size is 1024 bytes. If we cap the total input length at `u64`
// bytes, then the maximum number of chunks is `2^64 / 2^10 = 2^54`, i.e. a
// 54-level binary reduction tree.
const CV_STACK_LEN: usize = 54;

/// BLAKE3 keyed-hash output (32 bytes).
#[derive(Clone, Copy, Default, Hash)]
pub struct Blake3KeyedHash([u8; OUT_LEN]);

impl Blake3KeyedHash {
  /// Keyed-hash output length in bytes.
  pub const LENGTH: usize = OUT_LEN;

  /// Compare two keyed hashes without exposing a branchable boolean.
  #[inline]
  pub fn ct_eq(&self, other: &Self) -> ct::CtDecision {
    ct::fixed_eq(&self.0, &other.0)
  }

  /// Construct from raw bytes.
  #[inline]
  #[must_use]
  pub const fn from_bytes(bytes: [u8; OUT_LEN]) -> Self {
    Self(bytes)
  }

  /// Return the keyed-hash bytes.
  #[inline]
  #[must_use]
  pub const fn to_bytes(self) -> [u8; OUT_LEN] {
    self.0
  }

  /// Borrow the keyed-hash bytes.
  #[inline]
  #[must_use]
  pub const fn as_bytes(&self) -> &[u8; OUT_LEN] {
    &self.0
  }
}

impl From<[u8; OUT_LEN]> for Blake3KeyedHash {
  #[inline]
  fn from(value: [u8; OUT_LEN]) -> Self {
    Self::from_bytes(value)
  }
}

impl From<Blake3KeyedHash> for [u8; OUT_LEN] {
  #[inline]
  fn from(value: Blake3KeyedHash) -> Self {
    value.to_bytes()
  }
}

impl AsRef<[u8]> for Blake3KeyedHash {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    &self.0
  }
}

impl core::fmt::Debug for Blake3KeyedHash {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    write!(f, "Blake3KeyedHash(")?;
    crate::hex::fmt_hex_lower(&self.0, f)?;
    write!(f, ")")
  }
}

/// A BLAKE3 key-derivation context, hashed once.
///
/// [`Blake3::derive_key`] and [`Blake3::new_derive_key`] take the context
/// string. With the `std` feature, each thread caches the last context it
/// used: a call with the same string compares it and reuses its hash, and a
/// call with a different string hashes it, copies it into a new allocation,
/// and replaces the entry. Without `std`, they hash the context on every call.
/// Build this value once, ideally as a constant, and pass it to
/// [`Blake3::derive_key_with`] or [`Blake3::new_derive_key_from`] to skip that
/// per-call work. The output is identical.
///
/// The context string is public, and so is this value. BLAKE3 expects a
/// hardcoded, globally unique, application-specific context, such as
/// `"example.com 2026-09-30 session tokens"`; never build it from secrets or
/// untrusted input.
///
/// # Examples
///
/// ```
/// use rscrypto::{Blake3, Blake3DeriveContext};
///
/// const CONTEXT: Blake3DeriveContext = Blake3DeriveContext::new_const("example.com 2026-09-30 session tokens");
///
/// let key = Blake3::derive_key_with(&CONTEXT, b"input key material");
/// assert_eq!(
///   key,
///   Blake3::derive_key("example.com 2026-09-30 session tokens", b"input key material")
/// );
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Blake3DeriveContext {
  key_words: [u32; 8],
}

impl Blake3DeriveContext {
  /// Hash a context string of at most 1,024 bytes in constant context.
  ///
  /// This runs the portable compression function. Use [`Self::new`] for a
  /// longer context.
  ///
  /// # Panics
  ///
  /// Panics if `context` is longer than 1,024 bytes. In constant context, this
  /// fails the build.
  #[must_use]
  pub const fn new_const(context: &str) -> Self {
    assert!(
      context.len() <= CHUNK_LEN,
      "Blake3DeriveContext::new_const accepts at most 1,024 bytes"
    );
    let mut scratch = OneChunkScratch::ZERO;
    Self {
      key_words: one_chunk_root_words_portable(&IV, DERIVE_KEY_CONTEXT, context.as_bytes(), &mut scratch),
    }
  }

  /// Hash a context string of any length at runtime.
  #[inline]
  #[must_use]
  pub fn new(context: &str) -> Self {
    Self {
      key_words: control::derive_context_key_words(context),
    }
  }

  /// Hash `context` through the per-thread cache of the last context used.
  #[inline]
  fn cached(context: &str) -> Self {
    let key_words = cfg_select! {
      feature = "std" => control::derive_context_key_words_cached(context),
      _ => control::derive_context_key_words(context),
    };
    Self { key_words }
  }
}

impl core::fmt::Debug for Blake3DeriveContext {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    write!(f, "Blake3DeriveContext(")?;
    crate::hex::fmt_hex_lower(&words8_to_le_bytes(&self.key_words), f)?;
    write!(f, ")")
  }
}

type CvBytes = [u8; OUT_LEN];

#[cfg(feature = "parallel")]
mod join {
  pub(super) trait Join {
    fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
    where
      A: FnOnce() -> RA + Send,
      B: FnOnce() -> RB + Send,
      RA: Send,
      RB: Send;
  }

  pub(super) enum SerialJoin {}

  impl Join for SerialJoin {
    #[inline]
    fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
    where
      A: FnOnce() -> RA + Send,
      B: FnOnce() -> RB + Send,
      RA: Send,
      RB: Send,
    {
      (oper_a(), oper_b())
    }
  }

  #[cfg(feature = "parallel")]
  pub(super) enum RayonJoin {}

  #[cfg(feature = "parallel")]
  impl Join for RayonJoin {
    #[inline]
    fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
    where
      A: FnOnce() -> RA + Send,
      B: FnOnce() -> RB + Send,
      RA: Send,
      RB: Send,
    {
      rayon::join(oper_a, oper_b)
    }
  }
}

#[cfg(feature = "std")]
thread_local! {
  static BLAKE3_SUBTREE_SCRATCH0: RefCell<alloc::vec::Vec<[u32; 8]>> = const { RefCell::new(alloc::vec::Vec::new()) };
  static BLAKE3_SUBTREE_SCRATCH1: RefCell<alloc::vec::Vec<[u32; 8]>> = const { RefCell::new(alloc::vec::Vec::new()) };
}

#[cfg(feature = "parallel")]
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);

#[cfg(feature = "parallel")]
// SAFETY: Each task writes only its own disjoint range of `T` values through the pointer, as with a
// `&mut [T]` split across tasks, so `T: Send` is the requirement. Callers ensure the ranges are disjoint.
unsafe impl<T: Send> Send for SendPtr<T> {}
#[cfg(feature = "parallel")]
// SAFETY: A shared `SendPtr` only lets each task copy the pointer and write its own disjoint range, as
// above, so `T: Send` is the requirement. Callers ensure the ranges are disjoint.
unsafe impl<T: Send> Sync for SendPtr<T> {}

#[cfg(feature = "parallel")]
impl<T> SendPtr<T> {
  #[inline]
  #[must_use]
  fn get(self) -> *mut T {
    self.0
  }
}

#[cfg(feature = "parallel")]
#[inline]
#[must_use]
fn thread_range(thread_index: usize, threads_total: usize, total: usize) -> (usize, usize) {
  debug_assert!(thread_index < threads_total);
  let start = thread_index.strict_mul(total).strict_div(threads_total);
  let end = thread_index.strict_add(1).strict_mul(total).strict_div(threads_total);
  (start, end)
}

#[cfg(feature = "parallel")]
#[inline]
fn run_parallel_task(task: impl FnOnce()) {
  task();
}

#[cfg(feature = "parallel")]
#[inline]
fn with_subtree_scratch<R>(
  subtree_chunks: usize,
  flags: u32,
  f: impl FnOnce(&mut [[u32; 8]], &mut [[u32; 8]]) -> R,
) -> R {
  BLAKE3_SUBTREE_SCRATCH0.with(|s0| {
    BLAKE3_SUBTREE_SCRATCH1.with(|s1| {
      let mut scratch0 = s0.borrow_mut();
      let mut scratch1 = s1.borrow_mut();
      if scratch0.len() != subtree_chunks {
        scratch0.resize(subtree_chunks, [0u32; 8]);
      }
      if scratch1.len() != subtree_chunks {
        scratch1.resize(subtree_chunks, [0u32; 8]);
      }
      let result = f(scratch0.as_mut_slice(), scratch1.as_mut_slice());
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(scratch0.as_flattened_mut());
        ct::zeroize_words_no_fence(scratch1.as_flattened_mut());
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      result
    })
  })
}

#[cfg(feature = "parallel")]
#[inline]
fn reduce_power_of_two_cvs_in_place(
  kernel: Kernel,
  key_words: [u32; 8],
  flags: u32,
  scratch0: &mut [[u32; 8]],
  scratch1: &mut [[u32; 8]],
) -> [u32; 8] {
  debug_assert_eq!(scratch0.len(), scratch1.len());
  debug_assert!(scratch0.len().is_power_of_two());

  if scratch0.len() == 1 {
    return scratch0[0];
  }

  let mut cur_len = scratch0.len();
  let mut cur_is_0 = true;

  while cur_len > 1 {
    let pairs = cur_len.strict_div(2);
    debug_assert!(pairs != 0);
    if cur_is_0 {
      kernels::parent_cvs_many_from_cvs_inline(
        kernel.id,
        &scratch0[..2usize.strict_mul(pairs)],
        key_words,
        flags,
        &mut scratch1[..pairs],
      );
      cur_is_0 = false;
    } else {
      kernels::parent_cvs_many_from_cvs_inline(
        kernel.id,
        &scratch1[..2usize.strict_mul(pairs)],
        key_words,
        flags,
        &mut scratch0[..pairs],
      );
      cur_is_0 = true;
    }
    cur_len = pairs;
  }

  if cur_is_0 { scratch0[0] } else { scratch1[0] }
}

#[cfg(feature = "parallel")]
#[inline]
fn hash_full_chunks_cvs_serial(
  kernel: Kernel,
  key_words: [u32; 8],
  flags: u32,
  base_counter: u64,
  input: &[u8],
  out: &mut [[u32; 8]],
) {
  debug_assert_eq!(input.len(), out.len().strict_mul(CHUNK_LEN));

  const MAX_SIMD_DEGREE: usize = 16;

  let mut written = 0usize;
  let mut chunk_counter = base_counter;
  let mut input_ptr = input.as_ptr();

  cfg_select! {
    target_endian = "little" => {
      while written < out.len() {
        let remaining = out.len().strict_sub(written);
        let batch = remaining.min(MAX_SIMD_DEGREE);

        // SAFETY:
        // - `input_ptr` points into `input`, which is at least `batch * CHUNK_LEN` bytes.
        // - `out[written..]` has at least `batch` CV slots (= `batch * OUT_LEN` bytes).
        let out_ptr = unsafe { out.as_mut_ptr().add(written).cast::<u8>() };
        // SAFETY: pointers and lengths are validated in the comments above.
        unsafe {
          (kernel.hash_many_contiguous)(input_ptr, batch, &key_words, chunk_counter, flags, out_ptr);
        }

        written = written.strict_add(batch);
        chunk_counter = chunk_counter.wrapping_add(batch as u64);
        // SAFETY: advancing within `input` by whole chunks.
        unsafe {
          input_ptr = input_ptr.add(batch.strict_mul(CHUNK_LEN));
        }
      }
    }
    _ => {
      let mut out_buf = [0u8; OUT_LEN * MAX_SIMD_DEGREE];
      while written < out.len() {
        let remaining = out.len().strict_sub(written);
        let batch = remaining.min(MAX_SIMD_DEGREE);

        // SAFETY:
        // - `input_ptr` points into `input`, which is at least `batch * CHUNK_LEN` bytes.
        // - `out_buf` is `OUT_LEN * batch` bytes.
        unsafe {
          (kernel.hash_many_contiguous)(input_ptr, batch, &key_words, chunk_counter, flags, out_buf.as_mut_ptr());
        }

        let (out_cvs, remainder) = out_buf.as_chunks::<OUT_LEN>();
        debug_assert!(remainder.is_empty());
        for (i, cv_bytes) in out_cvs[..batch].iter().enumerate() {
          out[written.strict_add(i)] = words8_from_le_bytes_32(cv_bytes);
        }

        written = written.strict_add(batch);
        chunk_counter = chunk_counter.wrapping_add(batch as u64);
        // SAFETY: advancing within `input` by whole chunks.
        unsafe {
          input_ptr = input_ptr.add(batch.strict_mul(CHUNK_LEN));
        }
      }
    }
  }
}

#[cfg(feature = "parallel")]
fn hash_full_chunks_cvs_parallel_rayon(
  kernel: Kernel,
  key_words: [u32; 8],
  flags: u32,
  base_counter: u64,
  input: &[u8],
  out: &mut [[u32; 8]],
  threads_total: usize,
) {
  debug_assert_eq!(input.len(), out.len().strict_mul(CHUNK_LEN));

  if threads_total <= 1 || out.len() < 2 {
    hash_full_chunks_cvs_serial(kernel, key_words, flags, base_counter, input, out);
    return;
  }

  let threads_total = threads_total.min(out.len()).max(1);
  let out_ptr = SendPtr(out.as_mut_ptr());
  let out_len = out.len();

  rayon::scope(|s| {
    for t in 1..threads_total {
      let (start, end) = thread_range(t, threads_total, out_len);
      if start == end {
        continue;
      }
      let input = &input[start.strict_mul(CHUNK_LEN)..end.strict_mul(CHUNK_LEN)];
      let counter = base_counter.wrapping_add(start as u64);
      s.spawn(move |_| {
        run_parallel_task(|| {
          // SAFETY: `out_ptr` is valid for `out_len` elements and this task's
          // range is disjoint from every other task.
          let out = unsafe { slice::from_raw_parts_mut(out_ptr.get().add(start), end.strict_sub(start)) };
          hash_full_chunks_cvs_serial(kernel, key_words, flags, counter, input, out);
        });
      });
    }

    let (start, end) = thread_range(0, threads_total, out_len);
    run_parallel_task(|| {
      hash_full_chunks_cvs_serial(
        kernel,
        key_words,
        flags,
        base_counter.wrapping_add(start as u64),
        &input[start.strict_mul(CHUNK_LEN)..end.strict_mul(CHUNK_LEN)],
        // SAFETY: disjoint partition for thread 0.
        unsafe { slice::from_raw_parts_mut(out_ptr.get().add(start), end.strict_sub(start)) },
      );
    });
  });
}

#[cfg(feature = "parallel")]
fn parent_cvs_many_from_cvs_parallel_rayon(
  kernel: Kernel,
  key_words: [u32; 8],
  flags: u32,
  children: &[[u32; 8]],
  out: &mut [[u32; 8]],
  threads_total: usize,
) {
  debug_assert_eq!(children.len(), out.len().strict_mul(2));

  if threads_total <= 1 || out.len() < 2 {
    kernels::parent_cvs_many_from_cvs_inline(kernel.id, children, key_words, flags, out);
    return;
  }

  let pairs = out.len();
  let threads_total = threads_total.min(pairs).max(1);
  let out_ptr = SendPtr(out.as_mut_ptr());

  rayon::scope(|s| {
    for t in 1..threads_total {
      let (start, end) = thread_range(t, threads_total, pairs);
      if start == end {
        continue;
      }
      let children = &children[start.strict_mul(2)..end.strict_mul(2)];
      s.spawn(move |_| {
        run_parallel_task(|| {
          // SAFETY: `out_ptr` is valid for `pairs` outputs and this task's
          // range is disjoint from every other task.
          let out = unsafe { slice::from_raw_parts_mut(out_ptr.get().add(start), end.strict_sub(start)) };
          kernels::parent_cvs_many_from_cvs_inline(kernel.id, children, key_words, flags, out);
        });
      });
    }

    let (start, end) = thread_range(0, threads_total, pairs);
    run_parallel_task(|| {
      kernels::parent_cvs_many_from_cvs_inline(
        kernel.id,
        &children[start.strict_mul(2)..end.strict_mul(2)],
        key_words,
        flags,
        // SAFETY: disjoint partition for thread 0.
        unsafe { slice::from_raw_parts_mut(out_ptr.get().add(start), end.strict_sub(start)) },
      );
    });
  });
}

#[cfg(feature = "parallel")]
#[inline]
fn hash_power_of_two_subtree_roots_serial(
  kernel: Kernel,
  key_words: [u32; 8],
  flags: u32,
  base_counter: u64,
  input: &[u8],
  subtree_chunks: usize,
  out: &mut [[u32; 8]],
) {
  debug_assert!(subtree_chunks.is_power_of_two());
  debug_assert_ne!(subtree_chunks, 0);
  debug_assert_eq!(input.len(), out.len().strict_mul(subtree_chunks).strict_mul(CHUNK_LEN));

  with_subtree_scratch(subtree_chunks, flags, |scratch0, scratch1| {
    for (i, slot) in out.iter_mut().enumerate() {
      let chunk_offset = i.strict_mul(subtree_chunks);
      let chunk_end = i.strict_add(1).strict_mul(subtree_chunks);
      let chunk_base = base_counter.wrapping_add(chunk_offset as u64);
      let bytes = &input[chunk_offset.strict_mul(CHUNK_LEN)..chunk_end.strict_mul(CHUNK_LEN)];
      hash_full_chunks_cvs_serial(kernel, key_words, flags, chunk_base, bytes, scratch0);
      *slot = reduce_power_of_two_cvs_in_place(kernel, key_words, flags, scratch0, scratch1);
    }
  });
}

#[cfg(feature = "parallel")]
struct SubtreeRootsRequest<'a> {
  kernel: Kernel,
  key_words: [u32; 8],
  flags: u32,
  base_counter: u64,
  input: &'a [u8],
  subtree_chunks: usize,
  out: &'a mut [[u32; 8]],
  threads_total: usize,
}

#[cfg(feature = "parallel")]
fn hash_power_of_two_subtree_roots_parallel_rayon(req: SubtreeRootsRequest<'_>) {
  let SubtreeRootsRequest {
    kernel,
    key_words,
    flags,
    base_counter,
    input,
    subtree_chunks,
    out,
    threads_total,
  } = req;
  debug_assert!(subtree_chunks.is_power_of_two());
  debug_assert_ne!(subtree_chunks, 0);
  debug_assert_eq!(input.len(), out.len().strict_mul(subtree_chunks).strict_mul(CHUNK_LEN));

  if threads_total <= 1 || out.len() < 2 {
    hash_power_of_two_subtree_roots_serial(kernel, key_words, flags, base_counter, input, subtree_chunks, out);
    return;
  }

  let threads_total = threads_total.min(out.len()).max(1);
  let out_ptr = SendPtr(out.as_mut_ptr());
  let out_len = out.len();

  rayon::scope(|s| {
    for t in 1..threads_total {
      let (start, end) = thread_range(t, threads_total, out_len);
      if start == end {
        continue;
      }
      let start_chunk = start.strict_mul(subtree_chunks);
      let end_chunk = end.strict_mul(subtree_chunks);
      let input = &input[start_chunk.strict_mul(CHUNK_LEN)..end_chunk.strict_mul(CHUNK_LEN)];
      let counter = base_counter.wrapping_add(start_chunk as u64);

      s.spawn(move |_| {
        run_parallel_task(|| {
          with_subtree_scratch(subtree_chunks, flags, |scratch0, scratch1| {
            // SAFETY: `out_ptr` is valid for `out_len` outputs and this task's
            // range is disjoint from every other task.
            let out = unsafe { slice::from_raw_parts_mut(out_ptr.get().add(start), end.strict_sub(start)) };
            for (i, slot) in out.iter_mut().enumerate() {
              let chunk_offset = i.strict_mul(subtree_chunks);
              let chunk_end = i.strict_add(1).strict_mul(subtree_chunks);
              let chunk_base = counter.wrapping_add(chunk_offset as u64);
              let bytes = &input[chunk_offset.strict_mul(CHUNK_LEN)..chunk_end.strict_mul(CHUNK_LEN)];
              hash_full_chunks_cvs_serial(kernel, key_words, flags, chunk_base, bytes, scratch0);
              *slot = reduce_power_of_two_cvs_in_place(kernel, key_words, flags, scratch0, scratch1);
            }
          });
        });
      });
    }

    let (start, end) = thread_range(0, threads_total, out_len);
    run_parallel_task(|| {
      with_subtree_scratch(subtree_chunks, flags, |scratch0, scratch1| {
        let start_chunk = start.strict_mul(subtree_chunks);
        let counter = base_counter.wrapping_add(start_chunk as u64);
        // SAFETY: disjoint partition for thread 0.
        let out = unsafe { slice::from_raw_parts_mut(out_ptr.get().add(start), end.strict_sub(start)) };
        for (i, slot) in out.iter_mut().enumerate() {
          let chunk_offset = i.strict_mul(subtree_chunks);
          let global_chunk = start.strict_add(i).strict_mul(subtree_chunks);
          let global_chunk_end = start.strict_add(i).strict_add(1).strict_mul(subtree_chunks);
          let chunk_base = counter.wrapping_add(chunk_offset as u64);
          let bytes = &input[global_chunk.strict_mul(CHUNK_LEN)..global_chunk_end.strict_mul(CHUNK_LEN)];
          hash_full_chunks_cvs_serial(kernel, key_words, flags, chunk_base, bytes, scratch0);
          *slot = reduce_power_of_two_cvs_in_place(kernel, key_words, flags, scratch0, scratch1);
        }
      });
    });
  });
}

#[inline(always)]
fn words8_from_le_bytes_32(bytes: &[u8; 32]) -> [u32; 8] {
  if cfg!(target_endian = "little") {
    // SAFETY: `bytes` is exactly 32 bytes, and `read_unaligned` supports the
    // 1-byte alignment of `[u8; 32]`.
    unsafe { ptr::read_unaligned(bytes.as_ptr().cast::<[u32; 8]>()) }
  } else {
    let (words, remainder) = bytes.as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    core::array::from_fn(|i| u32::from_le_bytes(words[i]))
  }
}

#[inline(always)]
fn words16_to_le_bytes_64(words: &[u32; 16]) -> [u8; 64] {
  let mut out = [0u8; 64];
  if cfg!(target_endian = "little") {
    // SAFETY: `words` is exactly 64 bytes, and `out` is exactly 64 bytes.
    unsafe { ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), out.as_mut_ptr(), 64) };
  } else {
    for (idx, word) in words.iter().copied().enumerate() {
      let offset = idx.strict_mul(4);
      out[offset..offset.strict_add(4)].copy_from_slice(&word.to_le_bytes());
    }
  }
  out
}

/// The chunk count of the largest complete subtree that starts at chunk `counter` and fits in
/// `remaining` chunks: the largest power of two that is at most `remaining` and divides `counter`.
#[inline(always)]
fn aligned_subtree_chunks(remaining: usize, counter: u64) -> usize {
  // A zero counter, or one whose lowest set bit exceeds `usize`, does not limit the size.
  let aligned = match usize::try_from(counter.isolate_lowest_one()) {
    Ok(0) | Err(_) => usize::MAX,
    Ok(aligned) => aligned,
  };
  remaining.isolate_highest_one().min(aligned)
}

#[cfg(feature = "parallel")]
#[inline]
fn reduce_power_of_two_chunk_cvs(kernel: Kernel, key_words: [u32; 8], flags: u32, cvs: &[[u32; 8]]) -> [u32; 8] {
  debug_assert!(cvs.len().is_power_of_two());
  debug_assert!(cvs.len() <= 16);

  if cvs.len() == 1 {
    return cvs[0];
  }

  let mut cur = [[0u32; 8]; 16];
  let mut next = [[0u32; 8]; 16];
  cur[..cvs.len()].copy_from_slice(cvs);
  let mut cur_len = cvs.len();

  while cur_len > 1 {
    let pairs = cur_len.strict_div(2);
    debug_assert!(pairs <= 8);
    kernels::parent_cvs_many_from_cvs_inline(
      kernel.id,
      &cur[..2usize.strict_mul(pairs)],
      key_words,
      flags,
      &mut next[..pairs],
    );
    cur[..pairs].copy_from_slice(&next[..pairs]);
    cur_len = pairs;
  }

  let result = cur[0];
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(cur.as_flattened_mut());
    ct::zeroize_words_no_fence(next.as_flattened_mut());
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  result
}

cfg_select! {
  target_endian = "little" => {
    /// Reduce a power-of-2 slice of CVs down to exactly 2 using SIMD parent
    /// compression.  The returned `(left, right)` pair represents the left and
    /// right halves of the subtree.  The final parent compression (which may need
    /// the ROOT flag) is deferred to the caller.
    #[inline]
    fn reduce_subtree_to_pair(
      kernel: Kernel,
      key_words: [u32; 8],
      flags: u32,
      cvs: &mut [[u32; 8]],
    ) -> ([u32; 8], [u32; 8]) {
      let n = cvs.len();
      debug_assert!(n >= 2);
      debug_assert!(n.is_power_of_two());

      if n == 2 {
        return (cvs[0], cvs[1]);
      }

      // Ping-pong reduction: cvs <-> next, halving each iteration.
      // `cvs` is reused as one buffer; `next` is stack-allocated.
      const HALF_MAX: usize = 64;
      let mut next = [[0u32; 8]; HALF_MAX];
      let mut cur_len = n;
      let mut in_next = false; // false = current data is in cvs, true = in next

      while cur_len > 2 {
        let pairs = cur_len.strict_div(2);
        if !in_next {
          kernels::parent_cvs_many_from_cvs_inline(kernel.id, &cvs[..cur_len], key_words, flags, &mut next[..pairs]);
        } else {
          kernels::parent_cvs_many_from_cvs_inline(kernel.id, &next[..cur_len], key_words, flags, &mut cvs[..pairs]);
        }
        in_next = !in_next;
        cur_len = pairs;
      }

      let result = if !in_next { (cvs[0], cvs[1]) } else { (next[0], next[1]) };
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(next.as_flattened_mut());
      }
      result
    }
  }
  _ => {
    #[inline]
    fn reduce_power_of_two_chunk_cvs_bytes(
      kernel: Kernel,
      key_words: [u32; 8],
      flags: u32,
      cvs: &[CvBytes],
    ) -> CvBytes {
      debug_assert!(cvs.len().is_power_of_two());
      debug_assert!(cvs.len() <= 16);

      if cvs.len() == 1 {
        return cvs[0];
      }

      let mut cur = [[0u8; OUT_LEN]; 16];
      let mut next = [[0u8; OUT_LEN]; 16];
      cur[..cvs.len()].copy_from_slice(cvs);
      let mut cur_len = cvs.len();

      while cur_len > 1 {
        let pairs = cur_len.strict_div(2);
        debug_assert!(pairs <= 8);
        kernels::parent_cvs_many_from_bytes_inline(
          kernel.id,
          &cur[..2usize.strict_mul(pairs)],
          key_words,
          flags,
          &mut next[..pairs],
        );
        cur[..pairs].copy_from_slice(&next[..pairs]);
        cur_len = pairs;
      }

      let result = cur[0];
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_no_fence(cur.as_flattened_mut());
        ct::zeroize_no_fence(next.as_flattened_mut());
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      result
    }
  }
}

#[cfg(feature = "parallel")]
#[inline]
fn reduce_power_of_two_chunk_cvs_any(
  kernel: Kernel,
  key_words: [u32; 8],
  flags: u32,
  cvs: &[[u32; 8]],
  threads_total: usize,
) -> [u32; 8] {
  debug_assert!(cvs.len().is_power_of_two());

  if cvs.len() == 1 {
    return cvs[0];
  }
  if cvs.len() <= 16 {
    // The configured small-tree path avoids allocation and thread coordination.
    return reduce_power_of_two_chunk_cvs(kernel, key_words, flags, cvs);
  }

  let threads_total = threads_total.max(1);

  let mut buf0 = alloc::vec![[0u32; 8]; cvs.len().strict_div(2)];
  let mut buf1 = alloc::vec![[0u32; 8]; cvs.len().strict_div(2)];

  enum Cur<'a> {
    Input(&'a [[u32; 8]]),
    Buf0,
    Buf1,
  }

  let mut cur = Cur::Input(cvs);
  let mut cur_len = cvs.len();

  let result = loop {
    let pairs = cur_len.strict_div(2);
    debug_assert!(pairs != 0);

    // Parallelize only levels admitted by the explicit parent-fold threshold.
    //
    // Note: at 1 MiB (1024 chunks), the first reduction level is 512 pairs. If
    // we require a huge minimum here, we'd never parallelize parent folding on
    // common “large input” sizes.
    //
    // The threshold is a manually maintained scheduling policy.
    const MIN_PAIRS_FOR_PARALLEL: usize = 256;

    // Helper: fold one reduction level, parallel (rayon) or serial.
    macro_rules! fold_level {
      ($children:expr, $out:expr) => {
        cfg_select! {
          feature = "parallel" => {
            if threads_total > 1 && pairs >= MIN_PAIRS_FOR_PARALLEL {
              parent_cvs_many_from_cvs_parallel_rayon(kernel, key_words, flags, $children, $out, threads_total);
            } else {
              kernels::parent_cvs_many_from_cvs_inline(kernel.id, $children, key_words, flags, $out);
            }
          }
          _ => {
            kernels::parent_cvs_many_from_cvs_inline(kernel.id, $children, key_words, flags, $out);
          }
        }
      };
    }

    let out0: [u32; 8] = match cur {
      Cur::Input(children) => {
        let out = &mut buf0[..pairs];
        let children = &children[..2usize.strict_mul(pairs)];
        fold_level!(children, out);
        cur = Cur::Buf0;
        out[0]
      }
      Cur::Buf0 => {
        let out = &mut buf1[..pairs];
        let children = &buf0[..2usize.strict_mul(pairs)];
        fold_level!(children, out);
        cur = Cur::Buf1;
        out[0]
      }
      Cur::Buf1 => {
        let out = &mut buf0[..pairs];
        let children = &buf1[..2usize.strict_mul(pairs)];
        fold_level!(children, out);
        cur = Cur::Buf0;
        out[0]
      }
    };

    if pairs == 1 {
      break out0;
    }
    cur_len = pairs;
  };

  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(buf0.as_flattened_mut());
    ct::zeroize_words_no_fence(buf1.as_flattened_mut());
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  result
}

/// Hash complete chunks and one following partial chunk's leading blocks.
///
/// Fills the complete chunks' CVs, then the partial chunk's CV before its last
/// buffered block, and returns that chunk's compressed-block count.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
type PartialLanes = unsafe fn(&[u8], &[u32; 8], u64, u32, &mut [[u32; 8]; 16]) -> u8;

/// NEON hashes all but the last three complete chunks normally, then shares
/// one four-lane pass between those chunks and the partial chunk.
///
/// # Safety
///
/// NEON must be available. `input` must hold 3, 7, 11 or 15 complete chunks
/// followed by 1..=1023 bytes, and `counter` must permit a successor per chunk.
#[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")))]
unsafe fn hash_forest_lanes_neon(
  input: &[u8],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  leaves: &mut [[u32; 8]; 16],
) -> u8 {
  let full_chunks = input.len().strict_div(CHUNK_LEN);
  let prefix_chunks = full_chunks.strict_sub(3);
  let prefix_bytes = prefix_chunks.strict_mul(CHUNK_LEN);
  if prefix_chunks != 0 {
    // SAFETY: the caller establishes NEON and at least `prefix_chunks`
    // complete chunks. `leaves` has more initialized, disjoint CV slots.
    unsafe {
      kernels::hash_many_contiguous_inline(
        kernels::Blake3KernelId::Aarch64Neon,
        input.as_ptr(),
        prefix_chunks,
        key,
        counter,
        flags,
        leaves.as_mut_ptr().cast::<u8>(),
      );
    }
  }
  let tail: &mut [[u32; 8]; 4] = (&mut leaves[prefix_chunks..=full_chunks])
    .try_into()
    .expect("three complete leaves and one partial leaf");
  // SAFETY: the remaining input contains exactly three full chunks and
  // 1..=1023 bytes. The output borrow is disjoint, NEON is available, and the
  // caller's counter bound covers the partial lane and its predecessors.
  unsafe {
    aarch64::hash_chunks_and_partial_neon(
      &input[prefix_bytes..],
      key,
      counter.strict_add(u64::try_from(prefix_chunks).expect("bounded BLAKE3 prefix")),
      flags,
      tail,
    )
  }
}

/// The four-lane NEON pass over one to three complete chunks and their partial chunk.
///
/// # Safety
///
/// As for [`aarch64::hash_chunks_and_partial_neon`].
#[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")))]
unsafe fn hash_tail_lanes_neon(
  input: &[u8],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  leaves: &mut [[u32; 8]; 16],
) -> u8 {
  let lanes: &mut [[u32; 8]; 4] = (&mut leaves[..4]).try_into().expect("four leading leaves");
  // SAFETY: the caller upholds the kernel's contract, and `lanes` borrows only the output.
  unsafe { aarch64::hash_chunks_and_partial_neon(input, key, counter, flags, lanes) }
}

/// One pass that hashes the trailing complete chunks of a final group with its partial chunk.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
#[derive(Clone, Copy)]
struct TailPass {
  lanes: PartialLanes,
  /// Trailing complete chunks that share the pass with the partial chunk.
  whole: u8,
  /// The fewest blocks in the partial chunk for which the pass costs less than serial work.
  min_blocks: u8,
}

/// The pass for each count of complete chunks before a final partial chunk.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
static TAIL_PASSES: crate::backend::cache::OnceCache<[Option<TailPass>; 16]> = crate::backend::cache::OnceCache::new();

/// Chooses how a one-shot input hashes its final group: `full` complete chunks, then a partial chunk
/// of `partial_len` bytes.
///
/// Returns a pass kernel and the number of trailing complete chunks that share its pass with the
/// partial chunk, or `None` when serial work costs less. The remaining chunks take the kernel's
/// `hash_many_contiguous`.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
#[inline]
fn tail_lanes(kernel_id: kernels::Blake3KernelId, full: usize, partial_len: usize) -> Option<(PartialLanes, usize)> {
  let pass_kernel = cfg_select! {
    target_arch = "x86_64" => kernels::Blake3KernelId::X86Avx512,
    _ => kernels::Blake3KernelId::Aarch64Neon,
  };
  if kernel_id != pass_kernel {
    return None;
  }
  let pass = TAIL_PASSES.get_or_init(tail_passes)[full]?;
  (partial_len.div_ceil(BLOCK_LEN) >= usize::from(pass.min_blocks)).then_some((pass.lanes, usize::from(pass.whole)))
}

/// Builds the pass table of this CPU from the cost of each route.
///
/// Costs count one-lane block compressions; a lone chunk costs 16. Bench 49217829512 gives each
/// figure. On AVX-512, a four-lane pass costs 17, and eight and sixteen lanes cost 33 and 45 on
/// Intel but 20 and 22 on Zen 5. On AArch64, the NEON pass costs 35, and a group of four chunks 23
/// with SVE2. A pass leaves the last block of the partial chunk, and the serial route compresses
/// each of its blocks alone.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
#[cold]
fn tail_passes() -> [Option<TailPass>; 16] {
  let caps = crate::platform::caps();
  cfg_select! {
    target_arch = "x86_64" => {
      if !kernels::avx512_partial_lane_available() || !kernels::avx512vl_partial_lane_available() {
        return [None; 16];
      }
      let (eight, sixteen) = if caps.has(crate::platform::caps::x86::AMD_ZEN5) {
        (20, 22)
      } else {
        (33, 45)
      };
      // The assembly splits fewer than 16 chunks into 8, 4, 2 and 1 lanes; two lanes cost a
      // four-lane pass. Fifteen chunks take one sixteen-lane pass.
      let hash_many = |chunks: usize| {
        if chunks == 15 {
          return sixteen;
        }
        [(8, eight), (4, 17), (2, 17), (1, 16)]
          .into_iter()
          .filter(|&(lanes, _)| chunks & lanes != 0)
          .fold(0usize, |total, (_, cost)| total.strict_add(cost))
      };
      let passes: [(PartialLanes, usize, usize); 3] = [
        (x86_64::avx512::hash_chunks_and_partial4_avx512vl, 4, 17),
        (x86_64::avx512::hash_chunks_and_partial8_avx512vl, 8, eight),
        (x86_64::avx512::hash_chunks_and_partial16, 16, sixteen),
      ];
    }
    _ => {
      let group = if cfg!(target_os = "linux") && caps.has(crate::platform::caps::aarch64::SVE2) {
        23
      } else {
        35
      };
      // Groups of four take the four-chunk kernel, and each remaining chunk runs alone.
      let hash_many = |chunks: usize| {
        chunks
          .strict_div(4)
          .strict_mul(group)
          .strict_add(chunks.strict_rem(4).strict_mul(16))
      };
      let passes: [(PartialLanes, usize, usize); 1] = [(hash_tail_lanes_neon, 4, 35)];
    }
  }
  core::array::from_fn(|full| {
    let mut best: Option<(usize, PartialLanes, usize)> = None;
    for (lanes, width, cost) in passes {
      for whole in [full.strict_rem(width), full.min(width.strict_sub(1))] {
        let total = hash_many(full.strict_sub(whole)).strict_add(cost).strict_add(1);
        if whole != 0 && best.is_none_or(|(least, ..)| total < least) {
          best = Some((total, lanes, whole));
        }
      }
    }
    let (total, lanes, whole) = best?;
    // The pass wins when the serial route's blocks exceed its extra cost. A pass that costs no more
    // than the complete chunks alone wins for any partial chunk, so the difference clamps at zero.
    let min_blocks = total.saturating_sub(hash_many(full)).strict_add(1);
    Some(TailPass {
      lanes,
      whole: u8::try_from(whole).expect("BLAKE3 pass lanes fit in u8"),
      min_blocks: u8::try_from(min_blocks)
        .ok()
        .filter(|&blocks| usize::from(blocks) <= CHUNK_LEN / BLOCK_LEN)?,
    })
  })
}

#[cfg(not(target_endian = "little"))]
#[inline]
fn add_chunk_cvs_batched_bytes(
  kernel: Kernel,
  stack: &mut [MaybeUninit<[u32; 8]>; CV_STACK_LEN],
  stack_len: &mut usize,
  base_counter: u64,
  cvs: &[CvBytes],
  key_words: [u32; 8],
  flags: u32,
) {
  if cvs.is_empty() {
    return;
  }

  debug_assert!(cvs.len() <= 16);

  #[inline]
  fn push_stack(stack: &mut [MaybeUninit<[u32; 8]>; CV_STACK_LEN], len: &mut usize, cv: [u32; 8]) {
    stack[*len].write(cv);
    *len = len.strict_add(1);
  }

  #[inline]
  fn pop_stack(stack: &mut [MaybeUninit<[u32; 8]>; CV_STACK_LEN], len: &mut usize) -> [u32; 8] {
    *len = len.strict_sub(1);
    // SAFETY: `len` tracks the number of initialized entries.
    unsafe { stack[*len].assume_init_read() }
  }

  let mut offset = 0usize;
  let mut chunk_counter = base_counter;

  while offset < cvs.len() {
    let remaining = cvs.len().strict_sub(offset);
    let size = aligned_subtree_chunks(remaining, chunk_counter);
    debug_assert!(size.is_power_of_two());

    let subtree_cv_bytes =
      reduce_power_of_two_chunk_cvs_bytes(kernel, key_words, flags, &cvs[offset..offset.strict_add(size)]);
    let subtree_cv = words8_from_le_bytes_32(&subtree_cv_bytes);
    chunk_counter = chunk_counter.wrapping_add(size as u64);

    // Merge this subtree into the global stack. Because `size` is a power of two
    // that divides `base_counter + offset`, there are no pending nodes below
    // this subtree's level, and popping proceeds in correct level order.
    let level = size.trailing_zeros();
    let mut total = chunk_counter >> level;
    let mut cv = subtree_cv;
    while total & 1 == 0 {
      cv = kernels::parent_cv_inline(kernel.id, pop_stack(stack, stack_len), cv, key_words, flags);
      total >>= 1;
    }
    push_stack(stack, stack_len, cv);

    offset = offset.strict_add(size);
  }
}

#[inline(always)]
fn first_8_words(words: [u32; 16]) -> [u32; 8] {
  [
    words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7],
  ]
}

// Keep the unrolled rounds out of tiny one-shot callers.
#[inline(never)]
const fn compress_cv_portable(
  chaining_value: &[u32; 8],
  block_words: &[u32; 16],
  counter: u64,
  block_len: u32,
  flags: u32,
) -> [u32; 8] {
  let state = compress_pre(chaining_value, block_words, counter, block_len, flags);
  [
    state[0] ^ state[8],
    state[1] ^ state[9],
    state[2] ^ state[10],
    state[3] ^ state[11],
    state[4] ^ state[12],
    state[5] ^ state[13],
    state[6] ^ state[14],
    state[7] ^ state[15],
  ]
}

#[inline(always)]
const fn words8_to_le_bytes(words: &[u32; 8]) -> [u8; OUT_LEN] {
  let mut out = [0u8; OUT_LEN];
  if cfg!(target_endian = "little") {
    // SAFETY: `words` is 8 u32s = 32 bytes, and `out` is 32 bytes.
    unsafe { ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), out.as_mut_ptr(), OUT_LEN) };
  } else {
    let (chunks, _) = out.as_chunks_mut::<4>();
    let mut i = 0;
    while i < words.len() {
      chunks[i] = words[i].to_le_bytes();
      i = i.strict_add(1);
    }
  }
  out
}

/// Caller-owned intermediates of [`chunk_words_portable`], so keyed
/// runtime callers can clear them after use.
///
/// `final_block` comes first in a 16-byte-aligned layout, so its clearing loop
/// has a compile-time alignment: no byte-count derived from the stack address.
#[repr(C, align(16))]
struct OneChunkScratch {
  final_block: [u8; BLOCK_LEN],
  block_words: [u32; 16],
  cv: [u32; 8],
}

impl OneChunkScratch {
  const ZERO: Self = Self {
    final_block: [0; BLOCK_LEN],
    block_words: [0; 16],
    cv: [0; 8],
  };
}

/// Portable root words of an input of at most one chunk.
///
/// Const so `Blake3::digest_const` and the keyed and derive-key runtime
/// portable one-shot paths run the same code. Every intermediate lives in
/// `scratch`, which those runtime callers clear. Inlining avoids an
/// out-of-line call on scratch in memory.
#[inline(always)]
const fn one_chunk_root_words_portable(
  key_words: &[u32; 8],
  flags: u32,
  input: &[u8],
  scratch: &mut OneChunkScratch,
) -> [u32; 8] {
  chunk_words_portable(key_words, flags, 0, input, ROOT, scratch)
}

/// A chunk CV, or root words when `output_flags` includes `ROOT`.
/// Only the last block receives `output_flags`; every block uses the chunk counter.
#[inline(always)]
const fn chunk_words_portable(
  key_words: &[u32; 8],
  flags: u32,
  chunk_counter: u64,
  input: &[u8],
  output_flags: u32,
  scratch: &mut OneChunkScratch,
) -> [u32; 8] {
  assert!(input.len() <= CHUNK_LEN);
  // Every block but the last is full; an empty input is one empty final block.
  let full_blocks = input.len().saturating_sub(1).strict_div(BLOCK_LEN);
  let (blocks, _) = input.as_chunks::<BLOCK_LEN>();

  scratch.cv = *key_words;
  let mut i = 0;
  while i < full_blocks {
    scratch.block_words = portable::block_words(&blocks[i]);
    let start = if i == 0 { CHUNK_START } else { 0 };
    scratch.cv = compress_cv_portable(
      &scratch.cv,
      &scratch.block_words,
      chunk_counter,
      BLOCK_LEN_U32,
      flags | start,
    );
    i = i.strict_add(1);
  }

  let (_, tail) = input.split_at(full_blocks.strict_mul(BLOCK_LEN));
  // A full final block is read in place; only a partial one needs padding.
  if let ([block], []) = tail.as_chunks::<BLOCK_LEN>() {
    scratch.block_words = portable::block_words(block);
  } else {
    scratch.final_block = [0; BLOCK_LEN];
    let (padded, _) = scratch.final_block.split_at_mut(tail.len());
    padded.copy_from_slice(tail);
    scratch.block_words = portable::block_words(&scratch.final_block);
  }
  #[expect(
    clippy::cast_possible_truncation,
    reason = "the final block holds at most BLOCK_LEN bytes"
  )]
  let block_len = tail.len() as u32;
  let start = if full_blocks == 0 { CHUNK_START } else { 0 };
  compress_cv_portable(
    &scratch.cv,
    &scratch.block_words,
    chunk_counter,
    block_len,
    flags | start | CHUNK_END | output_flags,
  )
}

/// Runtime portable one-chunk digest; clears the scratch in keyed modes.
#[inline]
#[must_use]
fn digest_one_chunk_root_words_portable(key_words: &[u32; 8], flags: u32, input: &[u8]) -> [u32; 8] {
  let mut scratch = OneChunkScratch::ZERO;
  let output = one_chunk_root_words_portable(key_words, flags, input, &mut scratch);
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(&mut scratch.cv);
    ct::zeroize_words_no_fence(&mut scratch.block_words);
    ct::zeroize_no_fence(&mut scratch.final_block);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  output
}

#[derive(Clone)]
struct OutputState {
  kernel_id: kernels::Blake3KernelId,
  input_chaining_value: [u32; 8],
  block_words: [u32; 16],
  counter: u64,
  block_len: u32,
  flags: u32,
}

impl Drop for OutputState {
  fn drop(&mut self) {
    if self.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) == 0 {
      return;
    }
    ct::zeroize_words_no_fence(&mut self.input_chaining_value);
    ct::zeroize_words_no_fence(&mut self.block_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl OutputState {
  #[inline]
  fn chaining_value(&self) -> [u32; 8] {
    first_8_words(kernels::compress_block_inline(
      self.kernel_id,
      &self.input_chaining_value,
      &self.block_words,
      self.counter,
      self.block_len,
      self.flags,
    ))
  }

  #[inline]
  fn root_hash_words(&self) -> [u32; 8] {
    first_8_words(kernels::compress_block_inline(
      self.kernel_id,
      &self.input_chaining_value,
      &self.block_words,
      0,
      self.block_len,
      self.flags | ROOT,
    ))
  }

  #[inline]
  fn root_hash_bytes(&self) -> [u8; OUT_LEN] {
    let mut words = self.root_hash_words();
    let digest = words8_to_le_bytes(&words);
    if self.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut words);
    }
    digest
  }

  #[inline]
  fn into_root_emit_state(self) -> RootEmitState {
    RootEmitState {
      kernel_id: self.kernel_id,
      input_chaining_value: self.input_chaining_value,
      block_bytes: words16_to_le_bytes_64(&self.block_words),
      counter: self.counter,
      block_len: u8::try_from(self.block_len).expect("BLAKE3 block length fits in u8"),
      flags: u8::try_from(self.flags).expect("BLAKE3 flags fit in u8"),
    }
  }
}

#[derive(Clone)]
struct RootEmitState {
  input_chaining_value: [u32; 8],
  block_bytes: [u8; BLOCK_LEN],
  counter: u64,
  block_len: u8,
  flags: u8,
  kernel_id: kernels::Blake3KernelId,
}

impl Drop for RootEmitState {
  fn drop(&mut self) {
    if u32::from(self.flags) & (KEYED_HASH | DERIVE_KEY_MATERIAL) == 0 {
      return;
    }
    ct::zeroize_words_no_fence(&mut self.input_chaining_value);
    ct::zeroize_no_fence(&mut self.block_bytes);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl RootEmitState {
  #[inline]
  fn from_parent(
    kernel_id: kernels::Blake3KernelId,
    mut left_child_cv: [u32; 8],
    mut right_child_cv: [u32; 8],
    mut key_words: [u32; 8],
    flags: u32,
  ) -> Self {
    let mut block_bytes = [0u8; BLOCK_LEN];
    block_bytes[..OUT_LEN].copy_from_slice(&words8_to_le_bytes(&left_child_cv));
    block_bytes[OUT_LEN..].copy_from_slice(&words8_to_le_bytes(&right_child_cv));
    let state = Self {
      kernel_id,
      input_chaining_value: key_words,
      block_bytes,
      counter: 0,
      block_len: u8::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u8"),
      flags: u8::try_from(PARENT | flags).expect("BLAKE3 flags fit in u8"),
    };
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words_no_fence(&mut left_child_cv);
      ct::zeroize_words_no_fence(&mut right_child_cv);
      ct::zeroize_words_no_fence(&mut key_words);
      ct::zeroize_no_fence(&mut block_bytes);
      core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
    state
  }

  #[inline]
  fn emit_one_block(&self, out: &mut [u8; OUTPUT_BLOCK_LEN]) {
    kernels::root_output_block_bytes(
      self.kernel_id,
      &self.input_chaining_value,
      &self.block_bytes,
      self.counter,
      u32::from(self.block_len),
      u32::from(self.flags) | ROOT,
      out,
    );
  }

  #[inline]
  fn emit_root_hash_prefix(&self, offset: usize, out: &mut [u8]) {
    debug_assert_eq!(
      self.counter, 0,
      "digest prefix fast path only applies to the first output block"
    );
    debug_assert!(offset <= OUT_LEN);
    debug_assert!(offset.strict_add(out.len()) <= OUT_LEN);

    let mut block = [0u8; OUTPUT_BLOCK_LEN];
    self.emit_one_block(&mut block);
    out.copy_from_slice(&block[offset..offset.strict_add(out.len())]);
    if u32::from(self.flags) & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize(&mut block);
    }
  }

  #[inline]
  fn emit_blocks_into(&self, out: &mut [u8]) {
    kernels::root_output_blocks_from_block_bytes_into_inline(
      self.kernel_id,
      &self.input_chaining_value,
      &self.block_bytes,
      self.counter,
      u32::from(self.block_len),
      u32::from(self.flags) | ROOT,
      out,
    );
  }
}

#[inline]
fn compress_node_chaining_value(
  kernel_id: kernels::Blake3KernelId,
  mut input_chaining_value: [u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
) -> [u32; 8] {
  let mut block_words = portable::block_words(block);
  let output = first_8_words(kernels::compress_block_inline(
    kernel_id,
    &input_chaining_value,
    &block_words,
    counter,
    block_len,
    flags,
  ));
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(&mut input_chaining_value);
    ct::zeroize_words_no_fence(&mut block_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  output
}

#[derive(Clone)]
struct ChunkState {
  kernel_id: kernels::Blake3KernelId,
  chaining_value: [u32; 8],
  chunk_counter: u64,
  block: [u8; BLOCK_LEN],
  block_len: u8,
  blocks_compressed: u8,
  flags: u32,
}

impl Drop for ChunkState {
  fn drop(&mut self) {
    if self.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) == 0 {
      return;
    }
    ct::zeroize_words_no_fence(&mut self.chaining_value);
    ct::zeroize_no_fence(&mut self.block);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl ChunkState {
  #[inline]
  fn new(mut key_words: [u32; 8], chunk_counter: u64, flags: u32, kernel_id: kernels::Blake3KernelId) -> Self {
    let state = Self {
      kernel_id,
      chaining_value: key_words,
      chunk_counter,
      block: [0u8; BLOCK_LEN],
      block_len: 0,
      blocks_compressed: 0,
      flags,
    };
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut key_words);
    }
    state
  }

  #[inline]
  fn len(&self) -> usize {
    BLOCK_LEN
      .strict_mul(usize::from(self.blocks_compressed))
      .strict_add(usize::from(self.block_len))
  }

  #[inline]
  fn start_flag(&self) -> u32 {
    if self.blocks_compressed == 0 { CHUNK_START } else { 0 }
  }

  #[inline]
  fn absorb_exact_one_chunk_fallback(&mut self, input: &[u8]) {
    debug_assert_eq!(self.blocks_compressed, 0);
    debug_assert_eq!(self.block_len, 0);
    debug_assert_eq!(input.len(), CHUNK_LEN);

    kernels::chunk_compress_blocks_inline(
      self.kernel_id,
      &mut self.chaining_value,
      self.chunk_counter,
      self.flags,
      &mut self.blocks_compressed,
      &input[..CHUNK_LEN.strict_sub(BLOCK_LEN)],
    );
    debug_assert_eq!(self.blocks_compressed, 15);
    self.block.copy_from_slice(&input[CHUNK_LEN.strict_sub(BLOCK_LEN)..]);
    self.block_len = u8::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u8");
  }

  #[inline]
  fn absorb_exact_one_chunk(&mut self, input: &[u8]) {
    debug_assert_eq!(self.blocks_compressed, 0);
    debug_assert_eq!(self.block_len, 0);
    debug_assert_eq!(input.len(), CHUNK_LEN);
    let key = self.chaining_value;
    let (cv, last_block) = absorb_exact_one_chunk_state(self.kernel_id, input, key, self.chunk_counter, self.flags);
    self.chaining_value = cv;
    self.block = last_block;
    self.block_len = u8::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u8");
    self.blocks_compressed = 15;
  }

  #[inline]
  fn update(&mut self, input: &[u8]) {
    debug_assert!(!input.is_empty(), "caller checks for empty input");

    // Fast path A: buffer input into an empty block at any blocks_compressed.
    if self.block_len == 0 {
      if input.len() <= BLOCK_LEN {
        self.block[..input.len()].copy_from_slice(input);
        self.block_len = u8::try_from(input.len()).expect("BLAKE3 buffered block length fits in u8");
        return;
      }

      // Exact full-chunk fast path (only pristine state).
      if self.blocks_compressed == 0 && input.len() == CHUNK_LEN {
        if self.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) == 0 && should_use_exact_one_chunk_fast_path(self.kernel_id)
        {
          self.absorb_exact_one_chunk(input);
          return;
        }

        self.absorb_exact_one_chunk_fallback(input);
        return;
      }
    }

    // Fast path B: compress full buffered block, buffer the incoming one.
    // Calls assembly directly, bypassing the multi-block wrappers and their
    // #[target_feature] boundaries. This matches the official blake3 crate's
    // call depth: one match + one extern "C" assembly call.
    if usize::from(self.block_len) == BLOCK_LEN && self.blocks_compressed < 15 && input.len() == BLOCK_LEN {
      let start = if self.blocks_compressed == 0 { CHUNK_START } else { 0 };
      // SAFETY: kernel_id was validated at construction to match available CPU features.
      unsafe {
        kernels::compress_block_asm_inline(
          self.kernel_id,
          &mut self.chaining_value,
          &self.block,
          self.chunk_counter,
          self.flags | start,
        );
      }
      self.blocks_compressed = self.blocks_compressed.strict_add(1);
      self.block.copy_from_slice(input);
      // block_len stays BLOCK_LEN — no zero-fill needed
      return;
    }

    self.update_general(input);
  }

  fn update_general(&mut self, mut input: &[u8]) {
    // Phase 1: if we already have a buffered (partial or full) block, fill it
    // (or, if it's already full, compress it) before touching the caller
    // slice. This keeps the hot "many full blocks" path branch-light.
    if self.block_len != 0 {
      let want = BLOCK_LEN.strict_sub(usize::from(self.block_len));
      let take = min(want, input.len());
      self.block[usize::from(self.block_len)..][..take].copy_from_slice(&input[..take]);
      self.block_len = self
        .block_len
        .strict_add(u8::try_from(take).expect("BLAKE3 buffered byte count fits in u8"));
      input = &input[take..];

      // If the caller ended mid-block, we're done. Note that this also covers
      // the (rare) case where we just filled the final block of a chunk
      // (blocks_compressed == 15), in which case the full block must remain
      // buffered until output().
      if input.is_empty() {
        return;
      }

      if usize::from(self.block_len) == BLOCK_LEN {
        debug_assert!(
          self.blocks_compressed < 15,
          "last chunk block stays buffered until output()"
        );
        let start = if self.blocks_compressed == 0 { CHUNK_START } else { 0 };
        // SAFETY: kernel_id was validated at construction to match available CPU features.
        unsafe {
          kernels::compress_block_asm_inline(
            self.kernel_id,
            &mut self.chaining_value,
            &self.block,
            self.chunk_counter,
            self.flags | start,
          );
        }
        self.blocks_compressed = self.blocks_compressed.strict_add(1);
        self.block_len = 0;
        self.block = [0u8; BLOCK_LEN];
      }
    }

    // Phase 2: we are block-aligned. Compress as many full blocks as possible
    // directly from the caller slice, leaving exactly one full block buffered
    // when the caller ends on a block boundary.
    debug_assert_eq!(self.block_len, 0);
    while !input.is_empty() {
      // Once we've compressed 15 blocks, the final block stays buffered.
      if self.blocks_compressed == 15 {
        debug_assert!(input.len() <= BLOCK_LEN);
        self.block[..input.len()].copy_from_slice(input);
        self.block_len = u8::try_from(input.len()).expect("BLAKE3 buffered block length fits in u8");
        return;
      }

      let full_blocks = input.len().strict_div(BLOCK_LEN);
      if full_blocks != 0 {
        let max_blocks = 15usize.strict_sub(usize::from(self.blocks_compressed));
        let mut blocks_to_compress = full_blocks.min(max_blocks);

        // If we'd consume the entire input as full blocks, leave one block
        // buffered so finalize can apply CHUNK_END if the caller stops here.
        if input.len().is_multiple_of(BLOCK_LEN) && blocks_to_compress == full_blocks && blocks_to_compress > 0 {
          blocks_to_compress = blocks_to_compress.strict_sub(1);
        }

        if blocks_to_compress != 0 {
          let bytes = blocks_to_compress.strict_mul(BLOCK_LEN);
          let (block_slices, _) = input[..bytes].as_chunks::<BLOCK_LEN>();
          for block_bytes in block_slices {
            let start = if self.blocks_compressed == 0 { CHUNK_START } else { 0 };
            // SAFETY: kernel_id was validated at construction to match available CPU features.
            unsafe {
              kernels::compress_block_asm_inline(
                self.kernel_id,
                &mut self.chaining_value,
                block_bytes,
                self.chunk_counter,
                self.flags | start,
              );
            }
            self.blocks_compressed = self.blocks_compressed.strict_add(1);
          }
          input = &input[bytes..];
          continue;
        }
      }

      // Remainder: buffer <= 64 bytes and return.
      let take = min(BLOCK_LEN, input.len());
      self.block[..take].copy_from_slice(&input[..take]);
      self.block_len = u8::try_from(take).expect("BLAKE3 buffered block length fits in u8");
      return;
    }
  }

  #[inline]
  fn output_chaining_value(&self) -> [u32; 8] {
    compress_node_chaining_value(
      self.kernel_id,
      self.chaining_value,
      &self.block,
      self.chunk_counter,
      u32::from(self.block_len),
      self.flags | self.start_flag() | CHUNK_END,
    )
  }

  #[inline]
  fn root_emit_state(&self) -> RootEmitState {
    debug_assert_eq!(
      self.chunk_counter, 0,
      "single-message frontier root emit state must be chunk-counter zero"
    );
    RootEmitState {
      kernel_id: self.kernel_id,
      input_chaining_value: self.chaining_value,
      block_bytes: self.block,
      counter: self.chunk_counter,
      block_len: self.block_len,
      flags: u8::try_from(self.flags | self.start_flag() | CHUNK_END).expect("BLAKE3 flags fit in u8"),
    }
  }

  #[inline]
  fn output(&self) -> OutputState {
    OutputState {
      kernel_id: self.kernel_id,
      input_chaining_value: self.chaining_value,
      block_words: portable::block_words(&self.block),
      counter: self.chunk_counter,
      block_len: u32::from(self.block_len),
      flags: self.flags | self.start_flag() | CHUNK_END,
    }
  }
}

#[inline]
fn absorb_exact_one_chunk_state(
  kernel_id: kernels::Blake3KernelId,
  input: &[u8],
  key: [u32; 8],
  counter: u64,
  flags: u32,
) -> ([u32; 8], [u8; BLOCK_LEN]) {
  debug_assert_eq!(input.len(), CHUNK_LEN);

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    let (prefix_blocks, remainder) = input[..CHUNK_LEN.strict_sub(BLOCK_LEN)].as_chunks::<BLOCK_LEN>();
    debug_assert!(remainder.is_empty());

    match kernel_id {
      kernels::Blake3KernelId::X86Sse41 | kernels::Blake3KernelId::X86Avx2 => {
        let mut cv = key;
        for (idx, block) in prefix_blocks.iter().enumerate() {
          let block_flags = flags | if idx == 0 { CHUNK_START } else { 0 };
          // SAFETY: dispatch validates SSE4.1 for both kernels, and `block` is a
          // readable 64-byte buffer.
          unsafe {
            x86_64::compress_in_place_sse41_bytes(
              &mut cv,
              block.as_ptr(),
              counter,
              u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
              block_flags,
            )
          };
        }
        let mut last_block = [0u8; BLOCK_LEN];
        last_block.copy_from_slice(&input[CHUNK_LEN.strict_sub(BLOCK_LEN)..]);
        return (cv, last_block);
      }
      kernels::Blake3KernelId::X86Avx512 => {
        let mut cv = key;
        for (idx, block) in prefix_blocks.iter().enumerate() {
          let block_flags = flags | if idx == 0 { CHUNK_START } else { 0 };
          cfg_select! {
            any(target_os = "linux", target_os = "macos", target_os = "windows") => {{
              // SAFETY: dispatch validates AVX-512 availability, and `block` is a
              // readable 64-byte buffer.
              unsafe {
                x86_64::asm::compress_in_place_avx512_mut(
                  &mut cv,
                  block.as_ptr(),
                  counter,
                  u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
                  block_flags,
                )
              };
            }}
            _ => {{
              // SAFETY: dispatch validates AVX-512 availability, and `block` is a
              // readable 64-byte buffer.
              unsafe {
                x86_64::compress_in_place_avx512_bytes(
                  &mut cv,
                  block.as_ptr(),
                  counter,
                  u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
                  block_flags,
                )
              };
            }}
          }
        }
        let mut last_block = [0u8; BLOCK_LEN];
        last_block.copy_from_slice(&input[CHUNK_LEN.strict_sub(BLOCK_LEN)..]);
        return (cv, last_block);
      }
      _ => {}
    }
  }

  #[cfg(target_arch = "aarch64")]
  {
    if kernel_id == kernels::Blake3KernelId::Aarch64Neon {
      let mut cv = [0u32; 8];
      let mut last_block = [0u8; BLOCK_LEN];

      // SAFETY: the caller only uses this path for the selected NEON kernel,
      // and `input` is exactly one full chunk.
      unsafe {
        aarch64::chunk_state_one_chunk_aarch64_out(
          input.as_ptr(),
          &key,
          counter,
          flags,
          cv.as_mut_ptr(),
          last_block.as_mut_ptr(),
        );
      }

      return (cv, last_block);
    }
  }

  let mut cv = key;
  let mut blocks_compressed = 0u8;
  kernels::chunk_compress_blocks_inline(
    kernel_id,
    &mut cv,
    counter,
    flags,
    &mut blocks_compressed,
    &input[..CHUNK_LEN.strict_sub(BLOCK_LEN)],
  );
  debug_assert_eq!(blocks_compressed, 15);
  let mut last_block = [0u8; BLOCK_LEN];
  last_block.copy_from_slice(&input[CHUNK_LEN.strict_sub(BLOCK_LEN)..]);
  (cv, last_block)
}

#[inline]
fn should_use_exact_one_chunk_fast_path(_kernel_id: kernels::Blake3KernelId) -> bool {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if matches!(
      _kernel_id,
      kernels::Blake3KernelId::X86Sse41 | kernels::Blake3KernelId::X86Avx2 | kernels::Blake3KernelId::X86Avx512
    ) {
      return true;
    }
  }

  #[cfg(target_arch = "aarch64")]
  {
    if _kernel_id == kernels::Blake3KernelId::Aarch64Neon {
      return true;
    }
  }

  false
}

#[inline]
fn parent_output(
  kernel_id: kernels::Blake3KernelId,
  mut left_child_cv: [u32; 8],
  mut right_child_cv: [u32; 8],
  mut key_words: [u32; 8],
  flags: u32,
) -> OutputState {
  let mut block_words = [0u32; 16];
  block_words[..8].copy_from_slice(&left_child_cv);
  block_words[8..].copy_from_slice(&right_child_cv);
  let output = OutputState {
    kernel_id,
    input_chaining_value: key_words,
    block_words,
    counter: 0,
    block_len: u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
    flags: PARENT | flags,
  };
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(&mut left_child_cv);
    ct::zeroize_words_no_fence(&mut right_child_cv);
    ct::zeroize_words_no_fence(&mut key_words);
    ct::zeroize_words_no_fence(&mut block_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  output
}

#[inline]
fn single_chunk_output(
  kernel: Kernel,
  mut key_words: [u32; 8],
  chunk_counter: u64,
  flags: u32,
  input: &[u8],
) -> OutputState {
  debug_assert!(input.len() <= CHUNK_LEN);

  // aarch64 fast path for a full chunk.
  //
  // This is used by oneshot XOF (and any other oneshot path that needs an OutputState)
  // to avoid per-block compression for 1024B inputs.
  #[cfg(target_arch = "aarch64")]
  {
    if kernel.id == kernels::Blake3KernelId::Aarch64Neon && input.len() == CHUNK_LEN {
      let mut cv_words = [0u32; 8];
      let mut last_block = [0u8; BLOCK_LEN];

      // SAFETY: `input` is exactly one full chunk, and this kernel is only selected
      // when its required CPU features are available.
      unsafe {
        aarch64::chunk_state_one_chunk_aarch64_out(
          input.as_ptr(),
          &key_words,
          chunk_counter,
          flags,
          cv_words.as_mut_ptr(),
          last_block.as_mut_ptr(),
        );
      }

      let mut block_words = portable::block_words(&last_block);
      let output = OutputState {
        kernel_id: kernel.id,
        input_chaining_value: cv_words,
        block_words,
        counter: chunk_counter,
        block_len: u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
        flags: flags | CHUNK_END,
      };
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut cv_words);
        ct::zeroize_no_fence(&mut last_block);
        ct::zeroize_words_no_fence(&mut block_words);
        ct::zeroize_words_no_fence(&mut key_words);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      return output;
    }
  }

  // We always emit an OutputState for the last chunk block, even when the
  // input is empty (which is treated as a single, 0-length block).
  let blocks = core::cmp::max(1usize, input.len().div_ceil(BLOCK_LEN));
  let (full_blocks, last_len) = if input.is_empty() {
    (0usize, 0usize)
  } else if input.len().is_multiple_of(BLOCK_LEN) {
    (blocks.strict_sub(1), BLOCK_LEN)
  } else {
    (blocks.strict_sub(1), input.len().strict_rem(BLOCK_LEN))
  };

  let mut chaining_value = key_words;
  let mut blocks_compressed: u8 = 0;
  let full_bytes = full_blocks.strict_mul(BLOCK_LEN);
  (kernel.chunk_compress_blocks)(
    &mut chaining_value,
    chunk_counter,
    flags,
    &mut blocks_compressed,
    &input[..full_bytes],
  );

  let mut block_words = if cfg!(target_endian = "little") {
    let mut out = [0u32; 16];
    if !input.is_empty() {
      let offset = full_blocks.strict_mul(BLOCK_LEN);
      // SAFETY: `out` is 64 bytes, and `last_len <= 64`.
      unsafe {
        ptr::copy_nonoverlapping(input.as_ptr().add(offset), out.as_mut_ptr().cast::<u8>(), last_len);
      }
    }
    out
  } else {
    let mut last_block = [0u8; BLOCK_LEN];
    if !input.is_empty() {
      let offset = full_blocks.strict_mul(BLOCK_LEN);
      last_block[..last_len].copy_from_slice(&input[offset..offset.strict_add(last_len)]);
    }
    let block_words = portable::block_words(&last_block);
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize(&mut last_block);
    }
    block_words
  };
  let start = if blocks_compressed == 0 { CHUNK_START } else { 0 };

  let output = OutputState {
    kernel_id: kernel.id,
    input_chaining_value: chaining_value,
    block_words,
    counter: chunk_counter,
    block_len: u32::try_from(last_len).expect("BLAKE3 block length fits in u32"),
    flags: flags | start | CHUNK_END,
  };
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(&mut chaining_value);
    ct::zeroize_words_no_fence(&mut block_words);
    ct::zeroize_words_no_fence(&mut key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  output
}

/// CVs that one leaf group adds to a [`OneshotTree`], and pairs that one full-width parent batch
/// compresses.
const TREE_GROUP: usize = 16;
/// Buffered levels of a [`OneshotTree`]. A full top level closes a block of 1,024 chunks.
const TREE_LEVELS: usize = 6;

/// Reduces the chunk chaining values of one input to its BLAKE3 root with full-width parent batches.
///
/// Level `j` holds the CVs of complete, aligned subtrees of `2^j` chunks. When a level holds two
/// groups, one call compresses its sixteen pairs into the next level. A full top level closes one
/// block of 1,024 chunks onto `blocks`, a binary counter of block CVs.
///
/// At the end, each level compresses its adjacent pairs from the left and carries an odd last CV
/// up unchanged. This reproduces the left-complete BLAKE3 tree: each level starts at an even
/// subtree index, so its pairs are the pairs of the tree. Only the levels next to the root use
/// narrow batches, as in a recursive split of the input.
///
/// A slot is initialized on its first use, so a short input does not fill 8 KiB of storage.
struct OneshotTree {
  kernel_id: kernels::Blake3KernelId,
  key_words: [u32; 8],
  flags: u32,
  levels: [[MaybeUninit<CvBytes>; 2 * TREE_GROUP]; TREE_LEVELS],
  lens: [usize; TREE_LEVELS],
  /// The initialized prefix of each level. Secret modes clear it.
  written: [usize; TREE_LEVELS],
  blocks: [MaybeUninit<CvBytes>; CV_STACK_LEN],
  blocks_len: usize,
  /// The initialized prefix of `blocks`. Secret modes clear it.
  blocks_written: usize,
  closed_blocks: u64,
}

impl Drop for OneshotTree {
  fn drop(&mut self) {
    if !self.secret() {
      return;
    }
    for (level, written) in self.levels.iter_mut().zip(self.written) {
      // SAFETY: the first `written` slots of each level are initialized.
      ct::zeroize_no_fence(unsafe { level[..written].assume_init_mut() }.as_flattened_mut());
    }
    // SAFETY: the first `blocks_written` block slots are initialized.
    ct::zeroize_no_fence(unsafe { self.blocks[..self.blocks_written].assume_init_mut() }.as_flattened_mut());
    ct::zeroize_words_no_fence(&mut self.key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl OneshotTree {
  #[inline]
  fn new(kernel_id: kernels::Blake3KernelId, key_words: [u32; 8], flags: u32) -> Self {
    Self {
      kernel_id,
      key_words,
      flags,
      levels: [const { [const { MaybeUninit::uninit() }; 2 * TREE_GROUP] }; TREE_LEVELS],
      lens: [0; TREE_LEVELS],
      written: [0; TREE_LEVELS],
      blocks: [const { MaybeUninit::uninit() }; CV_STACK_LEN],
      blocks_len: 0,
      blocks_written: 0,
      closed_blocks: 0,
    }
  }

  /// Keyed and derive-key CVs depend on the key, so these modes clear each copy.
  #[inline]
  fn secret(&self) -> bool {
    self.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0
  }

  /// Returns the CV in slot `index` of `level`, which must be below its length.
  #[inline]
  fn cv(&self, level: usize, index: usize) -> [u32; 8] {
    assert!(index < self.lens[level]);
    // SAFETY: each slot below the length of its level is initialized.
    words8_from_le_bytes_32(unsafe { self.levels[level][index].assume_init_ref() })
  }

  /// Returns the root output of `input`, which holds more than one chunk.
  fn root_output(&mut self, kernel: Kernel, input: &[u8]) -> OutputState {
    debug_assert_eq!(kernel.id, self.kernel_id);
    let chunks = input.len().div_ceil(CHUNK_LEN);
    debug_assert!(chunks >= 2);
    // Every group but the last ends before the last chunk, so its parents never form the root.
    let groups = chunks.strict_sub(1).strict_div(TREE_GROUP);
    let group_bytes = TREE_GROUP.strict_mul(CHUNK_LEN);
    for (group, bytes) in input.chunks_exact(group_bytes).take(groups).enumerate() {
      let counter = u64::try_from(group.strict_mul(TREE_GROUP)).expect("BLAKE3 chunk counter fits in u64");
      self.hash_chunks(kernel, bytes, TREE_GROUP, counter);
      self.carry_full_levels();
    }

    let first = groups.strict_mul(TREE_GROUP);
    let tail = &input[first.strict_mul(CHUNK_LEN)..];
    let full = tail.len().strict_div(CHUNK_LEN);
    let counter = u64::try_from(first).expect("BLAKE3 chunk counter fits in u64");
    let partial = &tail[full.strict_mul(CHUNK_LEN)..];
    #[cfg(any(
      all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
      all(target_arch = "x86_64", target_feature = "sse2")
    ))]
    if !partial.is_empty()
      && let Some((lanes, whole)) = tail_lanes(self.kernel_id, full, partial.len())
    {
      let prefix = full.strict_sub(whole);
      if prefix != 0 {
        self.hash_chunks(kernel, tail, prefix, counter);
      }
      let counter = counter.strict_add(u64::try_from(prefix).expect("BLAKE3 chunk counter fits in u64"));
      self.hash_tail(lanes, &tail[prefix.strict_mul(CHUNK_LEN)..], counter);
      return self.finish();
    }
    if full != 0 {
      self.hash_chunks(kernel, tail, full, counter);
    }
    if !partial.is_empty() {
      let counter = counter.strict_add(u64::try_from(full).expect("BLAKE3 chunk counter fits in u64"));
      let mut cv = single_chunk_output(kernel, self.key_words, counter, self.flags, partial).chaining_value();
      let len = self.lens[0];
      self.levels[0][len].write(words8_to_le_bytes(&cv));
      self.lens[0] = len.strict_add(1);
      self.written[0] = self.written[0].max(self.lens[0]);
      if self.secret() {
        ct::zeroize_words(&mut cv);
      }
    }
    self.finish()
  }

  /// Writes the CVs of `count` full chunks from `bytes`, the first at chunk `counter`, to level 0.
  #[inline]
  fn hash_chunks(&mut self, kernel: Kernel, bytes: &[u8], count: usize, counter: u64) {
    let len = self.lens[0];
    let end = len.strict_add(count);
    assert!(bytes.len() >= count.strict_mul(CHUNK_LEN) && end <= 2 * TREE_GROUP);
    // SAFETY: `bytes` holds `count` full chunks, and level 0 has `count` slots of `OUT_LEN` bytes
    // at `len`. The kernel's CPU features were established when dispatch selected it. The kernel
    // writes each slot, and `len` never exceeds the initialized prefix.
    unsafe {
      (kernel.hash_many_contiguous)(
        bytes.as_ptr(),
        count,
        &self.key_words,
        counter,
        self.flags,
        self.levels[0][len..end].as_mut_ptr().cast::<u8>(),
      );
    }
    self.lens[0] = end;
    self.written[0] = self.written[0].max(end);
  }

  /// Hashes the complete chunks and the partial chunk of `input` in one pass of `lanes`, then
  /// compresses the partial chunk's last block, and appends their CVs to level 0.
  #[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
    all(target_arch = "x86_64", target_feature = "sse2")
  ))]
  fn hash_tail(&mut self, lanes: PartialLanes, input: &[u8], counter: u64) {
    /// The pass output. Secret modes clear its populated leaves, also on unwind.
    struct Leaves {
      cvs: [[u32; 8]; 16],
      used: usize,
      secret: bool,
    }
    impl Drop for Leaves {
      fn drop(&mut self) {
        if self.secret {
          ct::zeroize_words(self.cvs[..self.used].as_flattened_mut());
        }
      }
    }

    let whole = input.len().strict_div(CHUNK_LEN);
    let mut leaves = Leaves {
      cvs: [[0; 8]; 16],
      used: whole.strict_add(1),
      secret: self.secret(),
    };
    // SAFETY: `tail_lanes` selected `lanes` for this kernel after it checked the CPU features, and
    // for `whole` complete chunks that its width holds. `input` ends with a partial chunk, the
    // counters of the one-shot input stay far below `u64::MAX`, and `leaves` is disjoint from it.
    let blocks = unsafe { lanes(input, &self.key_words, counter, self.flags, &mut leaves.cvs) };
    for cv in &leaves.cvs[..whole] {
      let len = self.lens[0];
      self.levels[0][len].write(words8_to_le_bytes(cv));
      self.lens[0] = len.strict_add(1);
    }
    let rest = &input[whole
      .strict_mul(CHUNK_LEN)
      .strict_add(usize::from(blocks).strict_mul(BLOCK_LEN))..];
    let mut block = [0u8; BLOCK_LEN];
    block[..rest.len()].copy_from_slice(rest);
    let mut cv = OutputState {
      kernel_id: self.kernel_id,
      input_chaining_value: leaves.cvs[whole],
      block_words: portable::block_words(&block),
      counter: counter.strict_add(u64::try_from(whole).expect("BLAKE3 chunk counter fits in u64")),
      block_len: u32::try_from(rest.len()).expect("BLAKE3 block length fits in u32"),
      flags: self.flags | CHUNK_END | if blocks == 0 { CHUNK_START } else { 0 },
    }
    .chaining_value();
    let len = self.lens[0];
    self.levels[0][len].write(words8_to_le_bytes(&cv));
    self.lens[0] = len.strict_add(1);
    self.written[0] = self.written[0].max(self.lens[0]);
    if self.secret() {
      ct::zeroize_no_fence(&mut block);
      ct::zeroize_words_no_fence(&mut cv);
      ct::zeroize_fence();
    }
  }

  /// Compresses the adjacent pairs of `level` and appends the parents, and an odd last CV, to
  /// level `to`. Level `to` must hold an even number of CVs.
  #[inline]
  fn pair(&mut self, level: usize, to: usize) {
    let len = self.lens[level];
    let at = self.lens[to];
    debug_assert!(at.is_multiple_of(2));
    let pairs = len.strict_div(2);
    let end = at.strict_add(len.div_ceil(2));
    let initialized = self.written[to];
    let [from, into] = self
      .levels
      .get_disjoint_mut([level, to])
      .expect("BLAKE3 tree levels are distinct");
    for slot in into.get_mut(initialized..end).unwrap_or_default() {
      slot.write([0; OUT_LEN]);
    }
    // SAFETY: the first `len` slots of `from` are initialized, and the first `end` slots of `into`
    // are initialized above or before.
    let (from, into) = unsafe { (from[..len].assume_init_ref(), into[..end].assume_init_mut()) };
    kernels::parent_cvs_many_from_bytes_inline(
      self.kernel_id,
      &from[..pairs.strict_mul(2)],
      self.key_words,
      self.flags,
      &mut into[at..at.strict_add(pairs)],
    );
    if len % 2 != 0 {
      into[end.strict_sub(1)] = from[len.strict_sub(1)];
    }
    self.lens[level] = 0;
    self.lens[to] = end;
    self.written[to] = initialized.max(end);
  }

  /// Moves each full level up while more input follows, and closes a full top level as a block.
  #[inline]
  fn carry_full_levels(&mut self) {
    let mut level = 0usize;
    while self.lens[level] == 2 * TREE_GROUP {
      if level.strict_add(1) == TREE_LEVELS {
        self.close_block();
        return;
      }
      self.pair(level, level.strict_add(1));
      level = level.strict_add(1);
    }
  }

  /// Pairs `level` down to `target` CVs, alternating with the empty level `spare`, and returns the
  /// level that holds them.
  fn reduce(&mut self, mut level: usize, mut spare: usize, target: usize) -> usize {
    debug_assert_eq!(self.lens[spare], 0);
    while self.lens[level] > target {
      self.pair(level, spare);
      core::mem::swap(&mut level, &mut spare);
    }
    level
  }

  /// Returns the parent CV of `left` and `right`, and clears the caller's copies in secret modes.
  #[inline]
  fn parent_cv(&self, mut left: [u32; 8], right: &mut [u32; 8]) {
    let parent = kernels::parent_cv_inline(self.kernel_id, left, *right, self.key_words, self.flags);
    if self.secret() {
      ct::zeroize_words(&mut left);
    }
    *right = parent;
  }

  /// Reduces the full top level to one block CV and merges it into the block counter. Input
  /// follows, so the block is never the root.
  #[cold]
  fn close_block(&mut self) {
    // The cascade that filled the top level emptied each level below it.
    let at = self.reduce(TREE_LEVELS.strict_sub(1), 0, 1);
    let mut cv = self.cv(at, 0);
    self.lens[at] = 0;
    self.closed_blocks = self.closed_blocks.strict_add(1);
    let mut total = self.closed_blocks;
    while total & 1 == 0 {
      self.blocks_len = self.blocks_len.strict_sub(1);
      // SAFETY: each block slot below `blocks_len` is initialized.
      let left = words8_from_le_bytes_32(unsafe { self.blocks[self.blocks_len].assume_init_ref() });
      self.parent_cv(left, &mut cv);
      total >>= 1;
    }
    self.blocks[self.blocks_len].write(words8_to_le_bytes(&cv));
    if self.secret() {
      ct::zeroize_words(&mut cv);
    }
    self.blocks_len = self.blocks_len.strict_add(1);
    self.blocks_written = self.blocks_written.max(self.blocks_len);
  }

  /// Carries each level up to the lowest level with nothing above it, reduces that level, and folds
  /// in the closed blocks. The last parent is the root.
  fn finish(&mut self) -> OutputState {
    let mut level = 0usize;
    while self.lens[level.strict_add(1)..].iter().any(|&len| len != 0) {
      self.pair(level, level.strict_add(1));
      level = level.strict_add(1);
    }
    // The level above is empty, and level 0 is empty once the top level holds the result.
    let spare = if level.strict_add(1) < TREE_LEVELS {
      level.strict_add(1)
    } else {
      0
    };
    let (mut left, mut right) = if self.blocks_len == 0 {
      let at = self.reduce(level, spare, 2);
      (self.cv(at, 0), self.cv(at, 1))
    } else {
      let at = self.reduce(level, spare, 1);
      let mut right = self.cv(at, 0);
      // SAFETY: each block slot below `blocks_len` is initialized.
      let blocks = unsafe { self.blocks[..self.blocks_len].assume_init_ref() };
      for block in blocks[1..].iter().rev() {
        self.parent_cv(words8_from_le_bytes_32(block), &mut right);
      }
      (words8_from_le_bytes_32(&blocks[0]), right)
    };
    let output = parent_output(self.kernel_id, left, right, self.key_words, self.flags);
    if self.secret() {
      ct::zeroize_words_no_fence(&mut left);
      ct::zeroize_words_no_fence(&mut right);
      ct::zeroize_fence();
    }
    output
  }
}

#[inline]
fn root_output_oneshot(
  kernel: Kernel,
  mut key_words: [u32; 8],
  flags: u32,
  mode: ParallelPolicyKind,
  input: &[u8],
) -> OutputState {
  // Fast path for <= 1 chunk (root is the chunk itself).
  if input.len() <= CHUNK_LEN {
    let output = single_chunk_output(kernel, key_words, 0, flags, input);
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut key_words);
    }
    return output;
  }

  cfg_select! {
    feature = "parallel" => {{
      let full_chunks = input.len().strict_div(CHUNK_LEN);
      let remainder = input.len().strict_rem(CHUNK_LEN);
      // Large input throughput: compute full-chunk CVs in parallel, but keep the
      // tree-reduction logic identical (canonical BLAKE3 shape).
      //
      // This is intentionally conservative to avoid overhead on latency-critical
      // small inputs (including keyed/derive).
      let commit_full_chunks = if remainder == 0 {
        full_chunks.strict_sub(1)
      } else {
        full_chunks
      };
      if let Some(threads) =
        control::parallel_policy_threads_with_admission(mode, input.len(), full_chunks, commit_full_chunks)
      {
        let output = parallel::root_output_oneshot_join_parallel(kernel, key_words, flags, input, threads);
        if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
          ct::zeroize_words(&mut key_words);
        }
        return output;
      }
    }}
    _ => {
      let _ = mode;
    }
  }

  let output = OneshotTree::new(kernel.id, key_words, flags).root_output(kernel, input);
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words(&mut key_words);
  }
  output
}

#[cfg(feature = "parallel")]
#[inline]
fn hash_one_full_chunk_cv(
  kernel: Kernel,
  mut key_words: [u32; 8],
  flags: u32,
  chunk_counter: u64,
  chunk: &[u8],
) -> [u32; 8] {
  debug_assert_eq!(chunk.len(), CHUNK_LEN);

  let mut out = [0u8; OUT_LEN];
  // SAFETY: `chunk` is exactly one full chunk, and `out` is OUT_LEN bytes.
  unsafe { (kernel.hash_many_contiguous)(chunk.as_ptr(), 1, &key_words, chunk_counter, flags, out.as_mut_ptr()) };
  let cv = words8_from_le_bytes_32(&out);
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_no_fence(&mut out);
    ct::zeroize_words_no_fence(&mut key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  cv
}

#[cfg(feature = "parallel")]
#[inline]
fn hash_full_chunks_cvs_scoped(
  kernel: Kernel,
  key_words: [u32; 8],
  flags: u32,
  base_counter: u64,
  input: &[u8],
  out: &mut [[u32; 8]],
  threads_total: usize,
) {
  let out_len = out.len();
  debug_assert_eq!(input.len(), out_len.strict_mul(CHUNK_LEN));

  cfg_select! {
    feature = "parallel" => {{
      let mut threads_total = threads_total;
      if threads_total <= 1 || out_len < 2 {
        hash_full_chunks_cvs_parallel_rayon(kernel, key_words, flags, base_counter, input, out, 1);
        return;
      }
      threads_total = threads_total.min(out_len);
      hash_full_chunks_cvs_parallel_rayon(kernel, key_words, flags, base_counter, input, out, threads_total);
    }}
    _ => {{
      let _ = threads_total;
      hash_full_chunks_cvs_serial(kernel, key_words, flags, base_counter, input, out);
    }}
  }
}

#[inline]
fn digest_oneshot_words(kernel: Kernel, key_words: &[u32; 8], flags: u32, input: &[u8]) -> [u32; 8] {
  // Fast path for single-chunk inputs (≤1024B): use platform-specific helpers.
  // On x86, this also handles tiny inputs (≤64B) so they benefit from assembly
  // compress instead of the generic intrinsics/function-pointer path.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if input.len() <= CHUNK_LEN {
      match kernel.id {
        kernels::Blake3KernelId::X86Sse41 | kernels::Blake3KernelId::X86Avx2 | kernels::Blake3KernelId::X86Avx512 => {
          // SAFETY: x86 SIMD availability is validated by dispatch before selecting these kernels.
          return unsafe { digest_one_chunk_root_hash_words_x86(kernel, *key_words, flags, input) };
        }
        _ => {}
      }
    }
  }

  // Keyed and derive-key portable inputs share the one-chunk path of
  // `Blake3::digest_const`; the runtime wrapper clears its scratch. Unkeyed inputs take the
  // generic path below: the shared scratch stays in memory and slows them.
  if input.len() <= CHUNK_LEN
    && kernel.id == kernels::Blake3KernelId::Portable
    && flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0
  {
    return digest_one_chunk_root_words_portable(key_words, flags, input);
  }

  // Tiny inputs (≤64B) on non-x86 kernels: unified helper.
  if input.len() <= BLOCK_LEN {
    return hash_tiny_to_root_words(kernel, key_words, flags, input);
  }

  #[cfg(target_arch = "aarch64")]
  {
    if input.len() <= CHUNK_LEN && kernel.id == kernels::Blake3KernelId::Aarch64Neon {
      // SAFETY: aarch64 NEON availability is validated by dispatch before selecting this kernel.
      return unsafe { digest_one_chunk_root_hash_words_aarch64(kernel, *key_words, flags, input) };
    }
  }

  if input.len() <= CHUNK_LEN {
    return digest_one_chunk_root_hash_words_generic(kernel, *key_words, flags, input);
  }

  // Fallback: keep the large-input path in a cold function to avoid
  // inflating short-input codegen in this hot entry point.
  digest_oneshot_words_fallback(kernel, *key_words, flags, input)
}

#[cold]
#[inline(never)]
fn digest_oneshot_words_fallback(kernel: Kernel, mut key_words: [u32; 8], flags: u32, input: &[u8]) -> [u32; 8] {
  let mode = control::policy_kind_from_flags(flags, false);
  let output = root_output_oneshot(kernel, key_words, flags, mode, input);
  let digest = output.root_hash_words();
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words(&mut key_words);
  }
  digest
}

#[inline]
fn digest_oneshot(kernel: Kernel, key_words: &mut [u32; 8], flags: u32, input: &[u8]) -> [u8; OUT_LEN] {
  // Both WASM kernels use scalar compression. Keep plain tiny hashes on their
  // known portable route without carrying bulk dispatch into the generic frame.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
  if flags == 0 && input.len() <= BLOCK_LEN {
    let portable = kernels::kernel(kernels::Blake3KernelId::Portable);
    return words8_to_le_bytes(&hash_tiny_to_root_words(portable, key_words, 0, input));
  }

  #[cfg(target_arch = "aarch64")]
  {
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) == 0
      && kernel.id == kernels::Blake3KernelId::Aarch64Neon
      && input.len() == CHUNK_LEN
    {
      // SAFETY: aarch64 NEON is validated by dispatch before selecting this kernel.
      return unsafe { aarch64::root_hash_one_chunk_root_aarch64(input.as_ptr(), key_words, flags) };
    }
  }

  let mut words = digest_oneshot_words(kernel, key_words, flags, input);
  let digest = words8_to_le_bytes(&words);
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(&mut words);
    ct::zeroize_words_no_fence(key_words);
    ct::zeroize_fence();
  }
  digest
}

#[inline]
fn digest_public_oneshot(key_words: &mut [u32; 8], flags: u32, input: &[u8]) -> [u8; OUT_LEN] {
  let kernel = dispatch::size_class_kernel(input.len());
  digest_oneshot(kernel, key_words, flags, input)
}

/// BLAKE3 digest state.
///
/// Defined by the BLAKE3 specification.
///
/// # Examples
///
/// ```
/// use rscrypto::{Blake3, Digest};
///
/// let mut hasher = Blake3::new();
/// hasher.update(b"abc");
///
/// assert_eq!(hasher.finalize(), Blake3::digest(b"abc"));
/// ```
#[derive(Clone)]
pub struct Blake3 {
  dispatch: dispatch::HasherDispatch,
  bulk_kernel_id: kernels::Blake3KernelId,
  #[cfg(feature = "parallel")]
  parallel_batch_scratch: parallel::ParallelBatchScratch,
  chunk_state: ChunkState,
  pending_chunk_cv: Option<[u32; 8]>,
  /// Number of chunks the pending CV represents. 1 for a single-chunk pending
  /// (from the parallel path), or a power-of-2 > 1 for a subtree right-half
  /// pending (from the subtree update path). Only meaningful when
  /// `pending_chunk_cv` is `Some`.
  pending_cv_chunks: u64,
  key_words: [u32; 8],
  cv_stack: [MaybeUninit<[u32; 8]>; CV_STACK_LEN],
  cv_stack_len: u8,
}

impl core::fmt::Debug for Blake3 {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("Blake3").finish_non_exhaustive()
  }
}

impl Default for Blake3 {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl Blake3 {
  /// Compute the hash of `data` in one shot.
  ///
  /// This selects the best available kernel for the current platform and input
  /// length (cached after first use).
  #[inline]
  #[must_use]
  pub fn digest(data: &[u8]) -> [u8; OUT_LEN] {
    let mut iv = IV;
    digest_public_oneshot(&mut iv, 0, data)
  }

  /// Compute the hash of any byte slice in constant context.
  ///
  /// The result equals [`Blake3::digest`]. This runs the portable compression
  /// function, which the runtime portable backend shares, so use it to build
  /// constants. At runtime, [`Blake3::digest`] selects faster kernels.
  /// Tree reduction uses a fixed stack of 54 chaining values without allocation.
  /// Large constants can require substantial compiler time and may trigger
  /// Rust's `long_running_const_eval` lint at the call site.
  ///
  /// It is unkeyed only and makes no constant-time or zeroization claim.
  ///
  /// # Examples
  ///
  /// ```
  /// use rscrypto::Blake3;
  ///
  /// const ABC: [u8; 32] = Blake3::digest_const(b"abc");
  /// assert_eq!(ABC, Blake3::digest(b"abc"));
  /// ```
  ///
  /// ```
  /// use rscrypto::Blake3;
  ///
  /// const TREE: [u8; 32] = Blake3::digest_const(&[0; 2049]);
  /// assert_eq!(TREE, Blake3::digest(&[0; 2049]));
  /// ```
  #[must_use]
  pub const fn digest_const(mut data: &[u8]) -> [u8; OUT_LEN] {
    let mut scratch = OneChunkScratch::ZERO;
    if data.len() <= CHUNK_LEN {
      return words8_to_le_bytes(&one_chunk_root_words_portable(&IV, 0, data, &mut scratch));
    }

    const fn parent(left: &[u32; 8], right: &[u32; 8], output_flags: u32) -> [u32; 8] {
      let mut block = [0; 16];
      let (left_words, right_words) = block.split_at_mut(8);
      left_words.copy_from_slice(left);
      right_words.copy_from_slice(right);
      compress_cv_portable(&IV, &block, 0, BLOCK_LEN_U32, PARENT | output_flags)
    }

    let mut stack = [[0; 8]; CV_STACK_LEN];
    let mut stack_len = 0usize;
    let mut chunk_counter = 0u64;
    // Leave the last chunk for finalization, including an exact full chunk.
    // Completed subtrees are stacked from largest to smallest, one per set bit
    // of the processed chunk count. CV_STACK_LEN covers the u64 byte-length bound.
    while data.len() > CHUNK_LEN {
      let (chunk, rest) = data.split_at(CHUNK_LEN);
      let mut cv = chunk_words_portable(&IV, 0, chunk_counter, chunk, 0, &mut scratch);
      chunk_counter = chunk_counter.strict_add(1);
      let mut total = chunk_counter;
      while total & 1 == 0 {
        stack_len = stack_len.strict_sub(1);
        cv = parent(&stack[stack_len], &cv, 0);
        total >>= 1;
      }
      stack[stack_len] = cv;
      stack_len = stack_len.strict_add(1);
      data = rest;
    }

    let mut cv = chunk_words_portable(&IV, 0, chunk_counter, data, 0, &mut scratch);
    while stack_len > 0 {
      stack_len = stack_len.strict_sub(1);
      // Only the final parent is the root; its output counter is zero.
      cv = parent(&stack[stack_len], &cv, if stack_len == 0 { ROOT } else { 0 });
    }
    words8_to_le_bytes(&cv)
  }

  /// Hash many independent inputs: `outputs[i]` becomes `Blake3::digest(inputs[i])`.
  ///
  /// Supported SIMD backends share lanes across runs of equal-length inputs
  /// of at most 1,024 bytes. Other inputs use individual calls. Inputs above one
  /// chunk use the one-shot tree
  /// path. Other targets retain their available batch or portable paths.
  ///
  /// # Panics
  ///
  /// Panics unless `inputs` and `outputs` have the same length.
  ///
  /// # Examples
  ///
  /// ```
  /// use rscrypto::Blake3;
  ///
  /// let inputs: [&[u8]; 3] = [b"one", b"two", b"three"];
  /// let mut outputs = [[0u8; 32]; 3];
  /// Blake3::digest_batch(&inputs, &mut outputs);
  /// assert_eq!(outputs[2], Blake3::digest(b"three"));
  /// ```
  pub fn digest_batch(inputs: &[&[u8]], outputs: &mut [[u8; OUT_LEN]]) {
    assert_eq!(
      inputs.len(),
      outputs.len(),
      "Blake3::digest_batch needs one output per input"
    );
    batch::digest_batch(inputs, outputs);
  }

  /// Compute the XOF output state of `data` in one shot.
  ///
  /// This avoids constructing a full streaming hasher. It's useful when you
  /// immediately want to squeeze output without incremental updates.
  #[inline]
  #[must_use]
  pub fn xof(data: &[u8]) -> Blake3XofReader {
    dispatch::xof(data)
  }

  /// Compute the keyed hash of `data` in one shot.
  ///
  /// This uses dedicated fast paths for tiny inputs (≤64B) to minimize dispatch
  /// and finalize overhead, which is critical for latency-sensitive keyed hashing.
  #[inline]
  #[must_use]
  pub fn keyed_digest(key: &[u8; KEY_LEN], data: &[u8]) -> Blake3KeyedHash {
    let mut key_words = words8_from_le_bytes_32(key);
    Blake3KeyedHash::from_bytes(digest_public_oneshot(&mut key_words, KEYED_HASH, data))
  }

  /// Compute and verify the keyed hash through its sealed comparison decision.
  ///
  /// This avoids accidental use of short-circuit `==` on `[u8; 32]` when
  /// authenticating data with keyed BLAKE3. Generated-code timing claims are
  /// configuration- and release-evidence-bound; see `ct.toml`.
  #[inline]
  #[must_use = "keyed-hash verification must be checked; a dropped Result silently accepts a forged tag"]
  pub fn verify_keyed(key: &[u8; KEY_LEN], data: &[u8], expected: &Blake3KeyedHash) -> Result<(), VerificationError> {
    if Self::keyed_digest(key, data).ct_eq(expected).declassify() {
      Ok(())
    } else {
      Err(VerificationError::new())
    }
  }

  /// Compute the keyed XOF output state of `data` in one shot.
  #[inline]
  #[must_use]
  pub fn keyed_xof(key: &[u8; KEY_LEN], data: &[u8]) -> Blake3XofReader {
    let mut key_words = words8_from_le_bytes_32(key);
    let plan = dispatch::hasher_dispatch();
    let kernel = plan.size_class_kernel(data.len());
    let reader = if data.len() <= CHUNK_LEN {
      xof_oneshot_single_chunk(kernel, key_words, KEYED_HASH, data)
    } else {
      Blake3XofReader::from_output(root_output_oneshot(
        kernel,
        key_words,
        KEYED_HASH,
        control::policy_kind_from_flags(KEYED_HASH, true),
        data,
      ))
    };
    ct::zeroize_words(&mut key_words);
    reader
  }

  /// Compute the derived key for `key_material` under `context`, in one shot.
  ///
  /// With the `std` feature, this reuses the context hash when `context`
  /// matches the last context used on the current thread; see
  /// [`Blake3DeriveContext`]. Tiny key material inputs (≤64B) also use
  /// dedicated fast paths to minimize latency.
  #[inline]
  #[must_use]
  pub fn derive_key(context: &str, key_material: &[u8]) -> [u8; OUT_LEN] {
    Self::derive_key_with(&Blake3DeriveContext::cached(context), key_material)
  }

  /// Compute the derived key for `key_material` under a prehashed `context`, in one shot.
  ///
  /// The result equals [`Blake3::derive_key`] with the context string that
  /// built `context`, without hashing that string again.
  #[inline]
  #[must_use]
  pub fn derive_key_with(context: &Blake3DeriveContext, key_material: &[u8]) -> [u8; OUT_LEN] {
    let mut context_key_words = context.key_words;
    digest_public_oneshot(&mut context_key_words, DERIVE_KEY_MATERIAL, key_material)
  }

  #[inline]
  fn new_internal(mut key_words: [u32; 8], flags: u32) -> Self {
    let dispatch = dispatch::hasher_dispatch();
    let state = Self::new_internal_with_dispatch(key_words, flags, dispatch.stream_kernel().id, dispatch);
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut key_words);
    }
    state
  }

  #[inline]
  fn new_internal_with_dispatch(
    mut key_words: [u32; 8],
    flags: u32,
    kernel_id: kernels::Blake3KernelId,
    dispatch: dispatch::HasherDispatch,
  ) -> Self {
    let state = Self {
      dispatch,
      bulk_kernel_id: kernel_id,
      #[cfg(feature = "parallel")]
      parallel_batch_scratch: parallel::ParallelBatchScratch::default(),
      chunk_state: ChunkState::new(key_words, 0, flags, kernel_id),
      pending_chunk_cv: None,
      pending_cv_chunks: 0,
      key_words,
      cv_stack: [MaybeUninit::uninit(); CV_STACK_LEN],
      cv_stack_len: 0,
    };
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut key_words);
    }
    state
  }

  /// Process the largest aligned power-of-2 subtree from the input using SIMD
  /// `hash_many`, then reduce the resulting CVs with SIMD parent compression
  /// and merge into the CV stack.
  ///
  /// This follows the canonical BLAKE3 streaming strategy: the subtree size is
  /// chosen so that `chunk_counter % subtree_chunks == 0`, preserving the
  /// correct Merkle tree shape.
  ///
  /// Returns the number of input bytes consumed, or `None` if the subtree
  /// path is not applicable.
  #[cfg(target_endian = "little")]
  fn try_subtree_update(&mut self, input: &[u8]) -> Option<usize> {
    if self.chunk_state.len() != 0 || self.bulk_kernel_id.simd_degree() <= 1 || input.len() <= CHUNK_LEN {
      return None;
    }

    let chunk_counter = self.chunk_state.chunk_counter;
    let full_chunks = input.len() / CHUNK_LEN;
    if full_chunks <= 1 {
      return None;
    }

    // Compute the largest power-of-2 subtree aligned with the chunk counter.
    // Alignment guarantees the canonical BLAKE3 tree shape: the subtree must
    // evenly divide the total number of chunks processed so far.
    let mut subtree_chunks = aligned_subtree_chunks(full_chunks, chunk_counter);
    if subtree_chunks <= 1 {
      return None;
    }

    // Cap at our stack buffer size. MAX_SUBTREE_CHUNKS is a power of 2 that
    // divides any larger aligned subtree, so alignment is preserved.
    const MAX_SUBTREE_CHUNKS: usize = 128;
    if subtree_chunks > MAX_SUBTREE_CHUNKS {
      subtree_chunks = MAX_SUBTREE_CHUNKS;
    }

    let subtree_len = subtree_chunks.strict_mul(CHUNK_LEN);
    let flags = self.chunk_state.flags;
    let kernel_id = self.chunk_state.kernel_id;
    let kernel = kernels::kernel(self.bulk_kernel_id);

    // Hash all chunks in the subtree into uninitialized scratch. The kernel
    // writes every committed CV slot, so pre-zeroing the whole buffer is waste.
    let mut cvs: [MaybeUninit<[u32; 8]>; MAX_SUBTREE_CHUNKS] = [MaybeUninit::uninit(); MAX_SUBTREE_CHUNKS];
    // SAFETY: `input` has at least `subtree_len` bytes, `cvs` has
    // `subtree_chunks` CV slots, and the kernel's CPU features are available.
    unsafe {
      kernels::hash_many_contiguous_inline(
        self.bulk_kernel_id,
        input.as_ptr(),
        subtree_chunks,
        &self.key_words,
        chunk_counter,
        flags,
        cvs.as_mut_ptr().cast::<u8>(),
      )
    };
    // SAFETY: `hash_many_contiguous_inline` wrote exactly `subtree_chunks` CVs.
    let cvs = unsafe { core::slice::from_raw_parts_mut(cvs.as_mut_ptr().cast::<[u32; 8]>(), subtree_chunks) };

    let keep_last = input.len().is_multiple_of(CHUNK_LEN) && subtree_chunks == full_chunks;

    if keep_last {
      // Terminal batch: the entire remaining input fits in this subtree.
      // Reduce to 2 CVs so the final parent compression can be deferred to
      // finalize() for ROOT flag application.
      let half = (subtree_chunks / 2) as u64;
      let (mut left_cv, mut right_cv) = reduce_subtree_to_pair(kernel, self.key_words, flags, cvs);

      // Push the left subtree onto the stack.
      self.add_subtree_cv(left_cv, half);

      // Advance counter for the pending right half and store it.
      let full_counter = self.chunk_state.chunk_counter.strict_add(half);
      self.chunk_state = ChunkState::new(self.key_words, full_counter, flags, kernel_id);
      self.pending_chunk_cv = Some(right_cv);
      self.pending_cv_chunks = half;
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut left_cv);
        ct::zeroize_words_no_fence(&mut right_cv);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
    } else {
      // Non-terminal: more input follows. Reduce to 1 CV and push.
      let (mut left_cv, mut right_cv) = reduce_subtree_to_pair(kernel, self.key_words, flags, cvs);
      let mut subtree_cv = kernels::parent_cv_inline(kernel.id, left_cv, right_cv, self.key_words, flags);
      self.add_subtree_cv(subtree_cv, subtree_chunks as u64);
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut left_cv);
        ct::zeroize_words_no_fence(&mut right_cv);
        ct::zeroize_words_no_fence(&mut subtree_cv);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
    }

    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(cvs.as_flattened_mut());
    }

    Some(subtree_len)
  }

  /// Hash complete chunks and the leading blocks of a following partial chunk
  /// in shared SIMD lanes.
  ///
  /// Aligned subtrees would leave the last complete chunks and the partial
  /// chunk's blocks to serial compression. A later update or finalization then
  /// resumes the partial chunk from its retained CV. NEON takes 3, 7, 11 or 15
  /// complete chunks; AVX-512 takes 3 or 15, where a lane group fills exactly.
  #[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
    all(target_arch = "x86_64", target_feature = "sse2")
  ))]
  #[inline]
  fn try_partial_forest_update(&mut self, input: &[u8]) -> Option<usize> {
    let full_chunks = input.len().strict_div(CHUNK_LEN);
    if self.chunk_state.len() != 0
      || !matches!(full_chunks, 3 | 7 | 11 | 15)
      || input.len().is_multiple_of(CHUNK_LEN)
      || !self.chunk_state.chunk_counter.is_multiple_of(16)
    {
      return None;
    }
    let lanes: PartialLanes = match self.bulk_kernel_id {
      #[cfg(target_arch = "aarch64")]
      kernels::Blake3KernelId::Aarch64Neon => hash_forest_lanes_neon,
      #[cfg(target_arch = "x86_64")]
      kernels::Blake3KernelId::X86Avx512 => match full_chunks {
        3 if kernels::avx512vl_partial_lane_available() => x86_64::avx512::hash_chunks_and_partial4_avx512vl,
        15 if kernels::avx512_partial_lane_available() => x86_64::avx512::hash_chunks_and_partial16,
        _ => return None,
      },
      _ => return None,
    };
    self.partial_forest_update(input, full_chunks, lanes);
    Some(input.len())
  }

  // Reduce complete sibling pairs together before committing their canonical
  // frontier. The partial chunk remains unfinalized for the next update.
  #[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
    all(target_arch = "x86_64", target_feature = "sse2")
  ))]
  #[inline(never)]
  fn partial_forest_update(&mut self, input: &[u8], full_chunks: usize, lanes: PartialLanes) {
    let counter = self.chunk_state.chunk_counter;
    let next_counter = counter.strict_add(u64::try_from(full_chunks).expect("bounded BLAKE3 forest"));
    let flags = self.chunk_state.flags;

    // Secret modes clear every slot this shape can populate: the complete and
    // partial leaves, the first level of parents, and one frontier node per level.
    struct Scratch {
      leaves: [[u32; 8]; 16],
      parents: [[u32; 8]; 8],
      frontier: [[u32; 8]; 4],
      full_chunks: usize,
      secret: bool,
    }
    impl Drop for Scratch {
      fn drop(&mut self) {
        if self.secret {
          let full_chunks = self.full_chunks;
          ct::zeroize_words_no_fence(self.leaves[..=full_chunks].as_flattened_mut());
          ct::zeroize_words_no_fence(self.parents[..full_chunks.strict_div(2)].as_flattened_mut());
          let levels = usize::try_from(full_chunks.ilog2().strict_add(1)).expect("BLAKE3 forest levels fit in usize");
          ct::zeroize_words_no_fence(self.frontier[..levels].as_flattened_mut());
          core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
      }
    }
    let mut scratch = Scratch {
      leaves: [[0; 8]; 16],
      parents: [[0; 8]; 8],
      frontier: [[0; 8]; 4],
      full_chunks,
      secret: flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0,
    };
    // SAFETY: the caller selected `lanes` for the dispatched kernel and this
    // chunk count after checking its CPU features. `input` holds those complete
    // chunks followed by a partial chunk, and the checked counter advance covers
    // every lane. The local output is disjoint from the borrowed input.
    let blocks = unsafe { lanes(input, &self.key_words, counter, flags, &mut scratch.leaves) };

    let mut count = full_chunks;
    let mut level = 0usize;
    while count != 0 {
      if count & 1 != 0 {
        scratch.frontier[level] = scratch.leaves[count.strict_sub(1)];
      }
      let pairs = count.strict_div(2);
      if pairs != 0 {
        kernels::parent_cvs_many_from_cvs_inline(
          self.bulk_kernel_id,
          &scratch.leaves[..pairs.strict_mul(2)],
          self.key_words,
          flags,
          &mut scratch.parents[..pairs],
        );
        scratch.leaves[..pairs].copy_from_slice(&scratch.parents[..pairs]);
      }
      count = pairs;
      level = level.strict_add(1);
    }
    // Counter alignment makes every retained node canonical. Descending levels
    // give left-to-right input order, and each merge sees the counter after its
    // subtree. The chunk state stays empty until the partial chunk resumes, so
    // advancing its counter in place matches a fresh state at that counter.
    debug_assert_eq!(self.chunk_state.chaining_value, self.key_words);
    for level in (0..4).rev() {
      let chunks = 1u64 << level;
      if full_chunks & (1 << level) != 0 {
        self.chunk_state.chunk_counter = self.chunk_state.chunk_counter.strict_add(chunks);
        self.merge_cv_into_stack(scratch.frontier[level], chunks);
      }
    }
    debug_assert_eq!(self.chunk_state.chunk_counter, next_counter);
    self.chunk_state.chaining_value = scratch.leaves[full_chunks];
    self.chunk_state.blocks_compressed = blocks;
    let buffered_start = full_chunks
      .strict_mul(CHUNK_LEN)
      .strict_add(usize::from(blocks).strict_mul(BLOCK_LEN));
    self.chunk_state.update(&input[buffered_start..]);
  }

  #[cfg(not(target_endian = "little"))]
  fn try_simd_update_batch(&mut self, input: &[u8]) -> Option<usize> {
    if self.chunk_state.len() != 0 || self.bulk_kernel_id.simd_degree() <= 1 || input.len() <= CHUNK_LEN {
      return None;
    }

    let full_chunks = input.len() / CHUNK_LEN;
    if full_chunks <= 1 {
      return None;
    }

    const MAX_SIMD_DEGREE: usize = 16;
    let batch = core::cmp::min(full_chunks, MAX_SIMD_DEGREE);
    if batch == 0 {
      return None;
    }

    let mut out_buf = [0u8; OUT_LEN * MAX_SIMD_DEGREE];
    let base_counter = self.chunk_state.chunk_counter;
    // SAFETY: `input` has at least `batch * CHUNK_LEN` bytes, `out_buf`
    // has at least `batch * OUT_LEN` bytes, and this kernel was selected
    // only when its required CPU features are available.
    unsafe {
      kernels::hash_many_contiguous_inline(
        self.bulk_kernel_id,
        input.as_ptr(),
        batch,
        &self.key_words,
        base_counter,
        self.chunk_state.flags,
        out_buf.as_mut_ptr(),
      )
    };

    let keep_last_full_chunk = input.len().is_multiple_of(CHUNK_LEN) && batch == full_chunks;
    let commit = if keep_last_full_chunk {
      batch.strict_sub(1)
    } else {
      batch
    };
    if commit != 0 {
      // SAFETY: `out_buf` stores `batch` contiguous CV outputs, and
      // `commit <= batch <= MAX_SIMD_DEGREE`.
      let cvs_bytes: &[[u8; OUT_LEN]] =
        unsafe { slice::from_raw_parts(out_buf.as_ptr().cast::<[u8; OUT_LEN]>(), commit) };
      let mut stack_len = usize::from(self.cv_stack_len);
      add_chunk_cvs_batched_bytes(
        kernels::kernel(self.bulk_kernel_id),
        &mut self.cv_stack,
        &mut stack_len,
        base_counter,
        cvs_bytes,
        self.key_words,
        self.chunk_state.flags,
      );
      self.cv_stack_len = u8::try_from(stack_len).expect("BLAKE3 CV stack length is at most 64");
    }

    let new_counter = base_counter.strict_add(u64::try_from(batch).expect("BLAKE3 SIMD batch size fits in u64"));
    self.chunk_state = ChunkState::new(
      self.key_words,
      new_counter,
      self.chunk_state.flags,
      self.chunk_state.kernel_id,
    );
    if keep_last_full_chunk {
      let offset = batch.strict_sub(1).strict_mul(OUT_LEN);
      // SAFETY: `out_buf` is `OUT_LEN * MAX_SIMD_DEGREE`, and `offset`
      // is `(batch - 1) * OUT_LEN` with `batch <= MAX_SIMD_DEGREE`.
      let mut cv = unsafe { words8_from_le_bytes_32(&*out_buf.as_ptr().add(offset).cast::<[u8; OUT_LEN]>()) };
      self.pending_chunk_cv = Some(cv);
      self.pending_cv_chunks = 1;
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(&mut cv);
      }
    }

    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize(&mut out_buf);
    }

    Some(batch.strict_mul(CHUNK_LEN))
  }

  fn update_with(
    &mut self,
    mut input: &[u8],
    stream_kernel_id: kernels::Blake3KernelId,
    bulk_kernel_id: kernels::Blake3KernelId,
  ) {
    self.bulk_kernel_id = bulk_kernel_id;
    self.chunk_state.kernel_id = stream_kernel_id;

    // If the previous update ended exactly on a chunk boundary, we may have
    // stored the last full chunk's CV instead of keeping a fully-buffered
    // `ChunkState`. As soon as more input arrives, that chunk is no longer
    // terminal and can be committed to the tree.
    if !input.is_empty() {
      self.commit_pending_chunk_cv();
    }

    // When we're at a chunk boundary and we have more than one whole chunk
    // available, use the kernel's multi-chunk primitive to hash whole chunks
    // directly and feed their chaining values into the tree.
    //
    // Important: we always leave at least one full chunk (or partial) to be
    // processed by `ChunkState::update`, so that the streaming state retains
    // the "buffer the last block" invariant needed when the caller stops at
    // a block boundary and later calls `finalize`.
    while !input.is_empty() {
      if self.chunk_state.len() == CHUNK_LEN {
        self.advance_full_chunk();
      }

      #[cfg(feature = "parallel")]
      {
        if self.chunk_state.len() == 0
          && input.len() > CHUNK_LEN
          && let Some(consumed) = self.try_parallel_update_batch(input)
        {
          input = &input[consumed..];
          continue;
        }
      }

      #[cfg(any(
        all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
        all(target_arch = "x86_64", target_feature = "sse2")
      ))]
      if let Some(consumed) = self.try_partial_forest_update(input) {
        input = &input[consumed..];
        continue;
      }

      cfg_select! {
        target_endian = "little" => {
          if let Some(consumed) = self.try_subtree_update(input) {
            input = &input[consumed..];
            continue;
          }
        }
        _ => {
          if let Some(consumed) = self.try_simd_update_batch(input) {
            input = &input[consumed..];
            continue;
          }
        }
      }

      let want = CHUNK_LEN.strict_sub(self.chunk_state.len());
      let take = min(want, input.len());
      self.chunk_state.update(&input[..take]);
      input = &input[take..];
    }
  }

  /// Construct a new hasher for the keyed hash function.
  #[must_use]
  #[inline]
  pub fn new_keyed(key: &[u8; KEY_LEN]) -> Self {
    let mut key_words = words8_from_le_bytes_32(key);
    let state = Self::new_internal(key_words, KEYED_HASH);
    ct::zeroize_words(&mut key_words);
    state
  }

  /// Construct a new hasher for the key derivation function.
  #[must_use]
  #[inline]
  pub fn new_derive_key(context: &str) -> Self {
    Self::new_derive_key_from(&Blake3DeriveContext::cached(context))
  }

  /// Construct a new key-derivation hasher from a prehashed `context`.
  ///
  /// The result equals [`Blake3::new_derive_key`] with the context string
  /// that built `context`, without hashing that string again.
  #[must_use]
  #[inline]
  pub fn new_derive_key_from(context: &Blake3DeriveContext) -> Self {
    Self::new_internal(context.key_words, DERIVE_KEY_MATERIAL)
  }

  #[inline]
  fn push_stack(&mut self, mut cv: [u32; 8]) {
    self.cv_stack[usize::from(self.cv_stack_len)].write(cv);
    self.cv_stack_len = self.cv_stack_len.strict_add(1);
    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut cv);
    }
  }

  #[inline]
  fn pop_stack(&mut self) -> [u32; 8] {
    self.cv_stack_len = self.cv_stack_len.strict_sub(1);
    // SAFETY: `cv_stack_len` tracks the number of initialized entries.
    let cv = unsafe { self.cv_stack[usize::from(self.cv_stack_len)].assume_init_read() };
    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      // SAFETY: the slot held the `Copy` CV read above and remains initialized
      // until the next push overwrites it.
      ct::zeroize_words(unsafe { self.cv_stack[usize::from(self.cv_stack_len)].assume_init_mut() });
    }
    cv
  }

  fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
    while total_chunks & 1 == 0 {
      let mut left = self.pop_stack();
      let mut next_cv = kernels::parent_cv_inline(
        self.chunk_state.kernel_id,
        left,
        new_cv,
        self.key_words,
        self.chunk_state.flags,
      );
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut left);
        ct::zeroize_words_no_fence(&mut new_cv);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      core::mem::swap(&mut new_cv, &mut next_cv);
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(&mut next_cv);
      }
      total_chunks >>= 1;
    }
    self.push_stack(new_cv);
    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut new_cv);
    }
  }

  /// Merge a CV that represents `num_chunks` chunks into the CV stack.
  ///
  /// The chunk counter must ALREADY include these chunks (i.e. the counter
  /// was advanced before calling this method). `num_chunks` must be a
  /// power of 2.
  ///
  /// For `num_chunks == 1` this is equivalent to `add_chunk_chaining_value`.
  /// For larger powers of 2 it correctly places the subtree CV at the right
  /// level in the Merkle tree, merging with existing stack entries as needed.
  fn merge_cv_into_stack(&mut self, mut cv: [u32; 8], num_chunks: u64) {
    debug_assert!(num_chunks.is_power_of_two());
    let level = num_chunks.trailing_zeros();
    let mut total = self.chunk_state.chunk_counter >> level;
    while total & 1 == 0 {
      let mut left = self.pop_stack();
      let mut next_cv =
        kernels::parent_cv_inline(self.bulk_kernel_id, left, cv, self.key_words, self.chunk_state.flags);
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut left);
        ct::zeroize_words_no_fence(&mut cv);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      core::mem::swap(&mut cv, &mut next_cv);
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(&mut next_cv);
      }
      total >>= 1;
    }
    self.push_stack(cv);
    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut cv);
    }
  }

  /// Push a reduced subtree CV onto the stack at the correct tree level,
  /// then advance the chunk counter.
  ///
  /// `subtree_chunks` must be a power of 2 and must be aligned with the
  /// current chunk counter (i.e. `chunk_counter % subtree_chunks == 0`).
  #[cfg(target_endian = "little")]
  fn add_subtree_cv(&mut self, mut cv: [u32; 8], subtree_chunks: u64) {
    debug_assert!(subtree_chunks.is_power_of_two());
    let new_counter = self.chunk_state.chunk_counter.strict_add(subtree_chunks);
    self.chunk_state = ChunkState::new(
      self.key_words,
      new_counter,
      self.chunk_state.flags,
      self.chunk_state.kernel_id,
    );
    self.merge_cv_into_stack(cv, subtree_chunks);
    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut cv);
    }
  }

  #[inline]
  fn commit_pending_chunk_cv(&mut self) {
    let Some(mut cv) = self.pending_chunk_cv else {
      return;
    };
    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      // Clear the source payload before changing the discriminant. Assigning
      // `None` alone is not required to overwrite an `Option`'s old payload.
      if let Some(source) = self.pending_chunk_cv.as_mut() {
        ct::zeroize_words(source);
      }
    }
    self.pending_chunk_cv = None;
    let chunks = self.pending_cv_chunks;
    self.pending_cv_chunks = 0;
    self.merge_cv_into_stack(cv, chunks);
    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut cv);
    }
  }

  #[inline]
  fn advance_full_chunk(&mut self) {
    debug_assert_eq!(self.chunk_state.len(), CHUNK_LEN);
    let mut chunk_cv = self.chunk_state.output().chaining_value();
    let total_chunks = self.chunk_state.chunk_counter.strict_add(1);
    self.add_chunk_chaining_value(chunk_cv, total_chunks);
    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut chunk_cv);
    }
    self.chunk_state = ChunkState::new(
      self.key_words,
      total_chunks,
      self.chunk_state.flags,
      self.chunk_state.kernel_id,
    );
  }

  #[inline(never)]
  fn update_digest_slow(&mut self, input: &[u8]) {
    self.commit_pending_chunk_cv();

    if self.chunk_state.len() == CHUNK_LEN {
      self.advance_full_chunk();
    }

    if self.chunk_state.len().strict_add(input.len()) <= CHUNK_LEN {
      self.chunk_state.update(input);
      return;
    }

    let stream = self.chunk_state.kernel_id;
    let bulk = self.dispatch.bulk_kernel_for_update(input.len()).id;
    self.update_with(input, stream, bulk);
  }

  fn root_output(&self) -> OutputState {
    let mut parent_nodes_remaining = self.cv_stack_len as usize;
    let mut output = if let Some(mut right_cv) = self.pending_chunk_cv {
      let Some(left_index) = parent_nodes_remaining.checked_sub(1) else {
        return self.chunk_state.output();
      };
      parent_nodes_remaining = left_index;
      // SAFETY: `cv_stack_len` tracks the number of initialized entries.
      let mut left = unsafe { *self.cv_stack[left_index].assume_init_ref() };
      let output = parent_output(
        self.chunk_state.kernel_id,
        left,
        right_cv,
        self.key_words,
        self.chunk_state.flags,
      );
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut left);
        ct::zeroize_words_no_fence(&mut right_cv);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      output
    } else {
      self.chunk_state.output()
    };

    while parent_nodes_remaining > 0 {
      parent_nodes_remaining = parent_nodes_remaining.strict_sub(1);
      // SAFETY: `cv_stack_len` tracks the number of initialized entries.
      let mut left = unsafe { *self.cv_stack[parent_nodes_remaining].assume_init_ref() };
      let mut right = output.chaining_value();
      output = parent_output(
        self.chunk_state.kernel_id,
        left,
        right,
        self.key_words,
        self.chunk_state.flags,
      );
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut left);
        ct::zeroize_words_no_fence(&mut right);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
    }
    output
  }

  #[inline]
  fn root_emit_state(&self) -> RootEmitState {
    if self.cv_stack_len == 0 && self.pending_chunk_cv.is_none() {
      return self.chunk_state.root_emit_state();
    }

    self.root_emit_state_slow()
  }

  #[inline(never)]
  fn root_emit_state_slow(&self) -> RootEmitState {
    let mut parent_nodes_remaining = self.cv_stack_len as usize;
    let mut current_cv = if let Some(mut right_cv) = self.pending_chunk_cv {
      let Some(left_index) = parent_nodes_remaining.checked_sub(1) else {
        return self.chunk_state.root_emit_state();
      };
      parent_nodes_remaining = left_index;
      // SAFETY: `cv_stack_len` tracks the number of initialized entries.
      let mut left = unsafe { *self.cv_stack[left_index].assume_init_ref() };
      if parent_nodes_remaining == 0 {
        let state = RootEmitState::from_parent(
          self.chunk_state.kernel_id,
          left,
          right_cv,
          self.key_words,
          self.chunk_state.flags,
        );
        if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
          ct::zeroize_words_no_fence(&mut left);
          ct::zeroize_words_no_fence(&mut right_cv);
          core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
        return state;
      }
      let cv = kernels::parent_cv_inline(
        self.chunk_state.kernel_id,
        left,
        right_cv,
        self.key_words,
        self.chunk_state.flags,
      );
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut left);
        ct::zeroize_words_no_fence(&mut right_cv);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      cv
    } else {
      self.chunk_state.output_chaining_value()
    };

    while parent_nodes_remaining > 0 {
      parent_nodes_remaining = parent_nodes_remaining.strict_sub(1);
      // SAFETY: `cv_stack_len` tracks the number of initialized entries.
      let mut left = unsafe { *self.cv_stack[parent_nodes_remaining].assume_init_ref() };
      if parent_nodes_remaining == 0 {
        let state = RootEmitState::from_parent(
          self.chunk_state.kernel_id,
          left,
          current_cv,
          self.key_words,
          self.chunk_state.flags,
        );
        if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
          ct::zeroize_words_no_fence(&mut left);
          ct::zeroize_words_no_fence(&mut current_cv);
          core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
        return state;
      }
      let mut next_cv = kernels::parent_cv_inline(
        self.chunk_state.kernel_id,
        left,
        current_cv,
        self.key_words,
        self.chunk_state.flags,
      );
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words_no_fence(&mut left);
        ct::zeroize_words_no_fence(&mut current_cv);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      core::mem::swap(&mut current_cv, &mut next_cv);
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(&mut next_cv);
      }
    }

    if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut current_cv);
    }
    self.chunk_state.root_emit_state()
  }

  /// Finalize into an extendable output state (XOF).
  #[must_use]
  #[inline]
  pub fn finalize_xof(&self) -> Blake3XofReader {
    if self.cv_stack_len == 0 && self.pending_chunk_cv.is_none() {
      return Blake3XofReader::new(self.chunk_state.root_emit_state());
    }

    Blake3XofReader::new(self.root_emit_state())
  }
}

impl Drop for Blake3 {
  fn drop(&mut self) {
    for word in self.key_words.iter_mut() {
      // SAFETY: word is a valid, aligned, dereferenceable pointer to initialized memory.
      unsafe { core::ptr::write_volatile(word, 0) };
    }
    for slot in self.cv_stack[..self.cv_stack_len as usize].iter_mut() {
      // SAFETY: cv_stack[..cv_stack_len] entries are initialized.
      let words = unsafe { slot.assume_init_mut() };
      for word in words.iter_mut() {
        // SAFETY: word is a valid, aligned, dereferenceable pointer to initialized memory.
        unsafe { core::ptr::write_volatile(word, 0) };
      }
    }
    if let Some(ref mut cv) = self.pending_chunk_cv {
      for word in cv.iter_mut() {
        // SAFETY: word is a valid, aligned, dereferenceable pointer to initialized memory.
        unsafe { core::ptr::write_volatile(word, 0) };
      }
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl Digest for Blake3 {
  const OUTPUT_SIZE: usize = OUT_LEN;
  type Output = [u8; OUT_LEN];

  #[inline]
  fn digest(data: &[u8]) -> Self::Output {
    Blake3::digest(data)
  }

  #[inline]
  fn new() -> Self {
    Self::new_internal(IV, 0)
  }

  #[inline]
  fn update(&mut self, input: &[u8]) {
    if input.is_empty() {
      return;
    }

    // A pending full chunk must be committed before we accept bytes for the
    // next chunk. Otherwise a small follow-up update can stay on the fast path
    // and `finalize()` will root the pending chunk instead of the new tail.
    if self.pending_chunk_cv.is_some() {
      self.update_digest_slow(input);
      return;
    }

    // Fast path: input fits entirely within the current chunk.
    //
    // Uses subtraction instead of addition to avoid an overflow-checking
    // branch from strict_add. The cs_len < CHUNK_LEN guard proves the
    // strict_sub cannot underflow, letting LLVM eliminate the panic path.
    let cs_len = self.chunk_state.len();
    if cs_len < CHUNK_LEN && input.len() <= CHUNK_LEN.strict_sub(cs_len) {
      self.chunk_state.update(input);
      return;
    }

    self.update_digest_slow(input);
  }

  #[inline]
  fn finalize(&self) -> Self::Output {
    // Single-chunk fast path: compute root bytes directly from the current
    // chunk tail. This avoids OutputState construction and bytes<->words
    // conversion on short streaming finalization.
    if self.chunk_state.chunk_counter == 0 && self.cv_stack_len == 0 && self.pending_chunk_cv.is_none() {
      let block_len = self.chunk_state.block_len as usize;

      let add_chunk_start = self.chunk_state.blocks_compressed == 0;
      let mut cv = self.chunk_state.chaining_value;
      let kernel = kernels::kernel(self.chunk_state.kernel_id);

      if block_len == BLOCK_LEN {
        let mut out_words = compress_chunk_tail_to_root_words(
          kernel,
          &cv,
          &self.chunk_state.block,
          block_len,
          self.chunk_state.flags,
          add_chunk_start,
        );
        let digest = words8_to_le_bytes(&out_words);
        if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
          ct::zeroize_words_no_fence(&mut out_words);
          ct::zeroize_words_no_fence(&mut cv);
          core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
        return digest;
      }

      let mut block = self.chunk_state.block;
      block[block_len..].fill(0);
      let mut out_words =
        compress_chunk_tail_to_root_words(kernel, &cv, &block, block_len, self.chunk_state.flags, add_chunk_start);
      let digest = words8_to_le_bytes(&out_words);
      if self.chunk_state.flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_no_fence(&mut block);
        ct::zeroize_words_no_fence(&mut out_words);
        ct::zeroize_words_no_fence(&mut cv);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
      }
      return digest;
    }

    // If the caller never provided any input (or only provided empty updates),
    // we still want to use the tuned streaming kernel rather than staying
    // pinned to the portable default.
    let output = if self.chunk_state.chunk_counter == 0
      && self.chunk_state.len() == 0
      && self.cv_stack_len == 0
      && self.pending_chunk_cv.is_none()
    {
      single_chunk_output(
        kernels::kernel(self.chunk_state.kernel_id),
        self.key_words,
        0,
        self.chunk_state.flags,
        &[],
      )
    } else {
      self.root_output()
    };
    output.root_hash_bytes()
  }

  #[inline]
  fn reset(&mut self) {
    *self = Self::new_internal(self.key_words, self.chunk_state.flags);
  }
}

impl_std_io_write_for_digest!(Blake3);

/// Lean XOF oneshot for single-chunk inputs (≤ 1024 bytes).
///
/// Constructs `Blake3XofReader` directly without going through `root_output_oneshot`
/// or `single_chunk_output`. For inputs ≤ 64B, no compression is needed at all.
/// For 65–1024B, full blocks are compressed directly via the kernel's compress
/// function pointer, avoiding the indirect `chunk_compress_blocks` call.
#[inline]
fn xof_oneshot_single_chunk(kernel: Kernel, mut key_words: [u32; 8], flags: u32, input: &[u8]) -> Blake3XofReader {
  debug_assert!(input.len() <= CHUNK_LEN);

  // Tiny input (≤ 64B): zero-pad into the final block bytes, no compression needed.
  if input.len() <= BLOCK_LEN {
    let mut block_bytes = {
      let mut out = [0u8; BLOCK_LEN];
      if !input.is_empty() {
        out[..input.len()].copy_from_slice(input);
      }
      out
    };

    let reader = Blake3XofReader::new(RootEmitState {
      kernel_id: kernel.id,
      input_chaining_value: key_words,
      block_bytes,
      counter: 0,
      block_len: u8::try_from(input.len()).expect("BLAKE3 block length fits in u8"),
      flags: u8::try_from(flags | CHUNK_START | CHUNK_END).expect("BLAKE3 flags fit in u8"),
    });
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_no_fence(&mut block_bytes);
      ct::zeroize_words_no_fence(&mut key_words);
      core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
    return reader;
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if input.len().is_multiple_of(BLOCK_LEN) {
    // Mirror the x86 exact-block one-shot digest fast path so 256B..1KiB XOF
    // does not fall back to per-block compression on the same lanes.
    // SAFETY: the helper revalidates the x86 kernel allowlist, exact-block
    // preconditions, and OS support before touching any target-specific path.
    if let Some(reader) = unsafe { xof_oneshot_single_chunk_x86_exact_blocks(kernel, key_words, flags, input) } {
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(&mut key_words);
      }
      return reader;
    }
  }

  // Single-chunk input (65–1024B): compress full blocks, store last block.
  let rem = input.len().strict_rem(BLOCK_LEN);
  let (full_blocks, last_len) = if rem == 0 {
    (input.len().strict_div(BLOCK_LEN).strict_sub(1), BLOCK_LEN)
  } else {
    (input.len().strict_div(BLOCK_LEN), rem)
  };

  let mut cv = key_words;
  let (input_blocks, _) = input.as_chunks::<BLOCK_LEN>();

  // Compress full non-final blocks using the kernel's compress function
  // pointer directly. Single-chunk XOF is latency-sensitive, and the bulk
  // wrapper setup costs more than it saves in the 256B–1KiB range.
  for (i, block) in input_blocks[..full_blocks].iter().enumerate() {
    let block_flags = flags | if i == 0 { CHUNK_START } else { 0 };
    let mut block_words = portable::block_words(block);
    cv = first_8_words((kernel.compress)(
      &cv,
      &block_words,
      0,
      u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
      block_flags,
    ));
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut block_words);
    }
  }

  // Stage the final block bytes for the root-output reader.
  let start = if full_blocks == 0 { CHUNK_START } else { 0 };
  let mut block_bytes = [0u8; BLOCK_LEN];
  let offset = full_blocks.strict_mul(BLOCK_LEN);
  block_bytes[..last_len].copy_from_slice(&input[offset..offset.strict_add(last_len)]);

  let reader = Blake3XofReader::new(RootEmitState {
    kernel_id: kernel.id,
    input_chaining_value: cv,
    block_bytes,
    counter: 0,
    block_len: u8::try_from(last_len).expect("BLAKE3 block length fits in u8"),
    flags: u8::try_from(flags | start | CHUNK_END).expect("BLAKE3 flags fit in u8"),
  });
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(&mut cv);
    ct::zeroize_no_fence(&mut block_bytes);
    ct::zeroize_words_no_fence(&mut key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  reader
}

/// BLAKE3 extendable-output reader.
///
/// Defined by the BLAKE3 specification.
///
/// # Examples
///
/// ```
/// use rscrypto::{Blake3, Blake3XofReader, Xof};
///
/// let mut reader: Blake3XofReader = Blake3::xof(b"abc");
/// let mut out = [0u8; 64];
/// reader.squeeze(&mut out);
///
/// let digest = Blake3::digest(b"abc");
/// assert_eq!(&out[..32], digest.as_slice());
/// ```
#[derive(Clone)]
pub struct Blake3XofReader {
  root: RootEmitState,
  position_within_block: u8,
}

impl core::fmt::Debug for Blake3XofReader {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("Blake3XofReader").finish_non_exhaustive()
  }
}

impl Blake3XofReader {
  #[inline]
  fn new(root: RootEmitState) -> Self {
    Self {
      root,
      position_within_block: 0,
    }
  }

  #[inline]
  fn from_output(output: OutputState) -> Self {
    Self::new(output.into_root_emit_state())
  }

  const OUTPUT_BLOCK_LEN_U64: u64 = OUTPUT_BLOCK_LEN as u64;

  /// Returns the offset in the output stream of the next byte to squeeze.
  ///
  /// A new reader starts at 0. Each squeeze advances the position by the
  /// number of bytes written, and [`set_position`](Self::set_position) sets
  /// it. Past `u64::MAX` bytes of output, the position wraps modulo 2^64.
  #[inline]
  #[must_use]
  pub fn position(&self) -> u64 {
    // The output stream is 2^64 blocks long, so its byte offsets can exceed u64.
    self
      .root
      .counter
      .wrapping_mul(Self::OUTPUT_BLOCK_LEN_U64)
      .wrapping_add(u64::from(self.position_within_block))
  }

  /// Moves to byte offset `position` of the output stream.
  ///
  /// The next squeeze returns output starting at that offset, so a reader can
  /// read any range of the stream, forward or backward, without producing the
  /// bytes before it. Seeking costs no compression.
  ///
  /// # Examples
  ///
  /// ```
  /// use rscrypto::{Blake3, Xof};
  ///
  /// let mut stream = [0u8; 100];
  /// Blake3::xof(b"abc").squeeze(&mut stream);
  ///
  /// let mut reader = Blake3::xof(b"abc");
  /// reader.set_position(70);
  /// let mut tail = [0u8; 30];
  /// reader.squeeze(&mut tail);
  /// assert_eq!(tail, stream[70..]);
  /// assert_eq!(reader.position(), 100);
  /// ```
  #[inline]
  pub fn set_position(&mut self, position: u64) {
    self.root.counter = position.strict_div(Self::OUTPUT_BLOCK_LEN_U64);
    self.position_within_block = u8::try_from(position.strict_rem(Self::OUTPUT_BLOCK_LEN_U64))
      .expect("BLAKE3 output position within a block fits in u8");
  }

  #[inline]
  fn fill_root_hash_prefix(&mut self, out: &mut &mut [u8]) {
    let offset = usize::from(self.position_within_block);
    let take = min(out.len(), OUT_LEN.strict_sub(offset));
    self.root.emit_root_hash_prefix(offset, &mut out[..take]);
    self.position_within_block = self
      .position_within_block
      .strict_add(u8::try_from(take).expect("BLAKE3 output position fits in u8"));
    *out = &mut core::mem::take(out)[take..];
  }

  #[inline]
  fn fill_one_block(&mut self, out: &mut &mut [u8]) {
    if self.root.counter == 0
      && self.position_within_block < u8::try_from(OUT_LEN).expect("BLAKE3 digest length fits in u8")
    {
      let digest_bytes_remaining = OUT_LEN.strict_sub(usize::from(self.position_within_block));
      if out.len() <= digest_bytes_remaining {
        self.fill_root_hash_prefix(out);
        return;
      }
    }

    let mut block = [0u8; OUTPUT_BLOCK_LEN];
    self.root.emit_one_block(&mut block);
    let output_bytes = &block[usize::from(self.position_within_block)..];
    let take = min(out.len(), output_bytes.len());
    out[..take].copy_from_slice(&output_bytes[..take]);
    self.position_within_block = self
      .position_within_block
      .strict_add(u8::try_from(take).expect("BLAKE3 output position fits in u8"));
    if self.position_within_block == u8::try_from(OUTPUT_BLOCK_LEN).expect("BLAKE3 output block length fits in u8") {
      self.root.counter = self.root.counter.wrapping_add(1);
      self.position_within_block = 0;
    }
    if u32::from(self.root.flags) & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize(&mut block);
    }
    *out = &mut core::mem::take(out)[take..];
  }

  #[inline]
  fn fill_full_block_direct(&mut self, out: &mut [u8; OUTPUT_BLOCK_LEN]) {
    self.root.emit_blocks_into(out);
    self.root.counter = self.root.counter.wrapping_add(1);
  }

  fn squeeze_general(&mut self, out: &mut &mut [u8]) {
    if self.position_within_block != 0 {
      self.fill_one_block(out);
    }

    let blocks = out.len().strict_div(OUTPUT_BLOCK_LEN);
    let full = blocks.strict_mul(OUTPUT_BLOCK_LEN);
    if full != 0 {
      self.root.emit_blocks_into(&mut out[..full]);
      self.root.counter = self
        .root
        .counter
        .wrapping_add(u64::try_from(blocks).expect("BLAKE3 output block count fits in u64"));
      *out = &mut core::mem::take(out)[full..];
    }

    if !out.is_empty() {
      self.fill_one_block(out);
    }
  }
}

impl Xof for Blake3XofReader {
  #[inline]
  fn squeeze(&mut self, mut out: &mut [u8]) {
    if out.is_empty() {
      return;
    }

    if out.len() <= OUT_LEN && self.root.counter == 0 && self.position_within_block == 0 {
      self.fill_root_hash_prefix(&mut out);
      return;
    }

    if out.len() == OUTPUT_BLOCK_LEN && self.position_within_block == 0 {
      // Exact one-block reads can write directly into the caller buffer.
      {
        let (blocks, remainder) = out.as_chunks_mut::<OUTPUT_BLOCK_LEN>();
        debug_assert!(remainder.is_empty());
        if let Some(block) = blocks.first_mut() {
          self.fill_full_block_direct(block);
          return;
        }
      }
      self.fill_one_block(&mut out);
      return;
    }

    if out.len() <= OUTPUT_BLOCK_LEN && self.position_within_block == 0 {
      self.fill_one_block(&mut out);
      return;
    }

    Blake3XofReader::squeeze_general(self, &mut out);
  }
}

impl_xof_read!(Blake3XofReader);

// Unified tiny-input fast path helpers

/// Compress a single block directly to the root hash words (8 words).
///
/// This is the unified fast path for tiny inputs (≤64B) used by both streaming
/// finalize() and oneshot operations. It bypasses the generic OutputState
/// machinery to minimize latency for keyed/derive modes.
///
/// # Arguments
/// * `kernel` - The kernel to use (must be a SIMD kernel on supported platforms)
/// * `cv` - The chaining value (key words for keyed mode, IV for plain)
/// * `block` - The input block (must be ≤64 bytes, zero-padded if shorter)
/// * `block_len` - Actual length of data in block (0-64)
/// * `flags` - Mode flags (KEYED_HASH, DERIVE_KEY_MATERIAL, etc.)
///
/// # Returns
/// The root hash as 8 u32 words (little-endian).
///
/// In keyed modes, this helper volatile-clears scratch without fencing. Both
/// call paths clear their remaining key-derived state and emit one final
/// compiler fence after the returned words have been consumed.
#[inline]
#[must_use]
fn compress_chunk_tail_to_root_words(
  kernel: Kernel,
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  block_len: usize,
  flags: u32,
  add_chunk_start: bool,
) -> [u32; 8] {
  let mut final_flags = flags | CHUNK_END | ROOT;
  if add_chunk_start {
    final_flags |= CHUNK_START;
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    match kernel.id {
      kernels::Blake3KernelId::X86Sse41 | kernels::Blake3KernelId::X86Avx2 | kernels::Blake3KernelId::X86Avx512 => {
        // SAFETY: dispatch validates required CPU features before selecting
        // each x86 kernel; `block` is a readable 64-byte buffer.
        let output = unsafe {
          (kernel.x86_compress_cv_bytes)(
            cv,
            block.as_ptr(),
            0,
            u32::try_from(block_len).expect("BLAKE3 block length fits in u32"),
            final_flags,
          )
        };
        return output;
      }
      _ => {}
    }
  }

  #[cfg(target_arch = "aarch64")]
  {
    if kernel.id == kernels::Blake3KernelId::Aarch64Neon {
      // SAFETY: NEON availability validated by dispatch
      let output = unsafe {
        aarch64::compress_cv_neon_bytes(
          cv,
          block.as_ptr(),
          0,
          u32::try_from(block_len).expect("BLAKE3 block length fits in u32"),
          final_flags,
        )
      };
      return output;
    }
  }

  // Portable fallback
  let mut block_words = portable::block_words(block);
  let block_len_u32 = u32::try_from(block_len).expect("BLAKE3 block length fits in u32");
  if kernel.id == kernels::Blake3KernelId::Portable {
    let output = compress_cv_portable(cv, &block_words, 0, block_len_u32, final_flags);
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words_no_fence(&mut block_words);
    }
    return output;
  }

  let mut compress_words = (kernel.compress)(cv, &block_words, 0, block_len_u32, final_flags);
  let output = first_8_words(compress_words);
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(&mut block_words);
    ct::zeroize_words_no_fence(&mut compress_words);
  }
  output
}

/// Hash tiny input (≤64B) directly to the root hash bytes.
///
/// This is the primary entry point for tiny-input keyed/derive hashing.
/// It handles input padding and dispatches to the appropriate kernel.
#[inline]
#[must_use]
fn hash_tiny_to_root_words(kernel: Kernel, key_words: &[u32; 8], flags: u32, input: &[u8]) -> [u32; 8] {
  debug_assert!(input.len() <= BLOCK_LEN);

  if let Ok(block) = <&[u8; BLOCK_LEN]>::try_from(input) {
    return compress_chunk_tail_to_root_words(kernel, key_words, block, BLOCK_LEN, flags, true);
  }

  let mut block = [0u8; BLOCK_LEN];
  block[..input.len()].copy_from_slice(input);

  let output = compress_chunk_tail_to_root_words(kernel, key_words, &block, input.len(), flags, true);
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_no_fence(&mut block);
  }
  output
}

/// Hash one chunk-or-less input directly to root words.
///
/// This shared path is used by architectures without dedicated one-chunk
/// assembly/intrinsics helpers.
#[inline]
#[must_use]
fn digest_one_chunk_root_hash_words_generic(
  kernel: Kernel,
  mut key_words: [u32; 8],
  flags: u32,
  input: &[u8],
) -> [u32; 8] {
  debug_assert!(input.len() <= CHUNK_LEN);

  let (full_blocks, last_len) = if input.is_empty() {
    (0usize, 0usize)
  } else {
    let rem = input.len().strict_rem(BLOCK_LEN);
    if rem == 0 {
      (input.len().strict_div(BLOCK_LEN).strict_sub(1), BLOCK_LEN)
    } else {
      (input.len().strict_div(BLOCK_LEN), rem)
    }
  };

  let mut cv = key_words;
  let (input_blocks, _) = input.as_chunks::<BLOCK_LEN>();

  // Process full non-final blocks. Use the compress function pointer directly
  // instead of chunk_compress_blocks_inline to avoid the kernel-ID match
  // dispatch on every call — the Kernel struct already carries the resolved
  // function pointer.
  for (i, block) in input_blocks[..full_blocks].iter().enumerate() {
    let block_flags = flags | if i == 0 { CHUNK_START } else { 0 };
    let mut block_words = portable::block_words(block);
    cv = first_8_words((kernel.compress)(
      &cv,
      &block_words,
      0,
      u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
      block_flags,
    ));
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut block_words);
    }
  }

  let start = if full_blocks == 0 { CHUNK_START } else { 0 };
  let final_flags = flags | start | CHUNK_END | ROOT;

  if last_len == BLOCK_LEN && !input.is_empty() {
    let mut block_words = portable::block_words(&input_blocks[full_blocks]);
    let output = first_8_words((kernel.compress)(
      &cv,
      &block_words,
      0,
      u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
      final_flags,
    ));
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words_no_fence(&mut block_words);
      ct::zeroize_words_no_fence(&mut cv);
      ct::zeroize_words_no_fence(&mut key_words);
      core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
    return output;
  }

  let mut final_block = [0u8; BLOCK_LEN];
  if last_len != 0 {
    let offset = full_blocks.strict_mul(BLOCK_LEN);
    final_block[..last_len].copy_from_slice(&input[offset..offset.strict_add(last_len)]);
  }

  let mut final_words = portable::block_words(&final_block);
  let output = first_8_words((kernel.compress)(
    &cv,
    &final_words,
    0,
    u32::try_from(last_len).expect("BLAKE3 block length fits in u32"),
    final_flags,
  ));
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_no_fence(&mut final_block);
    ct::zeroize_words_no_fence(&mut final_words);
    ct::zeroize_words_no_fence(&mut cv);
    ct::zeroize_words_no_fence(&mut key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  output
}

// x86_64 tiny one-shot helpers (keyed/derive sensitive)

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[must_use]
fn use_avx2_hash_many_one_chunk_fast_path() -> bool {
  dispatch::avx2_hash_many_one_chunk_fast_path()
}

#[cfg(all(
  all(target_arch = "x86_64", target_feature = "sse2"),
  any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
#[inline]
#[must_use]
fn use_avx512_four_block_avx2_fast_path() -> bool {
  dispatch::avx2_available() && dispatch::avx2_hash_many_one_chunk_fast_path()
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[must_use]
fn use_x86_hash_many_exact_block_one_chunk_fast_path(kernel: Kernel, input_len: usize) -> bool {
  if input_len == 0 || !input_len.is_multiple_of(BLOCK_LEN) {
    return false;
  }

  let wide_pipeline_min_len = BLOCK_LEN.strict_mul(4);
  match kernel.id {
    kernels::Blake3KernelId::X86Avx2 => {
      use_avx2_hash_many_one_chunk_fast_path()
        && (!dispatch::hash_many_wide_pipeline() || input_len >= wide_pipeline_min_len)
    }
    kernels::Blake3KernelId::X86Avx512 => !dispatch::hash_many_wide_pipeline() || input_len >= wide_pipeline_min_len,
    _ => false,
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
/// Compresses an exact-block one-chunk prefix with AVX2.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3. `input` must be
/// nonempty, no longer than one chunk, and contain only complete blocks.
unsafe fn avx2_owned_exact_block_chain(
  mut key_words: [u32; 8],
  flags: u32,
  input: &[u8],
  final_extra_flags: u32,
) -> [u32; 8] {
  debug_assert!(!input.is_empty());
  debug_assert!(input.len() <= CHUNK_LEN);
  debug_assert!(input.len().is_multiple_of(BLOCK_LEN));

  let blocks = input.len() / BLOCK_LEN;
  let mut cv = key_words;
  for block_idx in 0..blocks {
    let mut block_flags = flags;
    if block_idx == 0 {
      block_flags |= CHUNK_START;
    }
    if block_idx.strict_add(1) == blocks {
      block_flags |= final_extra_flags;
    }

    // SAFETY: AVX2 exact-block compression because:
    // 1. The caller only reaches this helper when AVX2 is detected.
    // 2. `block_idx < blocks` and `blocks * BLOCK_LEN == input.len()`, so the 64-byte block is
    //    in-bounds.
    // 3. `compress_cv_avx2_bytes` only reads the pointed-to 64-byte block and returns a by-value CV.
    cv = unsafe {
      x86_64::compress_cv_avx2_bytes(
        &cv,
        input.as_ptr().add(block_idx.strict_mul(BLOCK_LEN)),
        0,
        BLOCK_LEN_U32,
        block_flags,
      )
    };
  }
  let output = cv;
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_words_no_fence(&mut cv);
    ct::zeroize_words_no_fence(&mut key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  output
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
/// Builds an XOF reader for an exact-block x86 one-chunk input.
///
/// # Safety
///
/// The caller must have validated the target features required by `kernel`.
/// `input` must contain two through sixteen complete blocks.
unsafe fn xof_oneshot_single_chunk_x86_exact_blocks(
  kernel: Kernel,
  mut key_words: [u32; 8],
  flags: u32,
  input: &[u8],
) -> Option<Blake3XofReader> {
  debug_assert!(input.len() > BLOCK_LEN);
  debug_assert!(input.len() <= CHUNK_LEN);
  debug_assert!(input.len().is_multiple_of(BLOCK_LEN));

  if !use_x86_hash_many_exact_block_one_chunk_fast_path(kernel, input.len()) {
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut key_words);
    }
    return None;
  }

  let prefix_blocks = (input.len() / BLOCK_LEN).strict_sub(1);
  debug_assert!(prefix_blocks != 0);
  cfg_select! {
    any(target_os = "linux", target_os = "macos", target_os = "windows") => {
      let flags_u8 = u8::try_from(flags).expect("BLAKE3 flags fit in u8");
      let flags_start_u8 = u8::try_from(flags | CHUNK_START).expect("BLAKE3 start flags fit in u8");
      let mut cv_bytes = [0u8; OUT_LEN];
    }
    _ => {
      let mut cv_bytes: [u8; OUT_LEN];
    }
  }
  match kernel.id {
    kernels::Blake3KernelId::X86Avx2 => {
      let prefix_len = prefix_blocks.strict_mul(BLOCK_LEN);
      // SAFETY: AVX2 dispatch selected this kernel. `prefix_len` is non-zero,
      // exact-block aligned, and within `input`.
      let mut cv = unsafe { avx2_owned_exact_block_chain(key_words, flags, &input[..prefix_len], 0) };
      cv_bytes = words8_to_le_bytes(&cv);
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(&mut cv);
      }
    }
    kernels::Blake3KernelId::X86Avx512 => {
      {
        cfg_select! {
          any(target_os = "linux", target_os = "macos", target_os = "windows") => {
            let input_ptrs = [input.as_ptr()];
            // SAFETY: this branch only runs for the AVX-512 kernel on supported OSes,
            // with one in-bounds exact-block input lane and a valid 32-byte output buffer.
            unsafe {
              x86_64::asm::hash_many_avx512(x86_64::asm::HashManyRequest {
                inputs: input_ptrs.as_ptr(),
                num_inputs: 1,
                blocks: prefix_blocks,
                key: key_words.as_ptr(),
                counter: 0,
                increment_counter: false,
                flags: flags_u8,
                flags_start: flags_start_u8,
                flags_end: flags_u8,
                out: cv_bytes.as_mut_ptr(),
              });
            }
          }
          _ => {
            if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
              ct::zeroize_words(&mut key_words);
            }
            return None;
          }
        }
      }
    }
    _ => {
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(&mut key_words);
      }
      return None;
    }
  }

  let mut block_bytes = [0u8; BLOCK_LEN];
  let last_offset = prefix_blocks.strict_mul(BLOCK_LEN);
  // SAFETY: `last_offset + BLOCK_LEN <= input.len()` by construction.
  unsafe {
    ptr::copy_nonoverlapping(input.as_ptr().add(last_offset), block_bytes.as_mut_ptr(), BLOCK_LEN);
  }

  let reader = Blake3XofReader::new(RootEmitState {
    kernel_id: kernel.id,
    input_chaining_value: words8_from_le_bytes_32(&cv_bytes),
    block_bytes,
    counter: 0,
    block_len: BLOCK_LEN_U8,
    flags: u8::try_from(flags | CHUNK_END).expect("BLAKE3 end flags fit in u8"),
  });
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_no_fence(&mut cv_bytes);
    ct::zeroize_no_fence(&mut block_bytes);
    ct::zeroize_words_no_fence(&mut key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  Some(reader)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
/// Hashes a one-chunk input with the selected x86 kernel.
///
/// # Safety
///
/// The caller must have validated the target features required by `kernel`,
/// and `input` must not exceed one chunk.
unsafe fn digest_one_chunk_root_hash_words_x86(
  kernel: Kernel,
  mut key_words: [u32; 8],
  flags: u32,
  input: &[u8],
) -> [u32; 8] {
  debug_assert!(input.len() <= CHUNK_LEN);

  // AVX2 exact-block one-chunk fast path. The remaining gap is concentrated at
  // the exact 4-block point (256 B), so wide-pipeline x86 also gets the path there.
  if kernel.id == kernels::Blake3KernelId::X86Avx2
    && use_x86_hash_many_exact_block_one_chunk_fast_path(kernel, input.len())
  {
    let blocks = input.len() / BLOCK_LEN;
    debug_assert!((1..=CHUNK_LEN / BLOCK_LEN).contains(&blocks));
    // SAFETY: AVX2 dispatch selected this kernel, and this branch is restricted
    // to non-empty exact-block one-chunk input.
    let output = unsafe { avx2_owned_exact_block_chain(key_words, flags, input, CHUNK_END | ROOT) };
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words(&mut key_words);
    }
    return output;
  }

  #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
  if kernel.id == kernels::Blake3KernelId::X86Avx512
    && use_x86_hash_many_exact_block_one_chunk_fast_path(kernel, input.len())
  {
    let blocks = input.len() / BLOCK_LEN;
    debug_assert!((1..=CHUNK_LEN / BLOCK_LEN).contains(&blocks));
    let flags_start = flags | CHUNK_START;
    let flags_end = flags | CHUNK_END | ROOT;
    let flags_u8 = u8::try_from(flags).expect("BLAKE3 flags fit in u8");
    let flags_start_u8 = u8::try_from(flags_start).expect("BLAKE3 start flags fit in u8");
    let flags_end_u8 = u8::try_from(flags_end).expect("BLAKE3 root flags fit in u8");

    let force_avx512_exact_block_asm = false;
    if blocks == 4 && !force_avx512_exact_block_asm && use_avx512_four_block_avx2_fast_path() {
      // For the exact 4-block one-chunk case (256B input), the AVX2 path is a
      // better fit than the AVX-512 4-lane sub-degree path. Keep this heuristic
      // narrow so 64..1024B stay on the proven AVX-512 exact-block path.
      // SAFETY: this branch is only enabled when AVX2 is available per dispatch,
      // and input is one contiguous exact-block chunk.
      let output = unsafe { avx2_owned_exact_block_chain(key_words, flags, input, CHUNK_END | ROOT) };
      if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
        ct::zeroize_words(&mut key_words);
      }
      return output;
    }
    let input_ptrs = [input.as_ptr()];
    let mut out = [0u8; OUT_LEN];
    // SAFETY: AVX-512 dispatch selected this kernel; input is one contiguous
    // full-chunk-or-less buffer; output points to one OUT_LEN digest lane.
    unsafe {
      x86_64::asm::hash_many_avx512(x86_64::asm::HashManyRequest {
        inputs: input_ptrs.as_ptr(),
        num_inputs: 1,
        blocks,
        key: key_words.as_ptr(),
        counter: 0,
        increment_counter: false,
        flags: flags_u8,
        flags_start: flags_start_u8,
        flags_end: flags_end_u8,
        out: out.as_mut_ptr(),
      });
    }
    let output = words8_from_le_bytes_32(&out);
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_no_fence(&mut out);
      ct::zeroize_words_no_fence(&mut key_words);
      core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
    return output;
  }

  // Keep one final block for CHUNK_END|ROOT. For aligned inputs we process
  // `len/BLOCK_LEN - 1` full blocks and finish on the last full block.
  let (full_blocks, last_len) = if input.is_empty() {
    (0usize, 0usize)
  } else {
    let rem = input.len() % BLOCK_LEN;
    if rem == 0 {
      ((input.len() / BLOCK_LEN).strict_sub(1), BLOCK_LEN)
    } else {
      (input.len() / BLOCK_LEN, rem)
    }
  };

  // Hash all full blocks except the final block, updating the CV. This keeps
  // ROOT out of the dependency chain until the last compress.
  let mut cv = key_words;
  let full_bytes = full_blocks.strict_mul(BLOCK_LEN);
  if full_blocks != 0 {
    let first_block_ptr = input.as_ptr();
    let first_flags = flags | CHUNK_START;
    // SAFETY: `input` covers at least one full 64-byte block here, and this
    // helper is only entered for the selected x86 SIMD kernels.
    unsafe {
      match kernel.id {
        kernels::Blake3KernelId::X86Sse41 => {
          x86_64::compress_in_place_sse41_bytes(&mut cv, first_block_ptr, 0, BLOCK_LEN_U32, first_flags);
        }
        kernels::Blake3KernelId::X86Avx2 => {
          x86_64::compress_in_place_avx2_bytes(&mut cv, first_block_ptr, 0, BLOCK_LEN_U32, first_flags);
        }
        kernels::Blake3KernelId::X86Avx512 => {
          cv = (kernel.x86_compress_cv_bytes)(&cv, first_block_ptr, 0, BLOCK_LEN_U32, first_flags);
        }
        _ => {
          let output = digest_one_chunk_root_hash_words_generic(kernel, key_words, flags, input);
          if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
            ct::zeroize_words_no_fence(&mut cv);
            ct::zeroize_words_no_fence(&mut key_words);
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
          }
          return output;
        }
      }
    }

    if full_blocks > 1 {
      let mut blocks_compressed = 1u8;
      (kernel.chunk_compress_blocks)(&mut cv, 0, flags, &mut blocks_compressed, &input[BLOCK_LEN..full_bytes]);
    }
  }

  let start = if full_blocks == 0 { CHUNK_START } else { 0 };
  let final_flags = flags | start | CHUNK_END | ROOT;

  if last_len == BLOCK_LEN && !input.is_empty() {
    // SAFETY: `full_blocks * BLOCK_LEN + BLOCK_LEN <= input.len()`.
    let block_ptr = unsafe { input.as_ptr().add(full_blocks.strict_mul(BLOCK_LEN)) };
    // SAFETY: x86 dispatch selected this function only for x86 SIMD kernels.
    unsafe {
      match kernel.id {
        kernels::Blake3KernelId::X86Sse41 => {
          x86_64::compress_in_place_sse41_bytes(&mut cv, block_ptr, 0, BLOCK_LEN_U32, final_flags);
        }
        kernels::Blake3KernelId::X86Avx2 => {
          x86_64::compress_in_place_avx2_bytes(&mut cv, block_ptr, 0, BLOCK_LEN_U32, final_flags);
        }
        kernels::Blake3KernelId::X86Avx512 => {
          cv = (kernel.x86_compress_cv_bytes)(&cv, block_ptr, 0, BLOCK_LEN_U32, final_flags);
        }
        _ => {
          let output = digest_one_chunk_root_hash_words_generic(kernel, key_words, flags, input);
          if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
            ct::zeroize_words_no_fence(&mut cv);
            ct::zeroize_words_no_fence(&mut key_words);
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
          }
          return output;
        }
      }
    }
    let output = cv;
    if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
      ct::zeroize_words_no_fence(&mut cv);
      ct::zeroize_words_no_fence(&mut key_words);
      core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
    return output;
  }

  // Partial final block (including empty): pad to 64 bytes.
  let mut padded = [0u8; BLOCK_LEN];
  if last_len != 0 {
    let offset = full_blocks.strict_mul(BLOCK_LEN);
    // SAFETY: `padded` is 64 bytes, and `last_len < 64` here.
    unsafe { ptr::copy_nonoverlapping(input.as_ptr().add(offset), padded.as_mut_ptr(), last_len) };
  }
  let block_ptr = padded.as_ptr();

  // SAFETY: x86 dispatch selected this function only for x86 SIMD kernels.
  unsafe {
    match kernel.id {
      kernels::Blake3KernelId::X86Sse41 => {
        x86_64::compress_in_place_sse41_bytes(
          &mut cv,
          block_ptr,
          0,
          u32::try_from(last_len).expect("BLAKE3 block length fits in u32"),
          final_flags,
        );
      }
      kernels::Blake3KernelId::X86Avx2 => {
        x86_64::compress_in_place_avx2_bytes(
          &mut cv,
          block_ptr,
          0,
          u32::try_from(last_len).expect("BLAKE3 block length fits in u32"),
          final_flags,
        );
      }
      kernels::Blake3KernelId::X86Avx512 => {
        cv = (kernel.x86_compress_cv_bytes)(
          &cv,
          block_ptr,
          0,
          u32::try_from(last_len).expect("BLAKE3 block length fits in u32"),
          final_flags,
        );
      }
      _ => {
        let output = digest_one_chunk_root_hash_words_generic(kernel, key_words, flags, input);
        if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
          ct::zeroize_no_fence(&mut padded);
          ct::zeroize_words_no_fence(&mut cv);
          ct::zeroize_words_no_fence(&mut key_words);
          core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
        return output;
      }
    }
  }
  let output = cv;
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_no_fence(&mut padded);
    ct::zeroize_words_no_fence(&mut cv);
    ct::zeroize_words_no_fence(&mut key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  output
}

// aarch64 tiny one-shot helpers (keyed/derive sensitive)

#[cfg(target_arch = "aarch64")]
#[inline]
/// Hashes a one-chunk input with the selected AArch64 NEON kernel.
///
/// # Safety
///
/// The caller must ensure that the runtime CPU supports the features required
/// by `kernel` and that `kernel` is the AArch64 NEON implementation.
unsafe fn digest_one_chunk_root_hash_words_aarch64(
  kernel: Kernel,
  mut key_words: [u32; 8],
  flags: u32,
  input: &[u8],
) -> [u32; 8] {
  debug_assert!(input.len() <= CHUNK_LEN);
  debug_assert_eq!(kernel.id, kernels::Blake3KernelId::Aarch64Neon);

  // Keep one final block for CHUNK_END|ROOT. For aligned inputs we process
  // `len/BLOCK_LEN - 1` full blocks and finish on the last full block.
  let (full_blocks, last_len) = if input.is_empty() {
    (0usize, 0usize)
  } else {
    let rem = input.len().strict_rem(BLOCK_LEN);
    if rem == 0 {
      (input.len().strict_div(BLOCK_LEN).strict_sub(1), BLOCK_LEN)
    } else {
      (input.len().strict_div(BLOCK_LEN), rem)
    }
  };

  // Hash all full blocks except the final block, updating the CV. This keeps
  // ROOT out of the dependency chain until the last compress.
  let mut cv = key_words;
  let full_bytes = full_blocks.strict_mul(BLOCK_LEN);
  if full_blocks != 0 {
    // SAFETY: `input` covers at least one full 64-byte block here, and this
    // helper is only selected when NEON support has already been validated.
    cv = unsafe {
      aarch64::compress_cv_neon_bytes(
        &cv,
        input.as_ptr(),
        0,
        u32::try_from(BLOCK_LEN).expect("BLAKE3 block length fits in u32"),
        flags | CHUNK_START,
      )
    };
    if full_blocks > 1 {
      let mut blocks_compressed: u8 = 1;
      kernels::chunk_compress_blocks_inline(
        kernel.id,
        &mut cv,
        0,
        flags,
        &mut blocks_compressed,
        &input[BLOCK_LEN..full_bytes],
      );
    }
  }

  let start = if full_blocks == 0 { CHUNK_START } else { 0 };
  let final_flags = flags | start | CHUNK_END | ROOT;

  // For partial blocks (including empty), pad to 64 bytes.
  let mut padded = [0u8; BLOCK_LEN];
  let block_ptr = if last_len == BLOCK_LEN && !input.is_empty() {
    // SAFETY: `full_blocks * BLOCK_LEN + BLOCK_LEN <= input.len()`.
    unsafe { input.as_ptr().add(full_blocks.strict_mul(BLOCK_LEN)) }
  } else {
    if last_len != 0 {
      let offset = full_blocks.strict_mul(BLOCK_LEN);
      // SAFETY: `padded` is 64 bytes, and `last_len < 64` here.
      unsafe { ptr::copy_nonoverlapping(input.as_ptr().add(offset), padded.as_mut_ptr(), last_len) };
    }
    padded.as_ptr()
  };

  // SAFETY: `block_ptr` points to 64 bytes (either into `input` or `padded`),
  // and dispatch only selects NEON when the required CPU features are present.
  let output = unsafe {
    aarch64::compress_cv_neon_bytes(
      &cv,
      block_ptr,
      0,
      u32::try_from(last_len).expect("BLAKE3 block length fits in u32"),
      final_flags,
    )
  };
  if flags & (KEYED_HASH | DERIVE_KEY_MATERIAL) != 0 {
    ct::zeroize_no_fence(&mut padded);
    ct::zeroize_words_no_fence(&mut cv);
    ct::zeroize_words_no_fence(&mut key_words);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  output
}

#[cfg(test)]
mod tests {

  use super::{Blake3, Blake3KeyedHash, KEYED_HASH, OUT_LEN, digest_oneshot, kernels, words8_from_le_bytes_32};
  use crate::traits::{Digest, VerificationError, Xof};

  #[test]
  fn keyed_oneshot_clears_borrowed_key_words() {
    let mut key_words = words8_from_le_bytes_32(b"whats the Elvish word for friend");
    let kernel = kernels::kernel(kernels::Blake3KernelId::Portable);
    let _digest = digest_oneshot(kernel, &mut key_words, KEYED_HASH, &[0x5a; 64]);
    assert_eq!(key_words, [0; 8]);
  }

  #[test]
  fn xof_repeated_small_squeezes_match_single_read() {
    use alloc::vec;

    for input_len in [0usize, 1, 64, 1024, 4096] {
      let input = vec![0x5au8; input_len];

      let mut single = Blake3::new();
      single.update(&input);
      let mut single_xof = single.finalize_xof();
      let mut expected = [0u8; 96];
      single_xof.squeeze(&mut expected);

      let mut stepped = Blake3::new();
      stepped.update(&input);
      let mut stepped_xof = stepped.finalize_xof();
      let mut actual = [0u8; 96];
      let mut off = 0usize;
      for step in [7usize, 9, 16, 32, 5, 27] {
        let end = off + step;
        stepped_xof.squeeze(&mut actual[off..end]);
        off = end;
      }

      assert_eq!(actual, expected, "xof squeeze mismatch for input_len={input_len}");
    }
  }

  const KEY: &[u8; 32] = b"whats the Elvish word for friend";
  const CONTEXT: &str = "BLAKE3 2019-12-27 16:29:52 test vectors context";

  fn hex_to_bytes(hex: &str, out: &mut [u8]) {
    assert_eq!(hex.len(), out.len().strict_mul(2));
    let (hex_bytes, remainder) = hex.as_bytes().as_chunks::<2>();
    assert!(remainder.is_empty());
    for (i, chunk) in hex_bytes.iter().enumerate() {
      let hi = char::from(chunk[0])
        .to_digit(16)
        .expect("test vector contains hexadecimal digits");
      let lo = char::from(chunk[1])
        .to_digit(16)
        .expect("test vector contains hexadecimal digits");
      out[i] = u8::try_from(hi.strict_shl(4) | lo).expect("two hexadecimal digits fit in u8");
    }
  }

  fn input_pattern(len: usize) -> alloc::vec::Vec<u8> {
    let mut v = alloc::vec::Vec::with_capacity(len);
    for i in 0..len {
      v.push(u8::try_from(i.strict_rem(251)).expect("input pattern byte fits in u8"));
    }
    v
  }

  #[test]
  fn official_vectors_len0_hash_and_xof_prefix() {
    let mut hasher = Blake3::new();
    hasher.update(&input_pattern(0));

    let expected_hash_hex = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262";
    let mut expected_hash = [0u8; OUT_LEN];
    hex_to_bytes(expected_hash_hex, &mut expected_hash);
    assert_eq!(hasher.finalize(), expected_hash);

    let expected_xof_prefix_hex = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262e00f03e7b69af26b7faaf09fcd333050338ddfe085b8cc869ca98b206c08243a26f5487789e8f660afe6c99ef9e0c52b92e7393024a80459cf91f476f9ffdbda7001c22e159b402631f277ca96f2defdf1078282314e763699a31c5363165421cce14d";
    let mut expected_xof_prefix = [0u8; 131];
    hex_to_bytes(expected_xof_prefix_hex, &mut expected_xof_prefix);

    let mut xof = hasher.finalize_xof();
    let mut out = [0u8; 131];
    xof.squeeze(&mut out);
    assert_eq!(out, expected_xof_prefix);
  }

  #[test]
  fn official_vectors_len0_keyed_and_derive() {
    let mut keyed = Blake3::new_keyed(KEY);
    keyed.update(&input_pattern(0));
    let expected_keyed_hex = "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26";
    let mut expected_keyed = [0u8; OUT_LEN];
    hex_to_bytes(expected_keyed_hex, &mut expected_keyed);
    assert_eq!(keyed.finalize(), expected_keyed);

    let mut dk = Blake3::new_derive_key(CONTEXT);
    dk.update(&input_pattern(0));
    let expected_dk_hex = "2cc39783c223154fea8dfb7c1b1660f2ac2dcbd1c1de8277b0b0dd39b7e50d7d";
    let mut expected_dk = [0u8; OUT_LEN];
    hex_to_bytes(expected_dk_hex, &mut expected_dk);
    assert_eq!(dk.finalize(), expected_dk);
  }

  #[test]
  fn keyed_and_derive_streaming_tiny_matches_oneshot() {
    const KEY: &[u8; 32] = b"whats the Elvish word for friend";
    const CONTEXT: &str = "BLAKE3 2019-12-27 16:29:52 test vectors context";

    for len in [0usize, 1, 3, 8, 16, 31, 32, 63, 64, 65, 127, 255, 1024] {
      let input = input_pattern(len);

      // Keyed: streaming vs one-shot.
      let expected_keyed = Blake3::keyed_digest(KEY, &input);
      for split in [1usize, 7, 13, 64, 255, 1024] {
        let mut h = Blake3::new_keyed(KEY);
        for chunk in input.chunks(split) {
          h.update(chunk);
        }
        assert!(
          Blake3KeyedHash::from_bytes(h.finalize())
            .ct_eq(&expected_keyed)
            .declassify(),
          "keyed streaming mismatch len={len} split={split}"
        );
      }

      // Derive: streaming vs one-shot.
      let expected_derive = Blake3::derive_key(CONTEXT, &input);
      for split in [1usize, 7, 13, 64, 255, 1024] {
        let mut h = Blake3::new_derive_key(CONTEXT);
        for chunk in input.chunks(split) {
          h.update(chunk);
        }
        assert_eq!(
          h.finalize(),
          expected_derive,
          "derive streaming mismatch len={len} split={split}"
        );
      }
    }
  }

  #[test]
  fn verify_keyed_accepts_matching_tag() {
    let data = b"authenticated payload";
    let expected = Blake3::keyed_digest(KEY, data);
    assert_eq!(Blake3::verify_keyed(KEY, data, &expected), Ok(()));
  }

  #[test]
  fn verify_keyed_rejects_mismatched_tag() {
    let data = b"authenticated payload";
    let expected = Blake3::keyed_digest(KEY, data).to_bytes();

    for index in [0, expected.len() / 2, expected.len() - 1] {
      let mut bad = expected;
      bad[index] ^= 0x01;
      let bad = Blake3KeyedHash::from_bytes(bad);
      assert_eq!(
        Blake3::verify_keyed(KEY, data, &bad),
        Err(VerificationError::new()),
        "BLAKE3 keyed verify accepted a tag corrupted at byte {index}"
      );
    }
  }

  #[test]
  fn short_xof_reads_match_official_for_all_modes() {
    for len in [0usize, 1, 64, 256, 1024] {
      let input = input_pattern(len);

      for out_len in [32usize, 64] {
        let mut plain = Blake3::new();
        plain.update(&input);
        let mut plain_xof = plain.finalize_xof();
        let mut plain_out = [0u8; 64];
        plain_xof.squeeze(&mut plain_out[..out_len]);
        let mut plain_expected = [0u8; 64];
        let mut plain_ref = blake3::Hasher::new();
        plain_ref.update(&input);
        plain_ref.finalize_xof().fill(&mut plain_expected[..out_len]);
        assert_eq!(
          &plain_out[..out_len],
          &plain_expected[..out_len],
          "plain short xof mismatch len={len} out_len={out_len}"
        );

        let mut keyed = Blake3::new_keyed(KEY);
        keyed.update(&input);
        let mut keyed_xof = keyed.finalize_xof();
        let mut keyed_out = [0u8; 64];
        keyed_xof.squeeze(&mut keyed_out[..out_len]);
        let mut keyed_expected = [0u8; 64];
        let mut keyed_ref = blake3::Hasher::new_keyed(KEY);
        keyed_ref.update(&input);
        keyed_ref.finalize_xof().fill(&mut keyed_expected[..out_len]);
        assert_eq!(
          &keyed_out[..out_len],
          &keyed_expected[..out_len],
          "keyed short xof mismatch len={len} out_len={out_len}"
        );

        let mut derive = Blake3::new_derive_key(CONTEXT);
        derive.update(&input);
        let mut derive_xof = derive.finalize_xof();
        let mut derive_out = [0u8; 64];
        derive_xof.squeeze(&mut derive_out[..out_len]);
        let mut derive_expected = [0u8; 64];
        let mut derive_ref = blake3::Hasher::new_derive_key(CONTEXT);
        derive_ref.update(&input);
        derive_ref.finalize_xof().fill(&mut derive_expected[..out_len]);
        assert_eq!(
          &derive_out[..out_len],
          &derive_expected[..out_len],
          "derive short xof mismatch len={len} out_len={out_len}"
        );
      }
    }
  }

  #[test]
  fn xof_two_32byte_reads_match_single_64byte_read() {
    for len in [0usize, 1, 64, 256, 1024] {
      let input = input_pattern(len);

      let mut stepped_hasher = Blake3::new();
      stepped_hasher.update(&input);
      let mut stepped_xof = stepped_hasher.finalize_xof();
      let mut stepped = [0u8; 64];
      stepped_xof.squeeze(&mut stepped[..32]);
      stepped_xof.squeeze(&mut stepped[32..]);

      let mut single_hasher = Blake3::new();
      single_hasher.update(&input);
      let mut single_xof = single_hasher.finalize_xof();
      let mut single = [0u8; 64];
      single_xof.squeeze(&mut single);

      assert_eq!(stepped, single, "xof 32+32 mismatch len={len}");
    }
  }

  #[test]
  fn xof_cross_block_partial_squeezes_match_single_read_in_all_modes() {
    const OUT_LEN: usize = 107;
    const SPLIT: usize = 44;

    for len in [0usize, 2, 64, 256, 1024] {
      let input = input_pattern(len);

      let mut plain_single = Blake3::new();
      plain_single.update(&input);
      let mut plain_expected = [0u8; OUT_LEN];
      plain_single.finalize_xof().squeeze(&mut plain_expected);

      let mut plain_step = Blake3::new();
      plain_step.update(&input);
      let mut plain_actual = [0u8; OUT_LEN];
      let mut plain_xof = plain_step.finalize_xof();
      plain_xof.squeeze(&mut plain_actual[..SPLIT]);
      plain_xof.squeeze(&mut plain_actual[SPLIT..]);
      assert_eq!(plain_actual, plain_expected, "plain xof cross-block mismatch len={len}");

      let mut keyed_single = Blake3::new_keyed(KEY);
      keyed_single.update(&input);
      let mut keyed_expected = [0u8; OUT_LEN];
      keyed_single.finalize_xof().squeeze(&mut keyed_expected);

      let mut keyed_step = Blake3::new_keyed(KEY);
      keyed_step.update(&input);
      let mut keyed_actual = [0u8; OUT_LEN];
      let mut keyed_xof = keyed_step.finalize_xof();
      keyed_xof.squeeze(&mut keyed_actual[..SPLIT]);
      keyed_xof.squeeze(&mut keyed_actual[SPLIT..]);
      assert_eq!(keyed_actual, keyed_expected, "keyed xof cross-block mismatch len={len}");

      let mut derive_single = Blake3::new_derive_key(CONTEXT);
      derive_single.update(&input);
      let mut derive_expected = [0u8; OUT_LEN];
      derive_single.finalize_xof().squeeze(&mut derive_expected);

      let mut derive_step = Blake3::new_derive_key(CONTEXT);
      derive_step.update(&input);
      let mut derive_actual = [0u8; OUT_LEN];
      let mut derive_xof = derive_step.finalize_xof();
      derive_xof.squeeze(&mut derive_actual[..SPLIT]);
      derive_xof.squeeze(&mut derive_actual[SPLIT..]);
      assert_eq!(
        derive_actual, derive_expected,
        "derive xof cross-block mismatch len={len}"
      );
    }
  }

  #[cfg(feature = "parallel")]
  mod parallel_pipeline {

    use super::{
      super::{
        IV, KEYED_HASH, SubtreeRootsRequest, hash_full_chunks_cvs_serial,
        hash_power_of_two_subtree_roots_parallel_rayon, hash_power_of_two_subtree_roots_serial,
        reduce_power_of_two_chunk_cvs_any, words8_from_le_bytes_32,
      },
      KEY, input_pattern,
    };
    use crate::hashes::crypto::blake3::{CHUNK_LEN, dispatch};

    #[test]
    fn subtree_roots_parallel_matches_serial_matrix() {
      let Ok(ap) = std::thread::available_parallelism() else {
        return;
      };
      if ap.get() <= 1 {
        return;
      }

      let kernels = {
        let plan = dispatch::hasher_dispatch();
        [plan.size_class_kernel(0), plan.size_class_kernel(usize::MAX)]
      };

      let modes = [
        ("regular", IV, 0u32),
        ("keyed", words8_from_le_bytes_32(KEY), KEYED_HASH),
      ];

      let mut thread_caps = [2usize, 8];
      for t in &mut thread_caps {
        *t = (*t).min(ap.get()).max(2);
      }

      // Total chunks chosen to keep runtime reasonable while still exercising
      // lots of (roots_len, subtree_chunks) decompositions.
      let total_chunks_cases = [64usize, 1024]; // 64 KiB and 1 MiB

      for kernel in kernels {
        for (mode_name, key_words, flags) in modes {
          for total_chunks in total_chunks_cases {
            let total_bytes = total_chunks * CHUNK_LEN;
            let input = input_pattern(total_bytes);

            // `subtree_chunks` is a power-of-two divisor of `total_chunks`.
            let mut subtree_chunks = 1usize;
            while subtree_chunks <= total_chunks {
              debug_assert!(subtree_chunks.is_power_of_two());
              debug_assert_eq!(total_chunks % subtree_chunks, 0);
              let roots_len = total_chunks / subtree_chunks;
              debug_assert!(roots_len.is_power_of_two());

              let mut serial = alloc::vec![[0u32; 8]; roots_len];
              let mut parallel = alloc::vec![[0u32; 8]; roots_len];

              let wrap_base = {
                let total = total_chunks as u64;
                let mut base = u64::MAX.wrapping_sub(total.wrapping_sub(1));
                let align = subtree_chunks as u64;
                if align > 1 {
                  base &= !(align - 1);
                }
                base
              };

              let base_counters = [0u64, (subtree_chunks as u64).wrapping_mul(7), wrap_base];

              for &base_counter in &base_counters {
                hash_power_of_two_subtree_roots_serial(
                  kernel,
                  key_words,
                  flags,
                  base_counter,
                  &input,
                  subtree_chunks,
                  &mut serial,
                );

                #[cfg(feature = "parallel")]
                for &threads_total in &thread_caps {
                  parallel.fill([0u32; 8]);
                  hash_power_of_two_subtree_roots_parallel_rayon(SubtreeRootsRequest {
                    kernel,
                    key_words,
                    flags,
                    base_counter,
                    input: &input,
                    subtree_chunks,
                    out: &mut parallel,
                    threads_total,
                  });

                  assert_eq!(
                    parallel, serial,
                    "subtree roots mismatch mode={mode_name} total_chunks={total_chunks} \
                     subtree_chunks={subtree_chunks} roots_len={roots_len} base_counter={base_counter} \
                     threads_total={threads_total}"
                  );
                }
              }

              subtree_chunks *= 2;
            }
          }
        }
      }
    }

    #[test]
    fn parent_fold_parallel_matches_serial_matrix() {
      let Ok(ap) = std::thread::available_parallelism() else {
        return;
      };
      if ap.get() <= 1 {
        return;
      }

      let kernels = {
        let plan = dispatch::hasher_dispatch();
        [plan.size_class_kernel(0), plan.size_class_kernel(usize::MAX)]
      };

      let mut thread_caps = [2usize, 8];
      for t in &mut thread_caps {
        *t = (*t).min(ap.get()).max(2);
      }

      // Keep cases small-ish; we mainly want to shake out parent-fold correctness.
      let chunk_counts = [2usize, 8, 64, 1024];

      for kernel in kernels {
        for &chunks in &chunk_counts {
          debug_assert!(chunks.is_power_of_two());

          let input = input_pattern(chunks * CHUNK_LEN);
          let mut cvs = alloc::vec![[0u32; 8]; chunks];

          let base_counters = [
            0u64,
            (chunks as u64).wrapping_mul(3),
            u64::MAX.wrapping_sub(chunks as u64),
          ];
          for &base_counter in &base_counters {
            hash_full_chunks_cvs_serial(kernel, IV, 0, base_counter, &input, &mut cvs);
            let serial = reduce_power_of_two_chunk_cvs_any(kernel, IV, 0, &cvs, 1);

            for &threads_total in &thread_caps {
              let parallel = reduce_power_of_two_chunk_cvs_any(kernel, IV, 0, &cvs, threads_total);
              assert_eq!(
                parallel, serial,
                "parent fold mismatch chunks={chunks} base_counter={base_counter} threads_total={threads_total}"
              );
            }
          }
        }
      }
    }
  }
}
