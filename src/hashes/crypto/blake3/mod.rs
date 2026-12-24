//! BLAKE3 (hash + XOF).
//!
//! This is a portable, dependency-free implementation suitable for `no_std`.

#[cfg(feature = "std")]
use core::cell::RefCell;
#[cfg(feature = "parallel")]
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
#[expect(dead_code, reason = "embedders of the exported text also use `compress`")]
mod portable;
pub(crate) mod tree;
#[cfg(all(
  any(target_arch = "s390x", target_arch = "powerpc64", target_arch = "riscv64"),
  not(feature = "portable-only")
))]
mod vector;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
mod wasm32;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod x86_64;
use self::{
  control::ParallelPolicyKind,
  kernels::{Kernel, compress_in_place_portable, secret},
  portable::{CHUNK_END, CHUNK_START, DERIVE_KEY_CONTEXT, DERIVE_KEY_MATERIAL, IV, KEYED_HASH, PARENT, ROOT},
};

const OUT_LEN: usize = 32;
const KEY_LEN: usize = 32;
const BLOCK_LEN: usize = 64;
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
    Self {
      key_words: chunk_words_const(DERIVE_KEY_CONTEXT, 0, context.as_bytes(), ROOT),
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
      if secret(flags) {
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
  key_words: &[u32; 8],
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

/// Writes the chaining value of each complete chunk of `input` to `out`.
#[cfg(feature = "std")]
#[inline]
fn hash_full_chunks_cvs_serial(
  kernel: Kernel,
  key_words: &[u32; 8],
  flags: u32,
  base_counter: u64,
  input: &[u8],
  out: &mut [[u32; 8]],
) {
  assert_eq!(input.len(), out.len().strict_mul(CHUNK_LEN));
  // SAFETY: `input` holds one complete chunk for each chaining value of `out`, and the two borrows do not
  // overlap. Dispatch checked the CPU features of the kernel.
  unsafe {
    (kernel.hash_many_contiguous)(
      input.as_ptr(),
      out.len(),
      key_words,
      base_counter,
      flags,
      out.as_mut_ptr().cast(),
    );
  }
  // The kernels write little-endian bytes.
  for word in out.as_flattened_mut() {
    *word = u32::from_le(*word);
  }
}

#[cfg(feature = "parallel")]
fn hash_full_chunks_cvs_parallel_rayon(
  kernel: Kernel,
  key_words: &[u32; 8],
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
  key_words: &[u32; 8],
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
  key_words: &[u32; 8],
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
  key_words: &'a [u32; 8],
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
fn reduce_power_of_two_chunk_cvs(kernel: Kernel, key_words: &[u32; 8], flags: u32, cvs: &[[u32; 8]]) -> [u32; 8] {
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
  if secret(flags) {
    ct::zeroize_words_no_fence(cur.as_flattened_mut());
    ct::zeroize_words_no_fence(next.as_flattened_mut());
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
  result
}

#[cfg(feature = "parallel")]
#[inline]
fn reduce_power_of_two_chunk_cvs_any(
  kernel: Kernel,
  key_words: &[u32; 8],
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

  if secret(flags) {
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
type PartialLanes = unsafe fn(&[u8], &[u32; 8], u64, u32, &mut [[u32; 8]]) -> u8;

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

/// The dispatched kernel that the pass table serves.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
const TAIL_KERNEL: kernels::Blake3KernelId = cfg_select! {
  target_arch = "x86_64" => kernels::Blake3KernelId::X86Avx512,
  _ => kernels::Blake3KernelId::Aarch64Neon,
};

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
  if kernel_id != TAIL_KERNEL {
    return None;
  }
  let pass = TAIL_PASSES.get_or_init(tail_passes)[full]?;
  (partial_len.div_ceil(BLOCK_LEN) >= usize::from(pass.min_blocks)).then_some((pass.lanes, usize::from(pass.whole)))
}

/// Builds the pass table of this CPU from the cost of each route.
///
/// Costs count one-lane block compressions; a lone chunk costs 16. Benches 49217829512 and
/// 49226717760 give each figure. On Intel, the four-, eight- and sixteen-lane passes cost 29, 32
/// and 56, and the assembly lane groups of `hash_many_contiguous` cost 17 for two or four lanes
/// and 33 for eight. On Zen 5, the passes cost 18, 20 and 22, and an eight-lane group 20. On
/// AArch64, the NEON pass costs 35, and a group of four chunks 23 with SVE2. A pass leaves the
/// last block of the partial chunk, and the serial route compresses each of its blocks alone.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
#[cold]
fn tail_passes() -> [Option<TailPass>; 16] {
  let caps = crate::platform::caps();
  cfg_select! {
    target_arch = "x86_64" => {
      if !kernels::avx512_owned_lanes_available() || !kernels::avx512vl_partial_lane_available() {
        return [None; 16];
      }
      let (four, eight, sixteen, group8) = if caps.has(crate::platform::caps::x86::AMD_ZEN5) {
        (18, 20, 22, 20)
      } else {
        (29, 32, 56, 33)
      };
      // The assembly splits fewer than 16 chunks into 8, 4, 2 and 1 lanes; two lanes cost a
      // four-lane group. Fifteen chunks take the owned sixteen-lane kernel, which costs a pass.
      let hash_many = |chunks: usize| {
        if chunks == 15 {
          return sixteen;
        }
        [(8, group8), (4, 17), (2, 17), (1, 16)]
          .into_iter()
          .filter(|&(lanes, _)| chunks & lanes != 0)
          .fold(0usize, |total, (_, cost)| total.strict_add(cost))
      };
      let passes: [(PartialLanes, usize, usize); 3] = [
        (x86_64::avx512::hash_chunks_and_partial4_avx512vl, 4, four),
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
      let passes: [(PartialLanes, usize, usize); 1] = [(aarch64::hash_chunks_and_partial_neon, 4, 35)];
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

/// The chaining value of a public chunk in constant context, or its root words with `ROOT` in `output_flags`.
const fn chunk_words_const(flags: u32, counter: u64, chunk: &[u8], output_flags: u32) -> [u32; 8] {
  assert!(chunk.len() <= CHUNK_LEN);
  let (prefix, tail) = split_chunk(chunk);
  let (blocks, _) = prefix.as_chunks::<BLOCK_LEN>();
  let mut words = IV;
  let mut block_flags = flags | CHUNK_START;
  let mut i = 0;
  while i < blocks.len() {
    let block = portable::block_words(&blocks[i]);
    compress_in_place_portable(&mut words, &block, counter, BLOCK_LEN_U32, block_flags);
    block_flags = flags;
    i = i.strict_add(1);
  }
  let mut last = [0; BLOCK_LEN];
  let (padded, _) = last.split_at_mut(tail.len());
  padded.copy_from_slice(tail);
  #[expect(
    clippy::cast_possible_truncation,
    reason = "the last block holds at most BLOCK_LEN bytes"
  )]
  let block_len = tail.len() as u32;
  let block = portable::block_words(&last);
  compress_in_place_portable(
    &mut words,
    &block,
    counter,
    block_len,
    block_flags | CHUNK_END | output_flags,
  );
  words
}

/// Eight state words and the flags of their hash. Keyed and derive-key mode clear the words on drop.
///
/// The drop runs after a tail expression, so a function that uses these words can build its result in
/// the return slot. An explicit clear would need a second copy of the result.
struct SecretWords([u32; 8], u32);

impl Drop for SecretWords {
  #[inline]
  fn drop(&mut self) {
    if secret(self.1) {
      ct::zeroize_words(&mut self.0);
    }
  }
}

/// The last compression of a chunk or a parent. `ROOT` in its flags gives the root output.
#[derive(Clone)]
struct OutputState {
  input_chaining_value: [u32; 8],
  block: [u8; BLOCK_LEN],
  counter: u64,
  block_len: u8,
  flags: u8,
  kernel_id: kernels::Blake3KernelId,
}

impl Drop for OutputState {
  fn drop(&mut self) {
    if secret(u32::from(self.flags)) {
      ct::zeroize_words_no_fence(&mut self.input_chaining_value);
      ct::zeroize_no_fence(&mut self.block);
      ct::zeroize_fence();
    }
  }
}

impl OutputState {
  /// Compresses the node in place. The result replaces the input chaining value, so no other copy of it
  /// exists. A node gives one result.
  #[inline]
  fn compress(&mut self, output_flags: u32) -> &[u32; 8] {
    kernels::compress_block_inline(
      self.kernel_id,
      &mut self.input_chaining_value,
      &self.block,
      self.counter,
      u32::from(self.block_len),
      u32::from(self.flags) | output_flags,
    );
    &self.input_chaining_value
  }

  #[inline]
  fn chaining_value(&mut self) -> &[u32; 8] {
    self.compress(0)
  }

  #[inline]
  fn root_hash_words(&mut self) -> &[u32; 8] {
    self.compress(ROOT)
  }

  #[inline]
  fn root_hash_bytes(&mut self) -> [u8; OUT_LEN] {
    words8_to_le_bytes(self.root_hash_words())
  }

  #[inline]
  fn emit_one_block(&self, out: &mut [u8; OUTPUT_BLOCK_LEN]) {
    kernels::root_output_block_bytes(
      self.kernel_id,
      &self.input_chaining_value,
      &self.block,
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
    if secret(u32::from(self.flags)) {
      ct::zeroize(&mut block);
    }
  }

  #[inline]
  fn emit_blocks_into(&self, out: &mut [u8]) {
    kernels::root_output_blocks_from_block_bytes_into_inline(
      self.kernel_id,
      &self.input_chaining_value,
      &self.block,
      self.counter,
      u32::from(self.block_len),
      u32::from(self.flags) | ROOT,
      out,
    );
  }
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
    if !secret(self.flags) {
      return;
    }
    ct::zeroize_words_no_fence(&mut self.chaining_value);
    ct::zeroize_no_fence(&mut self.block);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl ChunkState {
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
  fn update(&mut self, input: &[u8]) {
    debug_assert!(!input.is_empty(), "caller checks for empty input");

    // Fast path A: buffer input into an empty block at any blocks_compressed.
    if self.block_len == 0 && input.len() <= BLOCK_LEN {
      if input.len() == BLOCK_LEN {
        self.block.copy_from_slice(input);
      } else {
        self.block[..input.len()].copy_from_slice(input);
      }
      self.block_len = u8::try_from(input.len()).expect("BLAKE3 buffered block length fits in u8");
      return;
    }

    // Fast path B: compress full buffered block, buffer the incoming one.
    if usize::from(self.block_len) == BLOCK_LEN && self.blocks_compressed < 15 && input.len() == BLOCK_LEN {
      self.compress_buffered_block();
      self.block.copy_from_slice(input);
      // block_len stays BLOCK_LEN — no zero-fill needed
      return;
    }

    self.update_general(input);
  }

  /// Compresses a full buffered block that is not the last block of the chunk.
  #[inline(always)]
  fn compress_buffered_block(&mut self) {
    let flags = self.flags | self.start_flag();
    kernels::compress_block_inline(
      self.kernel_id,
      &mut self.chaining_value,
      &self.block,
      self.chunk_counter,
      BLOCK_LEN_U32,
      flags,
    );
    self.blocks_compressed = self.blocks_compressed.strict_add(1);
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
        self.compress_buffered_block();
        self.block_len = 0;
        self.block = [0u8; BLOCK_LEN];
      }
    }

    // Phase 2: the state is block-aligned. One kernel call compresses the complete blocks of the
    // caller slice. The last 1 to 64 bytes stay buffered, because `output` adds CHUNK_END to them.
    debug_assert_eq!(self.block_len, 0);
    let (blocks, tail) = input.split_at(input.len().strict_sub(1).strict_div(BLOCK_LEN).strict_mul(BLOCK_LEN));
    if !blocks.is_empty() {
      kernels::chunk_compress_blocks_inline(
        self.kernel_id,
        &mut self.chaining_value,
        self.chunk_counter,
        self.flags,
        &mut self.blocks_compressed,
        blocks,
      );
    }
    self.block[..tail.len()].copy_from_slice(tail);
    self.block_len = u8::try_from(tail.len()).expect("BLAKE3 buffered block length fits in u8");
  }

  /// Starts the chunk at `chunk_counter` in place. A temporary state would leave a copy of the key.
  #[inline]
  fn restart(&mut self, key_words: &[u32; 8], chunk_counter: u64) {
    self.chaining_value = *key_words;
    self.chunk_counter = chunk_counter;
    self.block = [0; BLOCK_LEN];
    self.block_len = 0;
    self.blocks_compressed = 0;
  }

  /// Writes the chaining value of the chunk, or its root words with `ROOT`.
  #[inline]
  fn output_words(&self, output_flags: u32, words: &mut [u32; 8]) {
    *words = self.chaining_value;
    kernels::compress_block_inline(
      self.kernel_id,
      words,
      &self.block,
      self.chunk_counter,
      u32::from(self.block_len),
      self.flags | self.start_flag() | CHUNK_END | output_flags,
    );
  }

  #[inline]
  fn output(&self) -> OutputState {
    OutputState {
      input_chaining_value: self.chaining_value,
      block: self.block,
      counter: self.chunk_counter,
      block_len: self.block_len,
      flags: u8::try_from(self.flags | self.start_flag() | CHUNK_END).expect("BLAKE3 flags fit in u8"),
      kernel_id: self.kernel_id,
    }
  }
}

#[inline]
fn parent_output(
  kernel_id: kernels::Blake3KernelId,
  left: &[u32; 8],
  right: &[u32; 8],
  key_words: &[u32; 8],
  flags: u32,
) -> OutputState {
  let mut output = OutputState {
    input_chaining_value: *key_words,
    block: [0; BLOCK_LEN],
    counter: 0,
    block_len: BLOCK_LEN_U8,
    flags: u8::try_from(PARENT | flags).expect("BLAKE3 flags fit in u8"),
    kernel_id,
  };
  let (words, _) = output.block.as_chunks_mut::<4>();
  for (bytes, word) in words.iter_mut().zip(left.iter().chain(right)) {
    *bytes = word.to_le_bytes();
  }
  output
}

/// Keep one final block even at an exact block boundary. Empty input has one empty final block.
#[inline]
const fn split_chunk(input: &[u8]) -> (&[u8], &[u8]) {
  let blocks = input.len().saturating_sub(1).strict_div(BLOCK_LEN);
  input.split_at(blocks.strict_mul(BLOCK_LEN))
}

/// Compresses each block of a chunk but the last, and keeps the last block for the output.
#[inline]
fn single_chunk_output(
  kernel: Kernel,
  key_words: &[u32; 8],
  chunk_counter: u64,
  flags: u32,
  input: &[u8],
) -> OutputState {
  assert!(input.len() <= CHUNK_LEN);
  let (prefix, tail) = split_chunk(input);
  let start = if prefix.is_empty() { CHUNK_START } else { 0 };
  let mut output = OutputState {
    input_chaining_value: *key_words,
    block: [0; BLOCK_LEN],
    counter: chunk_counter,
    block_len: u8::try_from(tail.len()).expect("BLAKE3 block length fits in u8"),
    flags: u8::try_from(flags | start | CHUNK_END).expect("BLAKE3 flags fit in u8"),
    kernel_id: kernel.id,
  };
  // A full block has a fixed length, so its copy needs no call.
  if let Ok(block) = <&[u8; BLOCK_LEN]>::try_from(tail) {
    output.block = *block;
  } else {
    output.block[..tail.len()].copy_from_slice(tail);
  }
  if prefix.is_empty() {
    return output;
  }
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if kernel.id == kernels::Blake3KernelId::X86Avx512 && one_lane_hashes_exact_blocks(kernel.id, input.len()) {
    let (blocks, _) = prefix.as_chunks();
    let cv = &mut output.input_chaining_value;
    // SAFETY: dispatch checked the CPU features of this kernel.
    unsafe { x86_64::hash_blocks_avx512(blocks, key_words, chunk_counter, flags, 0, cv) };
    return output;
  }
  (kernel.chunk_compress_blocks)(&mut output.input_chaining_value, chunk_counter, flags, &mut 0, prefix);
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
struct OneshotTree<'a> {
  kernel_id: kernels::Blake3KernelId,
  key_words: &'a [u32; 8],
  flags: u32,
  levels: [[MaybeUninit<CvBytes>; 2 * TREE_GROUP]; TREE_LEVELS],
  lens: [usize; TREE_LEVELS],
  /// The initialized prefix of each level. Secret modes clear it.
  written: [usize; TREE_LEVELS],
  blocks: [MaybeUninit<[u32; 8]>; CV_STACK_LEN],
  blocks_len: usize,
  /// The initialized prefix of `blocks`. Secret modes clear it.
  blocks_written: usize,
  closed_blocks: u64,
}

impl Drop for OneshotTree<'_> {
  fn drop(&mut self) {
    if !self.secret() {
      return;
    }
    for (level, written) in self.levels.iter_mut().zip(self.written) {
      // SAFETY: the first `written` slots of each level are initialized.
      ct::zeroize_no_fence(unsafe { level[..written].assume_init_mut() }.as_flattened_mut());
    }
    // SAFETY: the first `blocks_written` block slots are initialized.
    ct::zeroize_words_no_fence(unsafe { self.blocks[..self.blocks_written].assume_init_mut() }.as_flattened_mut());
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

impl<'a> OneshotTree<'a> {
  #[inline]
  fn new(kernel_id: kernels::Blake3KernelId, key_words: &'a [u32; 8], flags: u32) -> Self {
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
    secret(self.flags)
  }

  /// Returns the CV in slot `index` of `level`, which must be below its length.
  #[inline]
  fn cv(&self, level: usize, index: usize) -> SecretWords {
    assert!(index < self.lens[level]);
    // SAFETY: each slot below the length of its level is initialized.
    let bytes = unsafe { self.levels[level][index].assume_init_ref() };
    SecretWords(words8_from_le_bytes_32(bytes), self.flags)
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
      let mut output = single_chunk_output(kernel, self.key_words, counter, self.flags, partial);
      let len = self.lens[0];
      self.levels[0][len].write(words8_to_le_bytes(output.chaining_value()));
      self.lens[0] = len.strict_add(1);
      self.written[0] = self.written[0].max(self.lens[0]);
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
        self.key_words,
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
    let blocks = unsafe { lanes(input, self.key_words, counter, self.flags, &mut leaves.cvs) };
    let rest = &input[whole
      .strict_mul(CHUNK_LEN)
      .strict_add(usize::from(blocks).strict_mul(BLOCK_LEN))..];
    let mut block = [0u8; BLOCK_LEN];
    block[..rest.len()].copy_from_slice(rest);
    let start = if blocks == 0 { CHUNK_START } else { 0 };
    kernels::compress_block_inline(
      self.kernel_id,
      &mut leaves.cvs[whole],
      &block,
      counter.strict_add(u64::try_from(whole).expect("BLAKE3 chunk counter fits in u64")),
      u32::try_from(rest.len()).expect("BLAKE3 block length fits in u32"),
      self.flags | start | CHUNK_END,
    );
    if self.secret() {
      ct::zeroize(&mut block);
    }
    for cv in &leaves.cvs[..=whole] {
      let len = self.lens[0];
      self.levels[0][len].write(words8_to_le_bytes(cv));
      self.lens[0] = len.strict_add(1);
    }
    self.written[0] = self.written[0].max(self.lens[0]);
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

  /// Replaces `right` with the parent CV of `left` and `right`.
  // Keep the kernel switch outside both loops that fold completed 1,024-chunk blocks.
  #[inline(never)]
  fn parent_cv(&self, left: &[u32; 8], right: &mut [u32; 8]) {
    kernels::parent_cv_inline(self.kernel_id, left, right, self.key_words, self.flags);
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
      // SAFETY: each block slot below the old `blocks_len` is initialized.
      self.parent_cv(unsafe { self.blocks[self.blocks_len].assume_init_ref() }, &mut cv.0);
      total >>= 1;
    }
    self.blocks[self.blocks_len].write(cv.0);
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
    let (left, mut right);
    if self.blocks_len == 0 {
      let at = self.reduce(level, spare, 2);
      left = self.cv(at, 0);
      right = self.cv(at, 1);
    } else {
      let at = self.reduce(level, spare, 1);
      right = self.cv(at, 0);
      // SAFETY: each block slot below `blocks_len` is initialized.
      let blocks = unsafe { self.blocks[..self.blocks_len].assume_init_ref() };
      for block in blocks[1..].iter().rev() {
        self.parent_cv(block, &mut right.0);
      }
      left = SecretWords(blocks[0], self.flags);
    }
    parent_output(self.kernel_id, &left.0, &right.0, self.key_words, self.flags)
  }
}

#[inline]
fn root_output_oneshot(
  kernel: Kernel,
  key_words: &[u32; 8],
  flags: u32,
  mode: ParallelPolicyKind,
  input: &[u8],
) -> OutputState {
  assert!(input.len() > CHUNK_LEN);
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
        return parallel::root_output_oneshot_join_parallel(kernel, key_words, flags, input, threads);
      }
    }}
    _ => {
      let _ = mode;
    }
  }

  OneshotTree::new(kernel.id, key_words, flags).root_output(kernel, input)
}

#[cfg(feature = "parallel")]
#[inline]
fn hash_full_chunks_cvs_scoped(
  kernel: Kernel,
  key_words: &[u32; 8],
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

/// The root node of `input`, for extendable output.
#[inline]
fn xof_oneshot(kernel: Kernel, key_words: &[u32; 8], flags: u32, input: &[u8]) -> Blake3XofReader {
  if input.len() <= CHUNK_LEN {
    return Blake3XofReader::new(single_chunk_output(kernel, key_words, 0, flags, input));
  }
  let mode = control::policy_kind_from_flags(flags, true);
  Blake3XofReader::new(root_output_oneshot(kernel, key_words, flags, mode, input))
}

#[inline]
fn digest_oneshot_words(kernel: Kernel, key_words: &[u32; 8], flags: u32, input: &[u8]) -> [u32; 8] {
  // A single block needs no split and no chunk loop.
  if input.len() <= BLOCK_LEN {
    let mut words = *key_words;
    compress_root_block(kernel.id, &mut words, flags | CHUNK_START, input);
    return words;
  }
  if input.len() <= CHUNK_LEN {
    return digest_chunk_words(kernel, key_words, flags, input);
  }

  // Fallback: keep the large-input path in a cold function to avoid
  // inflating short-input codegen in this hot entry point.
  digest_oneshot_words_fallback(kernel, key_words, flags, input)
}

#[cold]
#[inline(never)]
fn digest_oneshot_words_fallback(kernel: Kernel, key_words: &[u32; 8], flags: u32, input: &[u8]) -> [u32; 8] {
  let mode = control::policy_kind_from_flags(flags, false);
  *root_output_oneshot(kernel, key_words, flags, mode, input).root_hash_words()
}

#[inline]
fn digest_oneshot(kernel: Kernel, key_words: &mut [u32; 8], flags: u32, input: &[u8]) -> [u8; OUT_LEN] {
  // Both WASM kernels use scalar compression. Keep plain tiny hashes on their
  // known portable route without carrying bulk dispatch into the generic frame.
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
  if flags == 0 && input.len() <= BLOCK_LEN {
    let mut words = *key_words;
    compress_root_block(kernels::Blake3KernelId::Portable, &mut words, CHUNK_START, input);
    return words8_to_le_bytes(&words);
  }

  #[cfg(target_arch = "aarch64")]
  {
    if !secret(flags) && kernel.id == kernels::Blake3KernelId::Aarch64Neon && input.len() == CHUNK_LEN {
      // SAFETY: aarch64 NEON is validated by dispatch before selecting this kernel.
      return unsafe { aarch64::root_hash_one_chunk_root_aarch64(input.as_ptr(), key_words, flags) };
    }
  }

  let mut words = digest_oneshot_words(kernel, key_words, flags, input);
  let digest = words8_to_le_bytes(&words);
  if secret(flags) {
    ct::zeroize_words_no_fence(&mut words);
    ct::zeroize_words_no_fence(key_words);
    ct::zeroize_fence();
  }
  digest
}

#[inline]
fn digest_with_borrowed_key(key: &[u32; 8], flags: u32, input: &[u8]) -> [u8; OUT_LEN] {
  let kernel = dispatch::size_class_kernel(input.len());
  let digest = SecretWords(digest_oneshot_words(kernel, key, flags, input), flags);
  words8_to_le_bytes(&digest.0)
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
    if data.len() <= CHUNK_LEN {
      return words8_to_le_bytes(&chunk_words_const(0, 0, data, ROOT));
    }

    /// Replaces `right` with the parent of `left` and `right`.
    const fn merge(left: &[u32; 8], right: &mut [u32; 8], output_flags: u32) {
      let mut block = [0; 16];
      let (left_words, right_words) = block.split_at_mut(8);
      left_words.copy_from_slice(left);
      right_words.copy_from_slice(right);
      *right = IV;
      compress_in_place_portable(right, &block, 0, BLOCK_LEN_U32, PARENT | output_flags);
    }

    let mut stack = [[0; 8]; CV_STACK_LEN];
    let mut stack_len = 0usize;
    let mut chunk_counter = 0u64;
    // Leave the last chunk for finalization, including an exact full chunk.
    // Completed subtrees are stacked from largest to smallest, one per set bit
    // of the processed chunk count. CV_STACK_LEN covers the u64 byte-length bound.
    while data.len() > CHUNK_LEN {
      let (chunk, rest) = data.split_at(CHUNK_LEN);
      let mut cv = chunk_words_const(0, chunk_counter, chunk, 0);
      chunk_counter = chunk_counter.strict_add(1);
      let mut total = chunk_counter;
      while total & 1 == 0 {
        stack_len = stack_len.strict_sub(1);
        merge(&stack[stack_len], &mut cv, 0);
        total >>= 1;
      }
      stack[stack_len] = cv;
      stack_len = stack_len.strict_add(1);
      data = rest;
    }

    let mut cv = chunk_words_const(0, chunk_counter, data, 0);
    while stack_len > 0 {
      stack_len = stack_len.strict_sub(1);
      // Only the final parent is the root; its output counter is zero.
      merge(&stack[stack_len], &mut cv, if stack_len == 0 { ROOT } else { 0 });
    }
    words8_to_le_bytes(&cv)
  }

  /// Hash many independent inputs: `outputs[i]` becomes `Blake3::digest(inputs[i])`.
  ///
  /// SIMD kernels can share lanes across inputs of at most 1,024 bytes.
  /// AVX-512 also supports different lengths in one group. Larger inputs use the one-shot tree.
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
    let key_words = SecretWords(words8_from_le_bytes_32(key), KEYED_HASH);
    let kernel = dispatch::hasher_dispatch().size_class_kernel(data.len());
    xof_oneshot(kernel, &key_words.0, KEYED_HASH, data)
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
    digest_with_borrowed_key(&context.key_words, DERIVE_KEY_MATERIAL, key_material)
  }

  /// A hasher for the mode in `flags`, with the public IV as its key.
  #[inline]
  fn new_internal(flags: u32) -> Self {
    let dispatch = dispatch::hasher_dispatch();
    let kernel_id = dispatch.stream_kernel_id();
    Self {
      dispatch,
      bulk_kernel_id: kernel_id,
      #[cfg(feature = "parallel")]
      parallel_batch_scratch: parallel::ParallelBatchScratch::default(),
      chunk_state: ChunkState {
        kernel_id,
        chaining_value: IV,
        chunk_counter: 0,
        block: [0; BLOCK_LEN],
        block_len: 0,
        blocks_compressed: 0,
        flags,
      },
      pending_chunk_cv: None,
      pending_cv_chunks: 0,
      key_words: IV,
      cv_stack: [MaybeUninit::uninit(); CV_STACK_LEN],
      cv_stack_len: 0,
    }
  }

  /// Sets the key and starts at chunk `chunk_counter`, in place. A key in the constructor would leave a copy
  /// in the temporary chunk state.
  #[inline]
  fn start(&mut self, key_words: &[u32; 8], chunk_counter: u64) {
    self.key_words = *key_words;
    self.chunk_state.restart(key_words, chunk_counter);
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
    let next_counter = chunk_counter.strict_add(subtree_chunks as u64);

    // The first parent level is the widest. Two leaves already form the final pair.
    const MAX_PARENTS: usize = MAX_SUBTREE_CHUNKS / 2;
    struct Scratch<'a> {
      slots: &'a mut [MaybeUninit<[u32; 8]>],
      secret: bool,
    }
    impl Drop for Scratch<'_> {
      fn drop(&mut self) {
        if self.secret {
          let len = core::mem::size_of_val(self.slots);
          // SAFETY: The exclusive slice covers exactly these bytes. A kernel can unwind
          // after writing only part of a CV, so clearing must accept uninitialized bytes.
          ct::zeroize_uninit(unsafe { core::slice::from_raw_parts_mut(self.slots.as_mut_ptr().cast(), len) });
        }
      }
    }
    let parents = if subtree_chunks == 2 {
      0
    } else {
      subtree_chunks.strict_div(2)
    };
    let mut storage = [MaybeUninit::uninit(); MAX_SUBTREE_CHUNKS + MAX_PARENTS];
    let scratch = Scratch {
      slots: &mut storage[..subtree_chunks.strict_add(parents)],
      secret: secret(flags),
    };
    // SAFETY: Dispatch checked the kernel. The input holds at least this many complete
    // chunks, and the disjoint output holds one CV for each chunk.
    unsafe {
      kernels::hash_many_contiguous_inline(
        self.bulk_kernel_id,
        input.as_ptr(),
        subtree_chunks,
        &self.key_words,
        chunk_counter,
        flags,
        scratch.slots.as_mut_ptr().cast::<u8>(),
      )
    };
    let (leaves, parents) = scratch.slots.split_at_mut(subtree_chunks);
    // SAFETY: The kernel wrote all leaf CVs.
    let mut children = unsafe { leaves.assume_init_mut() };
    let mut out = parents.write_copy_of_slice(&[[0; 8]; MAX_PARENTS][..parents.len()]);
    while children.len() > 2 {
      let pairs = children.len().strict_div(2);
      out = &mut out[..pairs];
      kernels::parent_cvs_many_from_cvs_inline(self.bulk_kernel_id, children, &self.key_words, flags, out);
      core::mem::swap(&mut children, &mut out);
    }

    // The chunk stays empty. Only its counter changes when we commit a subtree.
    self.chunk_state.chunk_counter = next_counter;
    let [left, right] = children
      .as_mut_array()
      .expect("a subtree of two or more chunks ends with one pair");
    if input.len() == subtree_len {
      // Keep the last pair separate so finalization can apply ROOT.
      let half = (subtree_chunks / 2) as u64;
      self.push_subtree(self.bulk_kernel_id, left, half, chunk_counter.strict_add(half));
      self.pending_chunk_cv = Some(*right);
      self.pending_cv_chunks = half;
    } else {
      kernels::parent_cv_inline(self.bulk_kernel_id, left, right, &self.key_words, flags);
      self.push_subtree(self.bulk_kernel_id, right, subtree_chunks as u64, next_counter);
    }
    Some(subtree_len)
  }

  /// Hash complete chunks and the leading blocks of a following partial chunk
  /// in shared SIMD lanes.
  ///
  /// Aligned subtrees would leave the last complete chunks and the partial
  /// chunk's blocks to serial compression. A later update or finalization then
  /// resumes the partial chunk from its retained CV. The pass table of the
  /// one-shot tree chooses the pass and the complete chunks that share it.
  #[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
    all(target_arch = "x86_64", target_feature = "sse2")
  ))]
  #[inline]
  fn try_partial_forest_update(&mut self, input: &[u8]) -> Option<usize> {
    let full_chunks = input.len().strict_div(CHUNK_LEN);
    if self.bulk_kernel_id != TAIL_KERNEL
      || self.chunk_state.len() != 0
      || !(1..16).contains(&full_chunks)
      || input.len().is_multiple_of(CHUNK_LEN)
    {
      return None;
    }
    let pass = tail_lanes(self.bulk_kernel_id, full_chunks, input.len().strict_rem(CHUNK_LEN));
    if pass.is_none() {
      // On Graviton5, a lone chunk runs faster in the portable chunk state.
      if cfg!(target_arch = "aarch64") && !full_chunks.is_multiple_of(4) {
        return None;
      }
      // One aligned subtree needs no forest. Absorb the remaining partial chunk directly.
      if full_chunks >= 2 && aligned_subtree_chunks(full_chunks, self.chunk_state.chunk_counter) == full_chunks {
        let consumed = self.try_subtree_update(input)?;
        self.chunk_state.update(&input[consumed..]);
        return Some(input.len());
      }
    }
    self.partial_forest_update(input, full_chunks, pass);
    Some(input.len())
  }

  // Reduce complete sibling pairs together before committing their canonical
  // frontier. The partial chunk remains unfinalized for the next update.
  #[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
    all(target_arch = "x86_64", target_feature = "sse2")
  ))]
  #[inline(never)]
  fn partial_forest_update(&mut self, input: &[u8], full_chunks: usize, pass: Option<(PartialLanes, usize)>) {
    let counter = self.chunk_state.chunk_counter;
    let next_counter = counter.strict_add(u64::try_from(full_chunks).expect("bounded BLAKE3 forest"));
    let flags = self.chunk_state.flags;

    // Secret modes clear every slot this shape can populate: the complete and
    // partial leaves, and the parents of one level.
    struct Scratch {
      leaves: [[u32; 8]; 16],
      parents: [[u32; 8]; 8],
      full_chunks: usize,
      secret: bool,
    }
    impl Drop for Scratch {
      fn drop(&mut self) {
        if self.secret {
          let full_chunks = self.full_chunks;
          ct::zeroize_words_no_fence(self.leaves[..=full_chunks].as_flattened_mut());
          ct::zeroize_words_no_fence(self.parents[..full_chunks.strict_div(2)].as_flattened_mut());
          core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
      }
    }
    let mut scratch = Scratch {
      leaves: [[0; 8]; 16],
      parents: [[0; 8]; 8],
      full_chunks,
      secret: secret(flags),
    };
    // Without a pass, `hash_many` takes every complete chunk, and the chunk state
    // compresses the partial chunk serially, as in the one-shot tree.
    let prefix = full_chunks.strict_sub(pass.map_or(0, |(_, whole)| whole));
    // SAFETY: the caller selected the dispatched kernel, and any pass for the
    // last `whole` complete chunks, after the CPU features were checked. `input`
    // holds the complete chunks followed by a partial chunk, and the checked
    // counter advance covers every lane. The local outputs are disjoint from the
    // input and from each other.
    let blocks = unsafe {
      if prefix != 0 {
        kernels::hash_many_contiguous_inline(
          self.bulk_kernel_id,
          input.as_ptr(),
          prefix,
          &self.key_words,
          counter,
          flags,
          scratch.leaves.as_mut_ptr().cast::<u8>(),
        );
      }
      pass.map_or(0, |(lanes, _)| {
        lanes(
          &input[prefix.strict_mul(CHUNK_LEN)..],
          &self.key_words,
          counter.strict_add(u64::try_from(prefix).expect("bounded BLAKE3 prefix")),
          flags,
          &mut scratch.leaves[prefix..],
        )
      })
    };

    // The canonical subtrees from `counter`: each holds the largest power of two
    // chunks that fits the rest and divides its first counter. Their sizes rise,
    // then fall, so at each level the subtrees that still hold pairs are
    // adjacent, and one batch compresses all their pairs. At most four sizes
    // rise and four fall below 16 chunks.
    let mut sizes = [0usize; 8];
    let mut subtrees = 0usize;
    let mut offset = 0usize;
    while offset < full_chunks {
      let first = counter.strict_add(u64::try_from(offset).expect("bounded BLAKE3 forest"));
      sizes[subtrees] = aligned_subtree_chunks(full_chunks.strict_sub(offset), first);
      offset = offset.strict_add(sizes[subtrees]);
      subtrees = subtrees.strict_add(1);
    }
    // `leaves` holds the nodes of each subtree in order, and `counts` their number.
    let mut counts = sizes;
    while let Some(first) = counts[..subtrees].iter().position(|&nodes| nodes > 1) {
      let run = counts[first..subtrees].iter().take_while(|&&nodes| nodes > 1).count();
      let start: usize = counts[..first].iter().sum();
      let len: usize = counts[first..first.strict_add(run)].iter().sum();
      let total: usize = counts[..subtrees].iter().sum();
      let pairs = len.strict_div(2);
      kernels::parent_cvs_many_from_cvs_inline(
        self.bulk_kernel_id,
        &scratch.leaves[start..start.strict_add(len)],
        &self.key_words,
        flags,
        &mut scratch.parents[..pairs],
      );
      scratch.leaves[start..start.strict_add(pairs)].copy_from_slice(&scratch.parents[..pairs]);
      scratch
        .leaves
        .copy_within(start.strict_add(len)..total, start.strict_add(pairs));
      for nodes in &mut counts[first..first.strict_add(run)] {
        *nodes = nodes.strict_div(2);
      }
    }
    // Each merge sees the counter after its subtree. The chunk state stays empty
    // until the partial chunk resumes, so advancing its counter in place matches
    // a fresh state at that counter.
    debug_assert_eq!(self.chunk_state.chaining_value, self.key_words);
    for (cv, &size) in scratch.leaves.iter_mut().zip(&sizes[..subtrees]) {
      let chunks = u64::try_from(size).expect("bounded BLAKE3 forest");
      self.chunk_state.chunk_counter = self.chunk_state.chunk_counter.strict_add(chunks);
      self.push_subtree(self.bulk_kernel_id, cv, chunks, self.chunk_state.chunk_counter);
    }
    debug_assert_eq!(self.chunk_state.chunk_counter, next_counter);
    if pass.is_some() {
      self.chunk_state.chaining_value = scratch.leaves[full_chunks];
      self.chunk_state.blocks_compressed = blocks;
    }
    let buffered_start = full_chunks
      .strict_mul(CHUNK_LEN)
      .strict_add(usize::from(blocks).strict_mul(BLOCK_LEN));
    self.chunk_state.update(&input[buffered_start..]);
  }

  /// Hash up to 16 complete chunks at any chunk counter, then commit their canonical subtrees.
  ///
  /// Chaining values stay in little-endian bytes until the stack, because the kernels read and write bytes.
  #[cfg(not(target_endian = "little"))]
  fn try_simd_update_batch(&mut self, input: &[u8]) -> Option<usize> {
    const BATCH: usize = 16;
    let chunks = (input.len() / CHUNK_LEN).min(BATCH);
    if self.chunk_state.len() != 0 || self.bulk_kernel_id.simd_degree() <= 1 || chunks <= 1 {
      return None;
    }
    let flags = self.chunk_state.flags;
    let mut counter = self.chunk_state.chunk_counter;
    let mut cvs = [[0u8; OUT_LEN]; BATCH];
    let mut parents = [[0u8; OUT_LEN]; BATCH / 2];
    // SAFETY: `input` holds `chunks` complete chunks, and `cvs` holds one separate output for each of them.
    // Dispatch checked the CPU features of the kernel.
    unsafe {
      kernels::hash_many_contiguous_inline(
        self.bulk_kernel_id,
        input.as_ptr(),
        chunks,
        &self.key_words,
        counter,
        flags,
        cvs.as_mut_ptr().cast(),
      );
    }

    // Keep the last chunk of the input separate so finalization can apply ROOT.
    let pending = usize::from(input.len() == chunks.strict_mul(CHUNK_LEN));
    let mut rest = &mut cvs[..chunks];
    while rest.len() > pending {
      let size = aligned_subtree_chunks(rest.len().strict_sub(pending), counter);
      let (subtree, next) = rest.split_at_mut(size);
      let mut pairs = size / 2;
      while pairs != 0 {
        let children = &subtree[..pairs.strict_mul(2)];
        kernels::parent_cvs_many_from_bytes_inline(
          self.bulk_kernel_id,
          children,
          &self.key_words,
          flags,
          &mut parents[..pairs],
        );
        subtree[..pairs].copy_from_slice(&parents[..pairs]);
        pairs /= 2;
      }
      let size = u64::try_from(size).expect("BLAKE3 batch size fits in u64");
      counter = counter.strict_add(size);
      self.push_subtree(
        self.bulk_kernel_id,
        &mut words8_from_le_bytes_32(&subtree[0]),
        size,
        counter,
      );
      rest = next;
    }
    if let [last] = rest {
      counter = counter.strict_add(1);
      self.pending_chunk_cv = Some(words8_from_le_bytes_32(last));
      self.pending_cv_chunks = 1;
    }
    self.chunk_state.chunk_counter = counter;
    if secret(flags) {
      ct::zeroize_no_fence(cvs.as_flattened_mut());
      ct::zeroize_no_fence(parents.as_flattened_mut());
      ct::zeroize_fence();
    }
    Some(chunks.strict_mul(CHUNK_LEN))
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
    let key_words = SecretWords(words8_from_le_bytes_32(key), KEYED_HASH);
    let mut hasher = Self::new_internal(KEYED_HASH);
    hasher.start(&key_words.0, 0);
    hasher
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
    let mut hasher = Self::new_internal(DERIVE_KEY_MATERIAL);
    hasher.start(&context.key_words, 0);
    hasher
  }

  /// Moves the chaining value of a complete subtree onto the stack, after it merges each pair that the
  /// subtree completes. `chunks` is the size of the subtree, a power of two. `end` is the chunk counter
  /// after it.
  ///
  /// Secret modes clear `cv` and each popped slot.
  fn push_subtree(&mut self, kernel_id: kernels::Blake3KernelId, cv: &mut [u32; 8], chunks: u64, end: u64) {
    debug_assert!(chunks.is_power_of_two());
    let flags = self.chunk_state.flags;
    let mut total = end >> chunks.trailing_zeros();
    while total & 1 == 0 {
      self.cv_stack_len = self.cv_stack_len.strict_sub(1);
      // SAFETY: each entry below the old `cv_stack_len` holds an initialized CV.
      let left = unsafe { self.cv_stack[usize::from(self.cv_stack_len)].assume_init_mut() };
      kernels::parent_cv_inline(kernel_id, left, cv, &self.key_words, flags);
      if secret(flags) {
        ct::zeroize_words(left);
      }
      total >>= 1;
    }
    self.cv_stack[usize::from(self.cv_stack_len)].write(*cv);
    self.cv_stack_len = self.cv_stack_len.strict_add(1);
    if secret(flags) {
      ct::zeroize_words(cv);
    }
  }

  #[inline]
  fn commit_pending_chunk_cv(&mut self) {
    let Some(source) = &mut self.pending_chunk_cv else {
      return;
    };
    let mut cv = *source;
    if secret(self.chunk_state.flags) {
      // Clear the source payload before changing the discriminant. Assigning
      // `None` alone is not required to overwrite an `Option`'s old payload.
      ct::zeroize_words(source);
    }
    self.pending_chunk_cv = None;
    let chunks = core::mem::take(&mut self.pending_cv_chunks);
    self.push_subtree(self.bulk_kernel_id, &mut cv, chunks, self.chunk_state.chunk_counter);
  }

  #[inline]
  fn advance_full_chunk(&mut self) {
    debug_assert_eq!(self.chunk_state.len(), CHUNK_LEN);
    let mut cv = [0; 8];
    self.chunk_state.output_words(0, &mut cv);
    let end = self.chunk_state.chunk_counter.strict_add(1);
    self.push_subtree(self.chunk_state.kernel_id, &mut cv, 1, end);
    self.chunk_state.restart(&self.key_words, end);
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
    let bulk = self.dispatch.bulk_kernel_id_for_update(input.len());
    self.update_with(input, stream, bulk);
  }

  fn root_output(&self) -> OutputState {
    // SAFETY: Each entry below `cv_stack_len` holds an initialized CV.
    let stack = unsafe { self.cv_stack[..usize::from(self.cv_stack_len)].assume_init_ref() };
    let Some((left, rest)) = stack.split_first() else {
      return self.chunk_state.output();
    };
    let flags = self.chunk_state.flags;
    let kernel = self.chunk_state.kernel_id;
    // Fold the right edge with CV compressions. Only the last pair needs a root output block.
    let mut right = SecretWords([0; 8], flags);
    match &self.pending_chunk_cv {
      Some(cv) => right.0 = *cv,
      None => self.chunk_state.output_words(0, &mut right.0),
    }
    for left in rest.iter().rev() {
      kernels::parent_cv_inline(kernel, left, &mut right.0, &self.key_words, flags);
    }
    parent_output(kernel, left, &right.0, &self.key_words, flags)
  }

  /// Finalize into an extendable output state (XOF).
  #[must_use]
  #[inline]
  pub fn finalize_xof(&self) -> Blake3XofReader {
    Blake3XofReader::new(self.root_output())
  }

  /// Clears the chaining values of the tree.
  #[inline]
  fn clear_tree(&mut self) {
    // SAFETY: Each entry below `cv_stack_len` holds an initialized CV.
    let stack = unsafe { self.cv_stack[..usize::from(self.cv_stack_len)].assume_init_mut() };
    ct::zeroize_words_no_fence(stack.as_flattened_mut());
    if let Some(cv) = &mut self.pending_chunk_cv {
      ct::zeroize_words_no_fence(cv);
    }
    ct::zeroize_fence();
  }
}

impl Drop for Blake3 {
  fn drop(&mut self) {
    ct::zeroize_words_no_fence(&mut self.key_words);
    self.clear_tree();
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
    Self::new_internal(0)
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
    // Single-chunk fast path: compress the current chunk tail without a copy of its state.
    if self.chunk_state.chunk_counter == 0 && self.cv_stack_len == 0 && self.pending_chunk_cv.is_none() {
      let mut words = SecretWords([0; 8], self.chunk_state.flags);
      self.chunk_state.output_words(ROOT, &mut words.0);
      return words8_to_le_bytes(&words.0);
    }

    self.root_output().root_hash_bytes()
  }

  #[inline]
  fn reset(&mut self) {
    // Reset in place. A temporary hasher would leave copies of the key.
    self.clear_tree();
    self.cv_stack_len = 0;
    self.pending_chunk_cv = None;
    #[cfg(feature = "parallel")]
    {
      self.parallel_batch_scratch = parallel::ParallelBatchScratch::default();
    }
    self.chunk_state.restart(&self.key_words, 0);
  }
}

impl_std_io_write_for_digest!(Blake3);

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
  root: OutputState,
  position_within_block: u8,
}

impl core::fmt::Debug for Blake3XofReader {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("Blake3XofReader").finish_non_exhaustive()
  }
}

impl Blake3XofReader {
  #[inline]
  fn new(root: OutputState) -> Self {
    Self {
      root,
      position_within_block: 0,
    }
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
    if secret(u32::from(self.root.flags)) {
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

    if self.position_within_block == 0
      && let Ok(block) = <&mut [u8; OUTPUT_BLOCK_LEN]>::try_from(&mut *out)
    {
      self.fill_full_block_direct(block);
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

/// Compresses the last block of a chunk into `cv` as the root. Only a short block needs a padded copy.
#[inline]
fn compress_root_block(kernel_id: kernels::Blake3KernelId, cv: &mut [u32; 8], flags: u32, tail: &[u8]) {
  let flags = flags | CHUNK_END | ROOT;
  if tail.is_empty() {
    kernels::compress_block_inline(kernel_id, cv, &[0; BLOCK_LEN], 0, 0, flags);
    return;
  }
  if let Ok(block) = <&[u8; BLOCK_LEN]>::try_from(tail) {
    kernels::compress_block_inline(kernel_id, cv, block, 0, BLOCK_LEN_U32, flags);
    return;
  }
  let mut block = [0u8; BLOCK_LEN];
  block[..tail.len()].copy_from_slice(tail);
  let len = u32::try_from(tail.len()).expect("BLAKE3 block length fits in u32");
  kernels::compress_block_inline(kernel_id, cv, &block, 0, len, flags);
  if secret(flags) {
    ct::zeroize(&mut block);
  }
}

/// The root words of an input of two or more blocks within one chunk.
#[inline]
fn digest_chunk_words(kernel: Kernel, key_words: &[u32; 8], flags: u32, input: &[u8]) -> [u32; 8] {
  let mut words = *key_words;
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if one_lane_hashes_exact_blocks(kernel.id, input.len()) {
    let (blocks, _) = input.as_chunks();
    let last = CHUNK_END | ROOT;
    // SAFETY: the policy accepts only the AVX2 and AVX-512 kernels, and dispatch checked their features.
    unsafe {
      if kernel.id == kernels::Blake3KernelId::X86Avx512 {
        x86_64::hash_blocks_avx512(blocks, key_words, 0, flags, last, &mut words);
      } else {
        x86_64::hash_blocks_avx2(blocks, key_words, 0, flags, last, &mut words);
      }
    }
    return words;
  }

  let (prefix, tail) = split_chunk(input);
  cfg_select! {
    all(target_arch = "x86_64", target_feature = "sse2") => {
      if let Ok(block) = <&[u8; BLOCK_LEN]>::try_from(prefix) {
        kernels::compress_block_inline(kernel.id, &mut words, block, 0, BLOCK_LEN_U32, flags | CHUNK_START);
      } else {
        (kernel.chunk_compress_blocks)(&mut words, 0, flags, &mut 0, prefix);
      }
    }
    _ => (kernel.chunk_compress_blocks)(&mut words, 0, flags, &mut 0, prefix),
  }
  compress_root_block(kernel.id, &mut words, flags, tail);
  words
}

/// Whether the one-lane loop of `kernel_id` hashes one chunk of `input_len` bytes in complete blocks faster
/// than one call for each block.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[must_use]
fn one_lane_hashes_exact_blocks(kernel_id: kernels::Blake3KernelId, input_len: usize) -> bool {
  let enabled = match kernel_id {
    kernels::Blake3KernelId::X86Avx2 => dispatch::avx2_hash_many_one_chunk_fast_path(),
    kernels::Blake3KernelId::X86Avx512 => true,
    _ => false,
  };
  let wide_pipeline_min_len = BLOCK_LEN.strict_mul(4);
  enabled
    && input_len.is_multiple_of(BLOCK_LEN)
    && (!dispatch::hash_many_wide_pipeline() || input_len >= wide_pipeline_min_len)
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
                  &key_words,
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
                    key_words: &key_words,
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
            hash_full_chunks_cvs_serial(kernel, &IV, 0, base_counter, &input, &mut cvs);
            let serial = reduce_power_of_two_chunk_cvs_any(kernel, &IV, 0, &cvs, 1);

            for &threads_total in &thread_caps {
              let parallel = reduce_power_of_two_chunk_cvs_any(kernel, &IV, 0, &cvs, threads_total);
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
