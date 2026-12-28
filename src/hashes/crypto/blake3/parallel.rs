use core::mem::MaybeUninit;

use super::{
  BLOCK_LEN, Blake3, Blake3XofReader, CHUNK_LEN, CvBytes, SecretBlock, TREE_GROUP, aligned_subtree_chunks, control,
  hash_full_chunks_cvs_parallel_rayon, hash_full_chunks_cvs_serial, hash_leaves,
  hash_power_of_two_subtree_roots_parallel_rayon, join,
  kernels::{self, Kernel, secret},
  parent_node, reduce_power_of_two_chunk_cvs_any, root_children,
};
use crate::traits::ct;

struct ParallelBatchSpec<'a> {
  input: &'a [u8],
  base_counter: u64,
  batch_chunks: usize,
  commit_chunks: usize,
  threads: usize,
  keep_last_full_chunk: bool,
}

#[derive(Clone, Default)]
pub(super) struct ParallelBatchScratch {
  roots: alloc::vec::Vec<[u32; 8]>,
  leaf_cvs: alloc::vec::Vec<[u32; 8]>,
  zeroize: bool,
}

impl ParallelBatchScratch {
  #[inline]
  fn clear(&mut self) {
    if self.zeroize {
      ct::zeroize_words_no_fence(self.roots.as_flattened_mut());
      ct::zeroize_words_no_fence(self.leaf_cvs.as_flattened_mut());
      core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
    self.roots.clear();
    self.leaf_cvs.clear();
    self.zeroize = false;
  }
}

impl Drop for ParallelBatchScratch {
  fn drop(&mut self) {
    self.clear();
  }
}

impl Blake3 {
  /// Whether a plain hasher sits at a reader-buffer boundary, where
  /// [`Self::try_parallel_reader_update`] can hash one whole buffer.
  #[cfg(all(target_os = "linux", target_endian = "little", target_arch = "aarch64"))]
  #[inline]
  fn parallel_reader_aligned(&self) -> bool {
    const CHUNKS: u64 = (super::io::BUFFER_LEN / CHUNK_LEN) as u64;
    self.chunk_state.flags == 0 && self.chunk_state.len() == 0 && self.chunk_state.chunk_counter.is_multiple_of(CHUNKS)
  }

  /// Whether one whole reader buffer may hash with threads in this state.
  ///
  /// This reads only the static policy tables, so it never starts a pool;
  /// hashing a buffer still applies the full admission policy.
  #[inline]
  pub(super) fn reader_may_thread_full_buffers(&self, reader_path: bool) -> bool {
    const CHUNKS: usize = super::io::BUFFER_LEN / CHUNK_LEN;
    cfg_select! {
      all(target_os = "linux", target_endian = "little", target_arch = "aarch64") => {
        if reader_path
          && self.parallel_reader_aligned()
          && control::policy_may_parallelize(control::ParallelPolicyKind::Oneshot, super::io::BUFFER_LEN, CHUNKS)
        {
          return true;
        }
      }
      _ => {
        let _ = reader_path;
      }
    }
    control::policy_may_parallelize(
      control::streaming_policy_kind_from_flags(self.chunk_state.flags),
      super::io::BUFFER_LEN,
      CHUNKS,
    )
  }

  #[cfg(all(target_os = "linux", target_endian = "little", target_arch = "aarch64"))]
  pub(super) fn try_parallel_reader_update(&mut self, input: &[u8]) -> bool {
    const CHUNKS: usize = super::io::BUFFER_LEN / CHUNK_LEN;
    const HALF: u64 = (CHUNKS / 2) as u64;
    if input.len() != super::io::BUFFER_LEN || !self.parallel_reader_aligned() {
      return false;
    }
    let Some(threads) = control::parallel_policy_threads_with_admission(
      control::ParallelPolicyKind::Oneshot,
      input.len(),
      CHUNKS,
      CHUNKS.strict_sub(1),
    ) else {
      return false;
    };
    let threads = threads.min(rayon::current_num_threads());
    if threads <= 1 {
      return false;
    }

    struct ParentBlock([u8; BLOCK_LEN]);
    impl Drop for ParentBlock {
      fn drop(&mut self) {
        ct::zeroize(&mut self.0);
      }
    }

    let counter = self.chunk_state.chunk_counter;
    let full_counter = counter.strict_add(CHUNKS as u64);
    let budget = usize::try_from(threads.ilog2()).expect("parallel recursion depth fits in usize");
    let mut parent = ParentBlock([0; BLOCK_LEN]);
    compress_subtree_to_parent_node_bytes::<join::RayonJoin>(
      self.chunk_state.kernel,
      &self.key_words,
      counter,
      0,
      input,
      budget,
      &mut parent.0,
    );

    // The aligned buffer is one canonical subtree. Keep its right half pending
    // so EOF can apply ROOT; the next nonempty update commits it at its own level.
    self.commit_pending_chunk_cv();
    let (halves, remainder) = parent.0.as_chunks::<{ super::OUT_LEN }>();
    debug_assert!(remainder.is_empty());
    self.chunk_state.chunk_counter = full_counter;
    let mut left = super::words8_from_le_bytes_32(&halves[0]);
    self.push_subtree(&mut left, HALF, counter.strict_add(HALF));
    self.pending_chunk_cv = Some(super::words8_from_le_bytes_32(&halves[1]));
    self.pending_cv_chunks = HALF;
    true
  }

  #[inline]
  fn streaming_parallel_threads(
    &self,
    input_bytes: usize,
    admission_full_chunks: usize,
    commit_full_chunks: usize,
  ) -> Option<usize> {
    control::streaming_parallel_threads_for_flags(
      self.chunk_state.flags,
      input_bytes,
      admission_full_chunks,
      commit_full_chunks,
    )
  }

  fn commit_parallel_batch(&mut self, batch: ParallelBatchSpec<'_>, scratch: &mut ParallelBatchScratch) {
    let kernel = self.chunk_state.kernel;
    let batch_input = batch.input;
    let base_counter = batch.base_counter;
    let commit = batch.commit_chunks;
    let threads = batch.threads;
    let zeroize = secret(self.chunk_state.flags);

    let mut counter = base_counter;
    let mut offset_chunks = 0usize;
    let mut remaining_commit = commit;

    scratch.clear();
    scratch.zeroize = zeroize;

    while remaining_commit != 0 {
      let size = aligned_subtree_chunks(remaining_commit, counter);
      debug_assert!(size.is_power_of_two());

      let bytes_base = offset_chunks.strict_mul(CHUNK_LEN);
      let subtree_bytes = size.strict_mul(CHUNK_LEN);
      let subtree_end = bytes_base.strict_add(subtree_bytes);
      let subtree_input = &batch_input[bytes_base..subtree_end];

      let size_u64 = u64::try_from(size).expect("a BLAKE3 subtree size fits in u64");
      let mut cv = if size >= threads && (counter == 0 || (counter & size_u64.strict_sub(1)) == 0) {
        const MAX_SUBTREE_CHUNKS: usize = 1 << 12;

        let mut subtree_chunks = size
          .checked_div(threads)
          .expect("parallel BLAKE3 thread count is nonzero");
        subtree_chunks = subtree_chunks.max(1);
        subtree_chunks = subtree_chunks.isolate_highest_one();
        subtree_chunks = subtree_chunks.min(MAX_SUBTREE_CHUNKS).min(size);

        let roots_len = size
          .checked_div(subtree_chunks)
          .expect("parallel BLAKE3 subtree size is nonzero");
        debug_assert!(roots_len.is_power_of_two());
        debug_assert_eq!(roots_len.strict_mul(subtree_chunks), size);

        scratch.roots.resize(roots_len, [0u32; 8]);
        hash_power_of_two_subtree_roots_parallel_rayon(super::SubtreeRootsRequest {
          kernel,
          key_words: &self.key_words,
          flags: self.chunk_state.flags,
          base_counter: counter,
          input: subtree_input,
          subtree_chunks,
          out: &mut scratch.roots,
          threads_total: threads,
        });

        reduce_power_of_two_chunk_cvs_any(kernel, &self.key_words, self.chunk_state.flags, &scratch.roots, threads)
      } else {
        scratch.leaf_cvs.resize(size, [0u32; 8]);
        hash_full_chunks_cvs_parallel_rayon(
          kernel,
          &self.key_words,
          self.chunk_state.flags,
          counter,
          subtree_input,
          &mut scratch.leaf_cvs,
          threads,
        );
        reduce_power_of_two_chunk_cvs_any(
          kernel,
          &self.key_words,
          self.chunk_state.flags,
          &scratch.leaf_cvs,
          threads,
        )
      };

      counter = counter.strict_add(size_u64);
      self.push_subtree(&mut cv, size_u64, counter);

      offset_chunks = offset_chunks.strict_add(size);
      remaining_commit = remaining_commit.strict_sub(size);
    }

    let batch_chunks = u64::try_from(batch.batch_chunks).expect("a BLAKE3 batch size fits in u64");
    let new_counter = base_counter.strict_add(batch_chunks);
    self.chunk_state.restart(&self.key_words, new_counter);
    if batch.keep_last_full_chunk {
      let last_chunk_idx = batch.batch_chunks.strict_sub(1);
      let last_start = last_chunk_idx.strict_mul(CHUNK_LEN);
      let last_end = batch.batch_chunks.strict_mul(CHUNK_LEN);
      let last = &batch_input[last_start..last_end];
      hash_full_chunks_cvs_serial(
        kernel,
        &self.key_words,
        self.chunk_state.flags,
        new_counter.strict_sub(1),
        last,
        core::slice::from_mut(self.pending_chunk_cv.insert([0; 8])),
      );
      self.pending_cv_chunks = 1;
    }
  }

  #[cold]
  #[inline(never)]
  pub(super) fn try_parallel_update_batch(&mut self, input: &[u8]) -> Option<usize> {
    const MAX_PASS_CHUNKS: usize = 1 << 16;

    let full_chunks = input.len() / CHUNK_LEN;
    if full_chunks <= 1 {
      return None;
    }

    let batch = core::cmp::min(full_chunks, MAX_PASS_CHUNKS);
    let base_counter = self.chunk_state.chunk_counter;

    let keep_last_full_chunk = input.len().is_multiple_of(CHUNK_LEN) && batch == full_chunks;
    let commit = if keep_last_full_chunk {
      batch.strict_sub(1)
    } else {
      batch
    };
    if commit == 0 {
      return None;
    }

    let bytes = batch.strict_mul(CHUNK_LEN);
    let threads = self.streaming_parallel_threads(bytes, batch, commit)?;
    if threads <= 1 {
      return None;
    }

    let mut scratch = core::mem::take(&mut self.parallel_batch_scratch);
    let flags = self.chunk_state.flags;
    kernels::scrubbed(self.chunk_state.kernel, secret(flags), || {
      self.commit_parallel_batch(
        ParallelBatchSpec {
          input: &input[..bytes],
          base_counter,
          batch_chunks: batch,
          commit_chunks: commit,
          threads,
          keep_last_full_chunk,
        },
        &mut scratch,
      );
    });
    self.parallel_batch_scratch = scratch;
    Some(bytes)
  }
}

#[inline]
fn left_subtree_len_bytes(input_len: usize) -> usize {
  debug_assert!(input_len > CHUNK_LEN);
  let full_chunks = input_len / CHUNK_LEN;
  let has_partial = !input_len.is_multiple_of(CHUNK_LEN);
  let total_chunks = full_chunks.strict_add(usize::from(has_partial));
  debug_assert!(total_chunks >= 2);

  let left_chunks = if total_chunks.is_power_of_two() {
    total_chunks / 2
  } else {
    total_chunks.isolate_highest_one()
  };
  debug_assert!(left_chunks >= 1 && left_chunks < total_chunks);
  left_chunks.strict_mul(CHUNK_LEN)
}

/// Hashes `input`, whose first chunk has `chunk_counter`, up to at most `out.len()` nodes, and returns them.
///
/// `out` holds a power of two of slots, at least two. A complete subtree of as many chunks, or of more, fills them.
/// Each of `par_budget` levels splits its input into two tasks.
#[inline]
fn compress_subtree_wide_bytes<'a, J: join::Join>(
  kernel: Kernel,
  key_words: &[u32; 8],
  chunk_counter: u64,
  flags: u32,
  input: &[u8],
  out: &'a mut [MaybeUninit<CvBytes>],
  par_budget: usize,
) -> &'a mut [CvBytes] {
  debug_assert!(!input.is_empty());
  let degree = out.len();
  if input.len() <= degree.strict_mul(CHUNK_LEN) {
    return kernels::scrubbed(kernel, secret(flags), || {
      hash_leaves(kernel, key_words, flags, input, chunk_counter, out)
    });
  }

  let (left, right) = input.split_at(left_subtree_len_bytes(input.len()));
  let left_chunks = u64::try_from(left.len() / CHUNK_LEN).expect("a BLAKE3 subtree chunk count fits in u64");
  let right_counter = chunk_counter.strict_add(left_chunks);
  let mut children = [const { MaybeUninit::uninit() }; 2 * TREE_GROUP];
  let (left_out, right_out) = children[..degree.strict_mul(2)].split_at_mut(degree);
  let next_budget = par_budget.saturating_sub(1);
  let (left_len, right_len) = if par_budget == 0 {
    let subtree = compress_subtree_wide_bytes::<join::SerialJoin>;
    (
      subtree(kernel, key_words, chunk_counter, flags, left, left_out, 0).len(),
      subtree(kernel, key_words, right_counter, flags, right, right_out, 0).len(),
    )
  } else {
    let subtree = compress_subtree_wide_bytes::<J>;
    J::join(
      || subtree(kernel, key_words, chunk_counter, flags, left, left_out, next_budget).len(),
      || subtree(kernel, key_words, right_counter, flags, right, right_out, next_budget).len(),
    )
  };
  // The left subtree is complete and has at least `degree` chunks, so the nodes have no gap.
  assert_eq!(left_len, degree);
  // SAFETY: each call returned the slots that it initialized, and the left call filled all of its slots.
  let children = unsafe { children[..degree.strict_add(right_len)].assume_init_mut() };
  let parents = kernels::scrubbed(kernel, secret(flags), || {
    kernels::parent_level(kernel, children, key_words, flags, out)
  });
  if secret(flags) {
    ct::zeroize(children.as_flattened_mut());
  }
  parents
}

/// Hashes `input`, whose first chunk has `chunk_counter`, up to the two children of its root, and writes them to `out`.
#[inline]
fn compress_subtree_to_parent_node_bytes<J: join::Join>(
  kernel: Kernel,
  key_words: &[u32; 8],
  chunk_counter: u64,
  flags: u32,
  input: &[u8],
  par_budget: usize,
  out: &mut [u8; BLOCK_LEN],
) {
  debug_assert!(input.len() > CHUNK_LEN);

  // Sixteen lanes take two groups in one pass. A smaller task has one group, so that it stays small enough to steal.
  let degree = match kernel.simd_degree() {
    16 if input.len() >> par_budget >= TREE_GROUP * CHUNK_LEN => TREE_GROUP,
    degree => degree.max(2),
  };
  let mut storage = [const { MaybeUninit::<CvBytes>::uninit() }; 2 * TREE_GROUP];
  let (slots, higher) = storage.split_at_mut(degree);
  let nodes = compress_subtree_wide_bytes::<J>(kernel, key_words, chunk_counter, flags, input, slots, par_budget);
  *out = *root_children(kernel, key_words, flags, nodes, higher);
  if secret(flags) {
    let len = core::mem::size_of_val(&storage);
    // SAFETY: the exclusive array covers exactly these bytes, and each of them can stay uninitialized.
    ct::zeroize_uninit(unsafe { core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), len) });
  }
}

#[inline]
pub(super) fn root_output_oneshot_join_parallel(
  kernel: Kernel,
  key_words: &[u32; 8],
  flags: u32,
  input: &[u8],
  threads: usize,
) -> Blake3XofReader {
  debug_assert!(input.len() > CHUNK_LEN);
  debug_assert!(threads > 1);

  // Give every admitted worker a subtree. Rounding down leaves workers stealing from empty queues.
  // The thread count is bounded by the number of complete 1 KiB chunks.
  let budget = usize::try_from(threads.next_power_of_two().ilog2()).expect("parallel recursion depth fits in usize");
  // Eight leaves still take about 30 µs at 256 KiB on Intel Windows (Bench 49445035138).
  // Leave a second group per worker available to steal. Recursion stops at one SIMD group.
  #[cfg(all(target_os = "windows", target_arch = "x86_64", target_feature = "sse2"))]
  let budget =
    if threads > 4 && kernel == Kernel::X86Avx512 && !crate::platform::caps().has(crate::platform::caps::x86::AMD) {
      budget.strict_add(1)
    } else {
      budget
    };

  let mut children = SecretBlock([0; BLOCK_LEN], flags);
  let subtree = compress_subtree_to_parent_node_bytes::<join::RayonJoin>;
  subtree(kernel, key_words, 0, flags, input, budget, &mut children.0);
  parent_node(kernel, &children.0, key_words, flags)
}

#[cfg(all(test, target_os = "linux", target_endian = "little", target_arch = "aarch64"))]
mod reader_tests {
  use super::{super::words8_to_le_bytes, *};
  use crate::traits::Digest as _;
  use blake3::hazmat::HasherExt as _;

  #[test]
  fn parallel_reader_matches_portable_and_upstream_at_large_counters() {
    let pool = rayon::ThreadPoolBuilder::new()
      .num_threads(4)
      .build()
      .expect("four-worker test pool");
    pool.install(|| {
      let len = super::super::io::BUFFER_LEN;
      if control::parallel_policy_threads_with_admission(
        control::ParallelPolicyKind::Oneshot,
        len,
        len / CHUNK_LEN,
        len / CHUNK_LEN - 1,
      )
      .is_none()
      {
        return;
      }
      let storage: alloc::vec::Vec<u8> = (0..len + 1)
        .map(|i| u8::try_from(i % 251).expect("a residue below 251 fits a byte"))
        .collect();
      let input = &storage[1..];
      for counter in [0, 1024, (1u64 << 32) - 1024, 1 << 32, 1 << 40, (1 << 54) - 2048] {
        let mut ours = Blake3::new();
        ours.chunk_state.restart(&ours.key_words, counter);
        assert!(ours.try_parallel_reader_update(input));
        assert_eq!(ours.pending_cv_chunks, 512);
        assert_eq!(ours.chunk_state.chunk_counter, counter + 1024);
        let actual = words8_to_le_bytes(ours.root_output().chaining_value());

        let mut reference = blake3::Hasher::new();
        reference.set_input_offset(counter * CHUNK_LEN as u64).update(input);
        assert_eq!(actual, reference.finalize_non_root(), "upstream counter={counter}");

        let mut portable = Blake3::new();
        portable.chunk_state.kernel = Kernel::Portable;
        portable.chunk_state.restart(&portable.key_words, counter);
        portable.update(input);
        assert_eq!(
          actual,
          words8_to_le_bytes(portable.root_output().chaining_value()),
          "Portable counter={counter}"
        );
      }
    });
  }
}
