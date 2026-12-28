//! One vector pass for the last complete chunks of an input and the partial chunk after them.

use super::{
  BLOCK_LEN, CHUNK_LEN, TREE_GROUP, dispatch,
  kernels::{InputFlags, Kernel},
};

/// Hashes complete chunks, and blocks of the partial chunk after them, in one pass of `lanes` lanes.
///
/// Writes the CVs of the complete chunks to `out`, then the CV of the partial chunk, all in little-endian bytes. Returns
/// the number of blocks that this last CV covers. It can cover the last block only when `flags.last` ends the chunk;
/// otherwise, the caller compresses the rest. This function stays out of line, so that a scrub covers it.
///
/// # Safety
///
/// [`has_passes`] accepts `kernel`, which is the one of this CPU, and `lanes` is a width in the table of [`passes`].
/// `input` holds at least one complete chunk, but fewer than `lanes`, and then 1 to 1,023 bytes. With `flags.last` at
/// zero, those have at least two blocks. `out` is writable for a chaining value for each of them and does not overlap
/// `input`, and `counter` permits that many successors.
#[inline(never)]
pub(super) unsafe fn hash_lanes(
  kernel: Kernel,
  lanes: u8,
  input: &[u8],
  key: &[u32; 8],
  counter: u64,
  flags: InputFlags,
  out: *mut u8,
) -> u8 {
  // SAFETY: the caller provides the CPU features of the kernel, and the contract of each pass.
  unsafe {
    cfg_select! {
      target_arch = "x86_64" => {
        use super::x86_64::{avx512, row_lanes};
        match lanes {
          4 => {
            let partial = input.len().strict_rem(CHUNK_LEN);
            let blocks = partial.div_ceil(BLOCK_LEN).strict_sub(usize::from(flags.last == 0));
            // A chunk that stays open keeps its last block.
            let end = input
              .len()
              .strict_sub(partial.saturating_sub(blocks.strict_mul(BLOCK_LEN)));
            let output = row_lanes::Output::Chunks;
            row_lanes::hash_chunks(kernel, key.as_ptr().cast(), &input[..end], counter, flags, output, out);
            u8::try_from(blocks).expect("a BLAKE3 chunk has sixteen blocks")
          }
          8 => avx512::hash_chunks_and_partial8_avx512vl(input, key, counter, flags.each, out),
          _ => avx512::hash_chunks_and_partial16(input, key, counter, flags.each, out),
        }
      }
      _ => {
        debug_assert_eq!((lanes, kernel.simd_degree()), (4, 4));
        super::aarch64::hash_chunks_and_partial_neon(input, key, counter, flags.each, out)
      }
    }
  }
}

/// One pass that hashes the trailing complete chunks of a final group with its partial chunk.
#[derive(Clone, Copy)]
pub(super) struct TailPass {
  lanes: u8,
  /// Trailing complete chunks that share the pass with the partial chunk.
  whole: u8,
  /// The fewest blocks in the partial chunk for which the pass costs less than serial work.
  min_blocks: u8,
}

/// The pass for each count of complete chunks before a final partial chunk.
pub(super) type TailPasses = [Option<TailPass>; TREE_GROUP];

/// Whether `kernel` has passes for a last partial chunk.
#[inline]
pub(super) fn has_passes(kernel: Kernel) -> bool {
  cfg_select! {
    target_arch = "x86_64" => kernel.has_avx512(),
    _ => kernel != Kernel::Portable,
  }
}

/// Chooses how a one-shot input hashes its final group: `full` complete chunks, then a partial chunk
/// of `partial_len` bytes, which can be zero.
///
/// Returns the lanes of a pass and the number of trailing complete chunks that share it with the
/// partial chunk, or `None` when serial work costs less. The remaining chunks take
/// [`hash_many`](super::kernels::hash_many).
#[inline]
pub(super) fn tail_lanes(kernel: Kernel, full: usize, partial_len: usize) -> Option<(u8, usize)> {
  if !has_passes(kernel) {
    return None;
  }
  let pass = (*dispatch::tail_passes()?.get(full)?)?;
  (partial_len.div_ceil(BLOCK_LEN) >= usize::from(pass.min_blocks)).then_some((pass.lanes, usize::from(pass.whole)))
}

/// Builds the pass table of a kernel from the cost of each route.
///
/// Costs count one-lane block compressions; a lone chunk costs 16. On AArch64, a NEON pass costs 35, and a group of
/// four chunks 23 with SVE2. A pass leaves the last block of the partial chunk, and the serial route compresses each
/// of its blocks alone.
pub(super) fn passes(kernel: Kernel) -> TailPasses {
  if !has_passes(kernel) {
    return [None; TREE_GROUP];
  }
  cfg_select! {
    target_arch = "x86_64" => {
      // The groups have 1, 2, 4, 8, and 16 lanes, and `hash_many` rounds a last group up to one of them. On Zen 5, a
      // pair of groups takes 17 to 32 chunks.
      let (groups, pair, passes): ([usize; 5], usize, [(u8, usize); 3]) = if kernel == Kernel::X86Zen5 {
        ([16, 19, 19, 32, 33], 42, [(4, 19), (8, 34), (16, 38)])
      } else {
        ([16, 16, 17, 30, 43], usize::MAX, [(4, 17), (8, 32), (16, 56)])
      };
      let group = |chunks: usize| groups[chunks.next_power_of_two().trailing_zeros() as usize];
      let hash_many = |chunks: usize| match chunks {
        0 => 0,
        1..=16 => group(chunks),
        _ => group(16).strict_add(group(chunks.strict_sub(16))).min(pair),
      };
    }
    _ => {
      let group = match kernel {
        #[cfg(target_os = "linux")]
        Kernel::Aarch64Sve2 => 23,
        _ => 35,
      };
      // One or two chunks after the groups run alone. Three take one NEON pass.
      let hash_many = |chunks: usize| {
        chunks
          .strict_div(4)
          .strict_mul(group)
          .strict_add([0, 16, 32, 35][chunks.strict_rem(4)])
      };
      let passes: [(u8, usize); 1] = [(4, 35)];
    }
  }
  core::array::from_fn(|full| {
    let mut best: Option<(usize, u8, usize)> = None;
    for (lanes, cost) in passes {
      let width = usize::from(lanes);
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
