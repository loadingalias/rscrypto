//! One vector pass for the last complete chunks of an input and the partial chunk after them.

use super::{BLOCK_LEN, CHUNK_LEN, dispatch, kernels::Kernel};
use crate::platform::Caps;

/// Hashes complete chunks, and the leading blocks of the partial chunk after them, in one pass of `lanes` lanes.
///
/// Fills the complete chunks' CVs, then the partial chunk's CV before its last buffered block, and returns that
/// chunk's compressed-block count. This function stays out of line, so that a scrub covers it.
///
/// # Safety
///
/// [`has_passes`] accepts the kernel of this CPU, and `lanes` is a width in the table of [`passes`]. `input` holds
/// at least one complete chunk, but fewer than `lanes`, and then 1 to 1,023 bytes. `out` holds a chaining value
/// for each of them, and `counter` permits that many successors.
#[inline(never)]
pub(super) unsafe fn hash_lanes(
  lanes: u8,
  input: &[u8],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: &mut [[u32; 8]],
) -> u8 {
  // SAFETY: the caller provides the CPU features of the kernel, and the contract of each pass.
  unsafe {
    cfg_select! {
      target_arch = "x86_64" => {
        use super::x86_64::avx512;
        match lanes {
          4 => avx512::hash_chunks_and_partial4_avx512vl(input, key, counter, flags, out),
          8 => avx512::hash_chunks_and_partial8_avx512vl(input, key, counter, flags, out),
          _ => avx512::hash_chunks_and_partial16(input, key, counter, flags, out),
        }
      }
      _ => {
        debug_assert_eq!(lanes, 4);
        super::aarch64::hash_chunks_and_partial_neon(input, key, counter, flags, out)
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
pub(super) type TailPasses = [Option<TailPass>; 16];

/// Whether `kernel` has passes for a last partial chunk.
#[inline]
pub(super) fn has_passes(kernel: Kernel) -> bool {
  cfg_select! {
    target_arch = "x86_64" => kernel == Kernel::X86Avx512,
    _ => kernel != Kernel::Portable,
  }
}

/// Chooses how a one-shot input hashes its final group: `full` complete chunks, then a partial chunk
/// of `partial_len` bytes.
///
/// Returns the lanes of a pass and the number of trailing complete chunks that share it with the
/// partial chunk, or `None` when serial work costs less. The remaining chunks take
/// [`hash_many`](super::kernels::hash_many).
#[inline]
pub(super) fn tail_lanes(kernel: Kernel, full: usize, partial_len: usize) -> Option<(u8, usize)> {
  if !has_passes(kernel) {
    return None;
  }
  let pass = dispatch::tail_passes()?[full]?;
  (partial_len.div_ceil(BLOCK_LEN) >= usize::from(pass.min_blocks)).then_some((pass.lanes, usize::from(pass.whole)))
}

/// Builds the pass table of a CPU from the cost of each route.
///
/// Costs count one-lane block compressions; a lone chunk costs 16. Benches 49217829512 and
/// 49226717760 give each figure. On Intel, the four-, eight- and sixteen-lane passes cost 29, 32
/// and 56, and the assembly lane groups of `hash_many` cost 17 for two or four lanes and 33 for
/// eight. On Zen 5, the passes cost 18, 20 and 22, and an eight-lane group 20. On AArch64, a NEON
/// pass costs 35, and a group of four chunks 23 with SVE2. A pass leaves the last block of the
/// partial chunk, and the serial route compresses each of its blocks alone.
pub(super) fn passes(kernel: Kernel, caps: Caps) -> TailPasses {
  if !has_passes(kernel) {
    return [None; 16];
  }
  cfg_select! {
    target_arch = "x86_64" => {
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
      let passes: [(u8, usize); 3] = [(4, four), (8, eight), (16, sixteen)];
    }
    _ => {
      let group = if cfg!(target_os = "linux") && caps.has(crate::platform::caps::aarch64::SVE2) {
        23
      } else {
        35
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
