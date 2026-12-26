//! The parts that the four-lane kernels share: NEON, portable SIMD, and WebAssembly SIMD128.

use super::{
  BLOCK_LEN, OUT_LEN,
  kernels::{CompressBlocks, counter_after, hash_each},
};

/// A kernel for four inputs of one length. It has the contract of
/// [`hash_many`](super::kernels::hash_many).
pub(super) type Hash4<const LEN: usize> = unsafe fn([&[u8; LEN]; 4], &[u32; 8], u64, u32, *mut u8);

/// Hashes the inputs in groups of four.
///
/// Three last inputs also take a group, which costs less than three single inputs. One or two inputs cost
/// less in the one-lane code.
///
/// # Safety
///
/// As [`hash_many`](super::kernels::hash_many), and the CPU supports `hash4`.
#[inline(always)]
pub(super) unsafe fn hash_groups<const LEN: usize>(
  hash4: Hash4<LEN>,
  one_lane: CompressBlocks,
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  let (groups, rest) = inputs.as_chunks::<4>();
  for group in groups {
    // SAFETY: the caller provides the CPU features and one writable chaining value for each input.
    unsafe {
      hash4(group.each_ref(), key, counter, flags, out);
      out = out.add(4 * OUT_LEN);
    }
    counter = counter_after::<LEN>(counter, 4);
  }
  // SAFETY: as above, and `cvs` holds four chaining values.
  unsafe {
    if let [first, second, third] = rest {
      let mut cvs = [[0u8; OUT_LEN]; 4];
      hash4(
        [first, second, third, third],
        key,
        counter,
        flags,
        cvs.as_mut_ptr().cast(),
      );
      core::ptr::copy_nonoverlapping(cvs.as_ptr(), out.cast(), 3);
    } else {
      hash_each(one_lane, rest, key, counter, flags, out);
    }
  }
}

/// A kernel for four consecutive root-output blocks of one node: the chaining value, the block, the counter
/// of the first output block, the block length, the flags, and the output.
pub(super) type RootOutput4 = unsafe fn(&[u32; 8], &[u8; BLOCK_LEN], u64, u32, u32, &mut [[u8; BLOCK_LEN]; 4]);

/// Writes groups of four consecutive root-output blocks.
///
/// # Safety
///
/// The CPU supports `output4`.
#[inline(always)]
pub(super) unsafe fn root_output_groups(
  output4: RootOutput4,
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  mut counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  for group in out.as_chunks_mut().0 {
    // SAFETY: the caller provides the CPU features.
    unsafe { output4(cv, block, counter, block_len, flags, group) };
    counter = counter.wrapping_add(4);
  }
}
