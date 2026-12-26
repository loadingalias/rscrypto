//! Each SIMD lane hashes one independent message. A lane ends on its own
//! final block. Keep the other chaining values and fill the vacated lanes.

use core::mem::MaybeUninit;

use super::{
  BLOCK_SIZE, Blake2bCounter, Kernel, finish_nonempty, init_unkeyed_fixed_state,
  kernels::{IV, SIGMA},
  write_output,
};
use crate::platform::caps;

#[cfg(target_arch = "x86_64")]
const WIDTH: usize = 8;
#[cfg(target_arch = "aarch64")]
const WIDTH: usize = 2;

// A suspended message has consumed whole blocks and has at least one byte left.
#[derive(Clone, Copy, Default)]
struct Pending {
  index: usize,
  offset: usize,
  state: [u64; 8],
}

#[derive(Default)]
struct Queue {
  next: usize,
  pending: [Pending; WIDTH],
  count: usize,
}

type Compress<const W: usize> = unsafe fn(&mut [[u64; W]; 8], [&[u8; BLOCK_SIZE]; W], [u64; W], [u64; W]);

impl Queue {
  fn remaining(&self, total: usize) -> usize {
    total.strict_sub(self.next).strict_add(self.count)
  }

  /// # Safety
  ///
  /// The CPU must support the chosen compression function.
  unsafe fn run<const W: usize, const N: usize>(
    &mut self,
    inputs: &[&[u8]],
    outputs: &mut [[u8; N]],
    nn: u8,
    min_lanes: usize,
    compress: Compress<W>,
  ) {
    let initial = init_unkeyed_fixed_state(nn).map(|word| [word; W]);
    let mut padding = [MaybeUninit::<[u8; BLOCK_SIZE]>::uninit(); W];
    loop {
      let active = self.remaining(inputs.len()).min(W);
      if active < min_lanes {
        break;
      }
      let mut h = initial;
      let mut indices = [0; W];
      let mut offsets = [0; W];
      // Pop from the end. Narrowing from eight lanes to four never moves queued states.
      let resumed = self.count.min(W);
      self.count = self.count.strict_sub(resumed);
      for (i, job) in self.pending[self.count..].iter().take(resumed).enumerate() {
        indices[i] = job.index;
        offsets[i] = job.offset;
        for (row, word) in h.iter_mut().zip(job.state) {
          row[i] = word;
        }
      }
      for index in &mut indices[resumed..active] {
        *index = self.next;
        self.next = self.next.strict_add(1);
      }
      // Repeat lane zero in unused lanes so they cannot shorten the common prefix.
      // Discard their results. Only active lanes own output slots or pending states.
      let mut rest: [&[u8]; W] = core::array::from_fn(|i| {
        let lane = if i < active { i } else { 0 };
        &inputs[indices[lane]][offsets[lane]..]
      });
      // Leave at least one byte for the shortest nonempty message's final block.
      let shortest = rest.iter().map(|msg| msg.len()).min().expect("nonzero SIMD width");
      if shortest > BLOCK_SIZE {
        let count = shortest.strict_sub(1) / BLOCK_SIZE;
        let bytes = count.strict_mul(BLOCK_SIZE);
        let runs = rest.each_mut().map(|msg| {
          msg
            .split_off(..bytes)
            .expect("common prefix")
            .as_chunks::<BLOCK_SIZE>()
            .0
        });
        for block in 0..count {
          let blocks = runs.map(|run| &run[block]);
          offsets = offsets.map(|offset| offset.strict_add(BLOCK_SIZE));
          // SAFETY: dispatch checked the CPU. Each run holds count whole non-final blocks.
          unsafe { compress(&mut h, blocks, offsets.map(|n| n as u64), [0; W]) };
        }
      }

      let mut flags = [0u64; W];
      let mut blocks = [&[0u8; BLOCK_SIZE]; W];
      for (i, pad) in padding.iter_mut().enumerate() {
        let msg = rest[i];
        blocks[i] = if let Some(block) = msg.first_chunk() {
          block
        } else {
          let block = pad.write([0; BLOCK_SIZE]);
          block[..msg.len()].copy_from_slice(msg);
          block
        };
        offsets[i] = offsets[i].strict_add(msg.len().min(BLOCK_SIZE));
        if msg.len() <= BLOCK_SIZE {
          flags[i] = u64::MAX;
        }
      }
      // SAFETY: dispatch checked the CPU. Each block is complete and initialized.
      // Each input fits in usize, so the high word of every byte counter is zero.
      unsafe { compress(&mut h, blocks, offsets.map(|n| n as u64), flags) };
      for i in 0..active {
        let index = indices[i];
        let state = core::array::from_fn(|word| h[word][i]);
        if flags[i] != 0 {
          write_output(&state, nn, &mut outputs[index]);
        } else {
          self.pending[self.count] = Pending {
            index,
            offset: offsets[i],
            state,
          };
          self.count = self.count.strict_add(1);
        }
      }
    }
  }
}

/// Return the first unstarted input. The caller handles any short tail.
pub(super) fn digest<const N: usize>(inputs: &[&[u8]], outputs: &mut [[u8; N]], nn: u8) -> usize {
  if inputs.len() < 2 {
    return 0;
  }
  let caps = crate::platform::caps();
  let mut queue = Queue::default();
  #[cfg(target_arch = "x86_64")]
  {
    use caps::x86::{AVX2, AVX512F, AVX512VL};
    if inputs.len() > 4 && caps.has(AVX512F) {
      // SAFETY: the CPU supports AVX-512F.
      unsafe { queue.run(inputs, outputs, nn, 5, avx512::compress) };
    }
    let left = queue.remaining(inputs.len());
    if left >= 2 && caps.has(AVX512F.union(AVX512VL)) {
      // SAFETY: AVX-512F and AVX-512VL cover the 256-bit rotates and the AVX2 loads.
      unsafe { queue.run(inputs, outputs, nn, 2, avx512vl::compress) };
    } else if left >= 3 && caps.has(AVX2) {
      // SAFETY: the CPU supports AVX2.
      unsafe { queue.run(inputs, outputs, nn, 3, avx2::compress) };
    }
  }
  #[cfg(target_arch = "aarch64")]
  if caps.has(caps::aarch64::NEON.union(caps::aarch64::SHA3)) {
    // SAFETY: the CPU supports the NEON SHA-3 instructions.
    unsafe { queue.run(inputs, outputs, nn, 2, sha3::compress) };
  }
  for job in &mut queue.pending[..queue.count] {
    let rest = &inputs[job.index][job.offset..];
    let t = Blake2bCounter::zero().plus_len(job.offset as u64);
    finish_nonempty(&mut job.state, t, rest, &mut [0; BLOCK_SIZE], Kernel::active());
    write_output(&job.state, nn, &mut outputs[job.index]);
  }
  queue.next
}

// Each vector holds one word from every message. The diagonal step changes
// register indices, so the rounds need no cross-lane permutations.
macro_rules! define_kernel {
  ($target:literal, $width:literal, $word:ty, $add:ident, $xor:ident) => {
    /// # Safety
    ///
    /// The caller must enable this kernel's target features.
    // Keep debug builds below the stack frame limit.
    #[cfg_attr(debug_assertions, inline)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn round(v: &mut [$word; 16], m: &[$word; 16], s: &[u8; 16]) {
      macro_rules! g {
        ($a:literal, $b:literal, $c:literal, $d:literal, $x:literal, $y:literal) => {{
          v[$a] = $add($add(v[$a], m[s[$x] as usize]), v[$b]);
          v[$d] = xar!(v[$d], v[$a], 32);
          v[$c] = $add(v[$c], v[$d]);
          v[$b] = xar!(v[$b], v[$c], 24);
          v[$a] = $add($add(v[$a], m[s[$y] as usize]), v[$b]);
          v[$d] = xar!(v[$d], v[$a], 16);
          v[$c] = $add(v[$c], v[$d]);
          v[$b] = xar!(v[$b], v[$c], 63);
        }};
      }
      // SAFETY: the compression entry point enables this instruction set.
      unsafe {
        g!(0, 4, 8, 12, 0, 1);
        g!(1, 5, 9, 13, 2, 3);
        g!(2, 6, 10, 14, 4, 5);
        g!(3, 7, 11, 15, 6, 7);
        g!(0, 5, 10, 15, 8, 9);
        g!(1, 6, 11, 12, 10, 11);
        g!(2, 7, 8, 13, 12, 13);
        g!(3, 4, 9, 14, 14, 15);
      }
    }

    /// # Safety
    ///
    /// The caller must check the target features of this kernel.
    #[target_feature(enable = $target)]
    pub(super) unsafe fn compress(
      h: &mut [[u64; $width]; 8],
      blocks: [&[u8; BLOCK_SIZE]; $width],
      counters: [u64; $width],
      flags: [u64; $width],
    ) {
      // SAFETY: each vector has exactly $width initialized u64 lanes. All
      // conversions are by value. The target features cover load and round.
      unsafe {
        let m = load(blocks);
        let state = core::mem::transmute::<[[u64; $width]; 8], [$word; 8]>(*h);
        let iv = core::mem::transmute::<[[u64; $width]; 8], [$word; 8]>(IV.map(|x| [x; $width]));
        let mut v = [
          state[0],
          state[1],
          state[2],
          state[3],
          state[4],
          state[5],
          state[6],
          state[7],
          iv[0],
          iv[1],
          iv[2],
          iv[3],
          $xor(iv[4], core::mem::transmute::<[u64; $width], $word>(counters)),
          iv[5],
          $xor(iv[6], core::mem::transmute::<[u64; $width], $word>(flags)),
          iv[7],
        ];
        round(&mut v, &m, &SIGMA[0]);
        round(&mut v, &m, &SIGMA[1]);
        round(&mut v, &m, &SIGMA[2]);
        round(&mut v, &m, &SIGMA[3]);
        round(&mut v, &m, &SIGMA[4]);
        round(&mut v, &m, &SIGMA[5]);
        round(&mut v, &m, &SIGMA[6]);
        round(&mut v, &m, &SIGMA[7]);
        round(&mut v, &m, &SIGMA[8]);
        round(&mut v, &m, &SIGMA[9]);
        round(&mut v, &m, &SIGMA[0]);
        round(&mut v, &m, &SIGMA[1]);
        let (lo, hi) = v.split_at(8);
        for i in 0..8 {
          h[i] = core::mem::transmute::<$word, [u64; $width]>($xor(state[i], $xor(lo[i], hi[i])));
        }
      }
    }
  };
}

#[cfg(target_arch = "aarch64")]
mod sha3 {
  use core::arch::aarch64::*;

  use super::{BLOCK_SIZE, IV, SIGMA};

  macro_rules! xar {
    ($a:expr, $b:expr, $r:literal) => {
      vxarq_u64::<$r>($a, $b)
    };
  }

  define_kernel!("sha3", 2, uint64x2_t, vaddq_u64, veorq_u64);

  /// # Safety
  ///
  /// The caller must enable NEON.
  #[inline(always)]
  unsafe fn load(blocks: [&[u8; BLOCK_SIZE]; 2]) -> [uint64x2_t; 16] {
    // SAFETY: the caller enables NEON. The eight unaligned 16-byte loads
    // per block cover exactly the 128 input bytes.
    unsafe {
      let mut m = [vdupq_n_u64(0); 16];
      for (i, pair) in m.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let offset = i.strict_mul(16);
        let a = vreinterpretq_u64_u8(vld1q_u8(blocks[0].as_ptr().add(offset)));
        let b = vreinterpretq_u64_u8(vld1q_u8(blocks[1].as_ptr().add(offset)));
        *pair = [vzip1q_u64(a, b), vzip2q_u64(a, b)];
      }
      m
    }
  }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
  use core::arch::x86_64::*;

  use super::{
    super::x86_64::{Avx2, Rotate},
    BLOCK_SIZE, IV, SIGMA,
  };

  macro_rules! xar {
    ($a:expr, $b:expr, 32) => {
      Avx2::ror32(_mm256_xor_si256($a, $b))
    };
    ($a:expr, $b:expr, 24) => {
      Avx2::ror24(_mm256_xor_si256($a, $b))
    };
    ($a:expr, $b:expr, 16) => {
      Avx2::ror16(_mm256_xor_si256($a, $b))
    };
    ($a:expr, $b:expr, 63) => {
      Avx2::ror63(_mm256_xor_si256($a, $b))
    };
  }

  define_kernel!("avx2", 4, __m256i, _mm256_add_epi64, _mm256_xor_si256);

  /// # Safety
  ///
  /// The caller must enable AVX2.
  #[inline(always)]
  pub(super) unsafe fn load(blocks: [&[u8; BLOCK_SIZE]; 4]) -> [__m256i; 16] {
    // SAFETY: the caller enables AVX2. Each unaligned load reads 32
    // bytes at byte offset 0, 32, 64, or 96 of a complete block.
    unsafe {
      let mut m = [_mm256_setzero_si256(); 16];
      for (i, group) in m.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let offset = i.strict_mul(32);
        let [a, b, c, d] = blocks.map(|block| _mm256_loadu_si256(block.as_ptr().add(offset).cast()));
        let ab0 = _mm256_unpacklo_epi64(a, b);
        let ab1 = _mm256_unpackhi_epi64(a, b);
        let cd0 = _mm256_unpacklo_epi64(c, d);
        let cd1 = _mm256_unpackhi_epi64(c, d);
        *group = [
          _mm256_permute2x128_si256::<0x20>(ab0, cd0),
          _mm256_permute2x128_si256::<0x20>(ab1, cd1),
          _mm256_permute2x128_si256::<0x31>(ab0, cd0),
          _mm256_permute2x128_si256::<0x31>(ab1, cd1),
        ];
      }
      m
    }
  }
}

#[cfg(target_arch = "x86_64")]
mod avx512vl {
  use core::arch::x86_64::*;

  use super::{BLOCK_SIZE, IV, SIGMA, avx2::load};

  macro_rules! xar {
    ($a:expr, $b:expr, $r:literal) => {
      _mm256_ror_epi64::<$r>(_mm256_xor_si256($a, $b))
    };
  }

  define_kernel!("avx512f,avx512vl", 4, __m256i, _mm256_add_epi64, _mm256_xor_si256);
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
  use core::arch::x86_64::*;

  use super::{BLOCK_SIZE, IV, SIGMA};

  macro_rules! xar {
    ($a:expr, $b:expr, $r:literal) => {
      _mm512_ror_epi64::<$r>(_mm512_xor_si512($a, $b))
    };
  }

  define_kernel!("avx512f", 8, __m512i, _mm512_add_epi64, _mm512_xor_si512);

  /// # Safety
  ///
  /// The caller must enable AVX-512F.
  #[inline(always)]
  unsafe fn load(blocks: [&[u8; BLOCK_SIZE]; 8]) -> [__m512i; 16] {
    // SAFETY: the caller enables AVX-512F. Each unaligned load reads
    // the first or second 64 bytes of a complete block.
    unsafe {
      let mut m = [_mm512_setzero_si512(); 16];
      for (i, group) in m.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let offset = i.strict_mul(64);
        let rows = blocks.map(|block| _mm512_loadu_si512(block.as_ptr().add(offset).cast()));
        // Interleave pairs, then combine even and odd 128-bit chunks twice.
        let mut pairs = [_mm512_setzero_si512(); 8];
        for (j, k) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
          pairs[j] = _mm512_unpacklo_epi64(rows[j], rows[k]);
          pairs[k] = _mm512_unpackhi_epi64(rows[j], rows[k]);
        }
        let mut quads = [_mm512_setzero_si512(); 8];
        for (j, k) in [(0, 2), (1, 3), (4, 6), (5, 7)] {
          quads[j] = _mm512_shuffle_i64x2::<0x88>(pairs[j], pairs[k]);
          quads[k] = _mm512_shuffle_i64x2::<0xdd>(pairs[j], pairs[k]);
        }
        for (j, k) in [(0, 4), (1, 5), (2, 6), (3, 7)] {
          group[j] = _mm512_shuffle_i64x2::<0x88>(quads[j], quads[k]);
          group[k] = _mm512_shuffle_i64x2::<0xdd>(quads[j], quads[k]);
        }
      }
      m
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn blake2b_batch_dispatch_leaves_only_unstarted_inputs() {
    let caps = crate::platform::caps();
    let inputs = [b"abc".as_slice(); 17];
    let mut out = [[0xa5; 32]; 17];
    let done = digest(&inputs, &mut out, 32);
    #[cfg(target_arch = "x86_64")]
    let expected = if caps.has(caps::x86::AVX2) || caps.has(caps::x86::AVX512F) {
      16
    } else {
      0
    };
    #[cfg(target_arch = "aarch64")]
    let expected = if caps.has(caps::aarch64::NEON.union(caps::aarch64::SHA3)) {
      16
    } else {
      0
    };
    assert_eq!(done, expected);
    assert_eq!(out[done], [0xa5; 32]);
  }

  #[test]
  fn blake2b_batch_kernels_match_portable() {
    fn compare<const W: usize>(compress: Compress<W>) {
      let blocks: [[u8; BLOCK_SIZE]; W] = core::array::from_fn(|lane| {
        core::array::from_fn(|i| u8::try_from(i.strict_add(lane.strict_mul(17))).expect("byte"))
      });
      let mut h: [[u64; W]; 8] = core::array::from_fn(|i| core::array::from_fn(|lane| IV[i] ^ (lane as u64)));
      let mut expected: [[u64; 8]; W] = core::array::from_fn(|lane| h.map(|row| row[lane]));
      for step in 0..3usize {
        let counters =
          core::array::from_fn(|lane| ((lane as u64) << 32) | (step.strict_mul(BLOCK_SIZE).strict_add(lane)) as u64);
        let flags = core::array::from_fn(|lane| if lane % 2 == step % 2 { u64::MAX } else { 0 });
        for i in 0..W {
          super::super::kernels::compress(
            Kernel::Portable,
            &mut expected[i],
            &blocks[i],
            u128::from(counters[i]),
            flags[i] != 0,
          );
        }
        // SAFETY: each caller checks the CPU features of its kernel.
        unsafe { compress(&mut h, blocks.each_ref(), counters, flags) };
        for (i, words) in expected.iter().enumerate() {
          assert_eq!(h.map(|row| row[i]), *words);
        }
      }
    }
    let caps = crate::platform::caps();
    #[cfg(target_arch = "x86_64")]
    {
      if caps.has(caps::x86::AVX512F) {
        compare(avx512::compress);
      }
      if caps.has(caps::x86::AVX512F.union(caps::x86::AVX512VL)) {
        compare(avx512vl::compress);
      }
      if caps.has(caps::x86::AVX2) {
        compare(avx2::compress);
      }
    }
    #[cfg(target_arch = "aarch64")]
    if caps.has(caps::aarch64::NEON.union(caps::aarch64::SHA3)) {
      compare(sha3::compress);
    }
  }
}
