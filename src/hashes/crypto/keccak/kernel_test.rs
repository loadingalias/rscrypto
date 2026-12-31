//! Every kernel that this CPU can run, against published values. Dispatch selects only some of them.

use alloc::vec::Vec;

use super::*;

type State = [u64; 25];

/// A name, a number of states, and a function that permutes the first states of the four.
type Kernel = (&'static str, usize, fn(&mut [State; 4]));

fn kernels() -> Vec<Kernel> {
  let portable: [Kernel; 2] = [
    ("portable", 1, |[a, ..]| keccakf_portable(a)),
    ("lazy-rotation", 1, |[a, ..]| lazy_rotation::keccakf(a)),
  ];
  let mut kernels = Vec::new();
  kernels.extend(portable);
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
  {
    use crate::platform::caps::x86::{AVX512F, AVX512VL, BMI1, BMI2, SSE41};
    let caps = crate::platform::caps();
    if caps.has(BMI1 | BMI2) {
      // SAFETY: The CPU has BMI1 and BMI2.
      kernels.push(("x86-bmi", 1, |[a, ..]| unsafe { x86_64::keccakf_x86_bmi(a) }));
    }
    if caps.has(AVX512F) {
      // SAFETY: The CPU has AVX512F.
      kernels.push(("x86-avx512", 1, |[a, ..]| unsafe {
        x86_64::keccakf_x86_avx512_single(a)
      }));
    }
    if caps.has(AVX512F | AVX512VL | SSE41) {
      // SAFETY: The CPU has AVX512F, AVX512VL, and SSE4.1.
      kernels.push(("x86-avx512-x2", 2, |[a, b, ..]| unsafe {
        x86_64::keccakf_x86_avx512_x2(a, b)
      }));
      #[cfg(any(feature = "ml-kem", feature = "ml-dsa"))]
      // SAFETY: The CPU has AVX512F, AVX512VL, and SSE4.1.
      kernels.push(("x86-avx512-x4", 4, |[a, b, c, d]| unsafe {
        x86_64::keccakf_x86_avx512_x4(a, b, c, d)
      }));
    }
  }
  #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
  {
    #[cfg(all(target_os = "linux", not(feature = "portable-only")))]
    {
      // SAFETY: Each AArch64 CPU has the instructions of this kernel.
      kernels.push(("x1_narrow", 1, |[a, ..]| unsafe { aarch64::x1_narrow(a) }));
      // SAFETY: Each AArch64 CPU has the instructions of this kernel.
      kernels.push(("x1_wide", 1, |[a, ..]| unsafe { aarch64::x1_wide(a) }));
    }
    if crate::platform::caps().has(crate::platform::caps::aarch64::SHA3) {
      #[cfg(target_vendor = "apple")]
      // SAFETY: The CPU has the SHA3 instructions.
      kernels.push(("x1_vector", 1, |[a, ..]| unsafe { aarch64::x1_vector(a) }));
      // SAFETY: The CPU has the SHA3 instructions.
      kernels.push(("x2_wide", 2, |[a, b, ..]| unsafe { aarch64::x2_wide(a, b) }));
      #[cfg(target_os = "linux")]
      // SAFETY: The CPU has the SHA3 instructions.
      kernels.push(("x2_narrow", 2, |[a, b, ..]| unsafe { aarch64::x2_narrow(a, b) }));
      #[cfg(all(target_os = "linux", any(feature = "ml-kem", feature = "ml-dsa")))]
      {
        // SAFETY: The CPU has the SHA3 instructions.
        kernels.push(("x3_narrow", 3, |[a, b, c, _]| unsafe { aarch64::x3_narrow(a, b, c) }));
        // SAFETY: The CPU has the SHA3 instructions.
        kernels.push(("x3_wide", 3, |[a, b, c, _]| unsafe { aarch64::x3_wide(a, b, c) }));
      }
    }
  }
  kernels
}

/// The first permutation of the known answers of the Keccak team, for the zero state.
#[test]
fn every_kernel_permutes_the_zero_state() {
  let expected: [u64; 25] = [
    0xF1258F7940E1DDE7,
    0x84D5CCF933C0478A,
    0xD598261EA65AA9EE,
    0xBD1547306F80494D,
    0x8B284E056253D057,
    0xFF97A42D7F8E6FD4,
    0x90FEE5A0A44647C4,
    0x8C5BDA0CD6192E76,
    0xAD30A6F71B19059C,
    0x30935AB7D08FFC64,
    0xEB5AA93F2317D635,
    0xA9A6E6260D712103,
    0x81A57C16DBCF555F,
    0x43B831CD0347C826,
    0x01F22F1A11A5569F,
    0x05E5635A21D9AE61,
    0x64BEFEF28CC970F2,
    0x613670957BC46611,
    0xB87C5A554FD00ECB,
    0x8C3EE88A1CCF32C8,
    0x940C7922AE3A2614,
    0x1841F924A2C509E4,
    0x16F53526E70465C2,
    0x75F644E97F30A13B,
    0xEAF1FF7B5CECA249,
  ];
  for (name, count, kernel) in kernels() {
    let mut states = [[0; 25]; 4];
    kernel(&mut states);
    assert_eq!(states[..count], [expected; 4][..count], "{name}");
  }
}

#[cfg(not(miri))]
#[test]
fn every_kernel_matches_the_keccak_crate() {
  let oracle = keccak::Keccak::new();
  let mut word = 0x9e37_79b9_7f4a_7c15_u64;
  for case in 0..64 {
    let input: [State; 4] = core::array::from_fn(|_| {
      core::array::from_fn(|_| {
        word ^= word << 13;
        word ^= word >> 7;
        word ^= word << 17;
        word
      })
    });
    for (name, count, kernel) in kernels() {
      let mut expected = input;
      expected[..count]
        .iter_mut()
        .for_each(|state| oracle.with_f1600(|permute| permute(state)));
      let mut actual = input;
      kernel(&mut actual);
      assert_eq!(actual, expected, "{name}, case {case}");
    }
  }
}

/// Verify the AVX-512 absorb loop matches block-by-block absorption with the
/// portable rounds, for every rate, across several blocks, from a nonzero
/// state.
#[test]
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
fn keccakf1600_avx512_absorb_blocks_matches_portable() {
  if !crate::platform::caps().has(crate::platform::caps::x86::AVX512F) {
    return; // AVX512F not available on this hardware
  }

  fn assert_rate<const RATE: usize>() {
    let mut data = Vec::with_capacity(RATE.strict_mul(3));
    for i in 0..RATE.strict_mul(3) {
      data.push(i.strict_mul(37).strict_add(RATE).to_le_bytes()[0]);
    }
    let (blocks, rest) = data.as_chunks::<RATE>();
    assert!(rest.is_empty());

    let mut initial = [1; 25];
    keccakf_portable(&mut initial);
    let mut expected = initial;
    for block in blocks {
      xor_block_into::<RATE>(&mut expected, block);
      keccakf_portable(&mut expected);
    }
    let mut actual = initial;
    // SAFETY: AVX512F was established at the top of the test.
    unsafe { x86_64::absorb_blocks_x86_avx512::<RATE>(&mut actual, blocks) };
    assert_eq!(actual, expected, "AVX-512 absorb mismatch for RATE={RATE}");
  }

  assert_rate::<72>();
  assert_rate::<104>();
  assert_rate::<136>();
  assert_rate::<144>();
  assert_rate::<168>();
}
