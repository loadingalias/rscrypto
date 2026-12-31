use alloc::vec::Vec;

use super::kernels::{ALL, permute_fn, required_caps};

#[derive(Clone, Debug)]
pub(crate) struct KernelResult {
  pub name: &'static str,
  pub state: [u64; 25],
}

fn state_from_bytes(data: &[u8]) -> [u64; 25] {
  let mut buf = [0u8; 200];
  for (dst, src) in buf.iter_mut().zip(data.iter()) {
    *dst = *src;
  }

  let mut out = [0u64; 25];
  let (chunks, rem) = buf.as_chunks::<8>();
  debug_assert!(rem.is_empty());
  for (lane, chunk) in out.iter_mut().zip(chunks.iter()) {
    *lane = u64::from_le_bytes(*chunk);
  }
  out
}

#[must_use]
pub(crate) fn run_all_keccakf1600_kernels(data: &[u8]) -> Vec<KernelResult> {
  let caps = crate::platform::caps();
  let mut out = Vec::with_capacity(ALL.len());
  let init = state_from_bytes(data);

  for &id in ALL {
    if !caps.has(required_caps(id)) {
      continue;
    }
    let mut st = init;
    (permute_fn(id))(&mut st);
    out.push(KernelResult {
      name: id.as_str(),
      state: st,
    });
  }

  out
}

pub(crate) fn verify_keccakf1600_kernels(data: &[u8]) -> Result<(), &'static str> {
  let results = run_all_keccakf1600_kernels(data);
  let Some(first) = results.first() else {
    return Ok(());
  };
  for r in &results[1..] {
    if r.state != first.state {
      return Err("keccakf1600 kernel mismatch");
    }
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn keccakf1600_zero_vector_matches_known_state() {
    // Known output of Keccak-f[1600] applied to an all-zero state.
    // (This vector is widely used for self-tests across implementations.)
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

    let results = run_all_keccakf1600_kernels(&[]);
    assert!(!results.is_empty());
    for r in results {
      assert_eq!(r.state, expected, "keccakf1600 mismatch for kernel={}", r.name);
    }
  }

  #[test]
  fn run_all_agree() {
    verify_keccakf1600_kernels(b"abc").expect("kernels should agree");
    verify_keccakf1600_kernels(&[0u8; 200]).expect("kernels should agree");
  }

  /// Every rscrypto keccakf1600 kernel permutes the state identically to the
  /// `keccak` crate's soft backend, for a batch of patterned inputs.
  #[cfg(not(miri))]
  #[test]
  fn all_kernels_match_keccak_crate_oracle() {
    let cases: &[&[u8]] = &[
      &[],
      b"abc",
      b"1600-bit block fills exactly",
      &[0u8; 200],
      &[0xffu8; 200],
    ];

    let k = keccak::Keccak::new();
    for input in cases {
      let expected = {
        let mut state = state_from_bytes(input);
        k.with_f1600(|f1600| f1600(&mut state));
        state
      };

      for r in run_all_keccakf1600_kernels(input) {
        assert_eq!(r.state, expected, "kernel={} mismatches keccak crate oracle", r.name);
      }
    }
  }

  #[cfg(not(miri))]
  proptest::proptest! {
    /// Every rscrypto keccakf1600 kernel matches the `keccak` crate across
    /// arbitrary 1600-bit state inputs.
    #[test]
    fn kernels_match_keccak_crate_oracle(bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..=200)) {
      let k = keccak::Keccak::new();
      let expected = {
        let mut state = state_from_bytes(&bytes);
        k.with_f1600(|f1600| f1600(&mut state));
        state
      };

      for r in run_all_keccakf1600_kernels(&bytes) {
        proptest::prop_assert_eq!(r.state, expected, "kernel {} mismatches keccak oracle", r.name);
      }
    }
  }

  /// Verify the x86_64 AVX-512 two-state kernel matches two scalar permutations.
  #[test]
  #[cfg(all(target_arch = "x86_64", not(miri)))]
  fn keccakf1600_x86_avx512_x2_matches_single_state() {
    let caps = crate::platform::caps();
    let required = crate::platform::caps::x86::AVX512F
      .union(crate::platform::caps::x86::AVX512VL)
      .union(crate::platform::caps::x86::SSE41);
    if !caps.has(required) {
      return;
    }

    for seed in 0u8..16 {
      let mut input_a = [0u8; 200];
      let mut input_b = [0u8; 200];
      for (i, byte) in (0u8..).zip(&mut input_a) {
        *byte = seed.wrapping_add(i.wrapping_mul(17));
      }
      for (i, byte) in (0u8..).zip(&mut input_b) {
        *byte = seed.wrapping_mul(3).wrapping_add(i.wrapping_mul(29));
      }

      let mut state_a = state_from_bytes(&input_a);
      let mut state_b = state_from_bytes(&input_b);
      let mut expected_a = state_a;
      let mut expected_b = state_b;

      super::super::keccakf_portable(&mut expected_a);
      super::super::keccakf_portable(&mut expected_b);
      // SAFETY: AVX-512 x2 test call because:
      // 1. Runtime caps are checked above for AVX512F, AVX512VL, and SSE4.1.
      // 2. `state_a` and `state_b` are distinct initialized Keccak states.
      unsafe { super::super::x86_64::keccakf_x86_avx512_x2(&mut state_a, &mut state_b) };

      assert_eq!(state_a, expected_a, "state_a mismatch for seed={seed}");
      assert_eq!(state_b, expected_b, "state_b mismatch for seed={seed}");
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

      let initial = state_from_bytes(b"avx512-absorb-reference-state");
      let mut expected = initial;
      for block in blocks {
        super::super::xor_block_into::<RATE>(&mut expected, block);
        super::super::keccakf_portable(&mut expected);
      }
      let mut actual = initial;
      // SAFETY: AVX512F was established at the top of the test.
      unsafe { super::super::x86_64::absorb_blocks_x86_avx512::<RATE>(&mut actual, blocks) };
      assert_eq!(actual, expected, "AVX-512 absorb mismatch for RATE={RATE}");
    }

    assert_rate::<72>();
    assert_rate::<104>();
    assert_rate::<136>();
    assert_rate::<144>();
    assert_rate::<168>();
  }

  /// Each AArch64 kernel for two or three states matches the portable rounds. A CPU selects only one kernel for each
  /// number of states, so this test runs all of them.
  #[test]
  #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
  fn aarch64_batch_kernels_match_portable() {
    use super::super::aarch64;

    type Kernel = fn(&mut [[u64; 25]; 3]);

    if !crate::platform::caps().has(crate::platform::caps::aarch64::SHA3) {
      return; // The CPU has no SHA3 instructions.
    }
    let kernels: &[(&str, usize, Kernel)] = &[
      // SAFETY: The CPU has the SHA3 instructions.
      ("x2_wide", 2, |[a, b, _]| unsafe { aarch64::x2_wide(a, b) }),
      #[cfg(target_os = "linux")]
      // SAFETY: The CPU has the SHA3 instructions.
      ("x2_narrow", 2, |[a, b, _]| unsafe { aarch64::x2_narrow(a, b) }),
      #[cfg(all(target_os = "linux", any(feature = "ml-kem", feature = "ml-dsa")))]
      // SAFETY: The CPU has the SHA3 instructions.
      ("x3_wide", 3, |[a, b, c]| unsafe { aarch64::x3_wide(a, b, c) }),
      #[cfg(all(target_os = "linux", any(feature = "ml-kem", feature = "ml-dsa")))]
      // SAFETY: The CPU has the SHA3 instructions.
      ("x3_narrow", 3, |[a, b, c]| unsafe { aarch64::x3_narrow(a, b, c) }),
    ];
    let mut word = 0x9e37_79b9_7f4a_7c15_u64;
    for case in 0..64 {
      let input: [[u64; 25]; 3] = core::array::from_fn(|_| {
        core::array::from_fn(|_| {
          word ^= word << 13;
          word ^= word >> 7;
          word ^= word << 17;
          word
        })
      });
      for &(name, count, kernel) in kernels {
        let mut expected = input;
        expected[..count].iter_mut().for_each(super::super::keccakf_portable);
        let mut actual = input;
        kernel(&mut actual);
        assert_eq!(actual, expected, "{name}, case {case}");
      }
    }
  }

  /// Verify SVE2-SHA3 4-state kernel matches four independent portable runs.
  #[test]
  #[cfg(all(target_arch = "aarch64", target_os = "linux", feature = "ml-kem", not(miri)))]
  fn keccakf1600_sve2_sha3_x4_matches_portable() {
    let caps = crate::platform::caps();
    if !caps.has(crate::platform::caps::aarch64::SVE2_SHA3) {
      return; // SVE2-SHA3 not available on this hardware
    }

    let mut state_a = state_from_bytes(b"sve2_sha3_state_a");
    let mut state_b = state_from_bytes(b"sve2_sha3_state_b_different");
    let mut state_c = state_from_bytes(b"sve2_sha3_state_c_third");
    let mut state_d = state_from_bytes(b"sve2_sha3_state_d_fourth");

    let mut expected_a = state_a;
    let mut expected_b = state_b;
    let mut expected_c = state_c;
    let mut expected_d = state_d;
    super::super::keccakf_portable(&mut expected_a);
    super::super::keccakf_portable(&mut expected_b);
    super::super::keccakf_portable(&mut expected_c);
    super::super::keccakf_portable(&mut expected_d);

    if !super::super::aarch64::keccakf_aarch64_sve2_sha3_x4(&mut state_a, &mut state_b, &mut state_c, &mut state_d) {
      return; // Runtime SVE VL is below four u64 lanes; dispatch must fall back.
    }

    assert_eq!(state_a, expected_a, "SVE2-SHA3 x4 state_a mismatch");
    assert_eq!(state_b, expected_b, "SVE2-SHA3 x4 state_b mismatch");
    assert_eq!(state_c, expected_c, "SVE2-SHA3 x4 state_c mismatch");
    assert_eq!(state_d, expected_d, "SVE2-SHA3 x4 state_d mismatch");
  }
}
