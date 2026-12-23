use super::*;
use crate::auth::rsa::tests::*;

#[test]
fn rsa_miri_proof_selects_every_window_across_private_limb_and_scratch_layouts() {
  const MARKER: u64 = 0xa5a5_5a5a_c3c3_3c3c;

  // Include the AVX2 prefix boundary before the supported default CRT widths and their tails.
  for limbs in [7, 8, 9].into_iter().chain(rsa_miri_private_limb_widths()) {
    for capacity in [limbs, limbs.strict_mul(2)] {
      let mut scratch = RsaPrivateExponentScratch::new(capacity);
      rsa_miri_fill_exponent_scratch(&mut scratch, MARKER);

      {
        let workspace = scratch
          .workspace(limbs)
          .expect("valid RSA private-exponent scratch must bind to its limb width");
        assert_eq!(workspace.t.len(), limbs.strict_mul(2).strict_add(2));
        assert_eq!(workspace.representative.len(), limbs);
        assert_eq!(workspace.one.len(), limbs);
        assert_eq!(workspace.base.len(), limbs);
        assert_eq!(workspace.acc.len(), limbs);
        assert_eq!(workspace.squared.len(), limbs);
        assert_eq!(workspace.multiplied.len(), limbs);
        assert_eq!(workspace.selected.len(), limbs);
        assert_eq!(workspace.reduced.len(), limbs);
        assert_eq!(
          workspace.table.len(),
          limbs.strict_mul(PRIVATE_FIXED_WINDOW_TABLE_ENTRIES)
        );

        for window in 0..PRIVATE_FIXED_WINDOW_TABLE_ENTRIES {
          let start = window.strict_mul(limbs);
          for (limb, slot) in workspace.table[start..start.strict_add(limbs)].iter_mut().enumerate() {
            *slot = rsa_miri_table_limb(limbs, window, limb);
          }
        }

        let window_count = u8::try_from(PRIVATE_FIXED_WINDOW_TABLE_ENTRIES)
          .expect("the RSA fixed-window table entry count must fit in one byte");
        for window in 0..window_count {
          workspace.selected.fill(MARKER);
          private_select_window_power(workspace.selected, workspace.table, window);
          let start = usize::from(window).strict_mul(limbs);
          assert_eq!(
            workspace.selected,
            &workspace.table[start..start.strict_add(limbs)],
            "wrong fixed-window row for {limbs} limbs, capacity {capacity}, window {window}"
          );
        }
        for window in [16, 31, 240, 255] {
          workspace.selected.fill(MARKER);
          private_select_window_power(workspace.selected, workspace.table, window);
          assert!(
            workspace.selected.iter().all(|&limb| limb == 0),
            "out-of-range window {window}"
          );
        }
      }

      assert!(scratch.selected.as_slice()[limbs..].iter().all(|&limb| limb == MARKER));
      let active_table_len = limbs.strict_mul(PRIVATE_FIXED_WINDOW_TABLE_ENTRIES);
      assert!(
        scratch.table.as_slice()[active_table_len..]
          .iter()
          .all(|&limb| limb == MARKER)
      );

      scratch.clear();
      rsa_miri_assert_exponent_scratch_zeroed(&scratch);
    }

    let mut undersized = RsaPrivateExponentScratch::new(limbs.strict_sub(1));
    assert!(matches!(
      undersized.workspace(limbs),
      Err(RsaPrivateOpError::InvalidScratch)
    ));

    let mut short_table = RsaPrivateExponentScratch::new(limbs);
    let _ = short_table.table.limbs.pop();
    assert!(matches!(
      short_table.workspace(limbs),
      Err(RsaPrivateOpError::InvalidScratch)
    ));
  }
}

// Private scratch is sized by the public modulus width. Its IFMA workspace must still cover
// each CRT prime width, or signing silently keeps the generic exponentiation.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  not(feature = "portable-only"),
  not(miri)
))]
#[test]
fn ifma_workspace_covers_crt_prime_widths() {
  for prime_limbs in [16usize, 24, 32] {
    if rsa_x86_64_ifma::shape(prime_limbs).is_none() {
      continue;
    }
    let scratch = RsaPrivateExponentScratch::new(prime_limbs.strict_mul(2));
    assert!(
      scratch.ifma.as_slice().len() >= rsa_x86_64_ifma::workspace_words(prime_limbs),
      "{prime_limbs}-limb primes"
    );
  }
}

#[cfg(not(miri))]
fn big_integer_power(base: &[u8], exponent: &[u8], modulus: &[u8]) -> BigUint {
  BigUint::from_bytes_be(base).modpow(&BigUint::from_bytes_be(exponent), &BigUint::from_bytes_be(modulus))
}

// Each engine that the host selects, against num-bigint: single exponentiations and CRT pairs, at
// both ends of each prime width, and with each kind of base against each kind of exponent.
#[cfg(not(miri))]
#[test]
fn private_exponentiation_matches_big_integer_power() {
  let mut drbg = test_keygen_drbg(b"exponentiation-oracle");
  for limbs in [16usize, 24, 32] {
    let bytes = limbs.strict_mul(8);
    let [
      (modulus_p, p, bases_p, exponents_p),
      (modulus_q, q, bases_q, exponents_q),
    ] = [(0xffu8, 0usize), (0x80, 1)].map(|(top, half)| {
      let mut random = || {
        let mut value = vec![0u8; bytes];
        drbg.fill(&mut value);
        value
      };
      let mut modulus = random();
      modulus[0] = top;
      modulus[bytes.strict_sub(1)] |= 1;
      let mut modulus_minus_one = modulus.clone();
      modulus_minus_one[bytes.strict_sub(1)] &= !1;
      let mut one = vec![0u8; bytes];
      one[bytes.strict_sub(1)] = 1;
      let mut base = random();
      base[0] &= 0x7f;
      let mut bases = [vec![0u8; bytes], one, modulus_minus_one, base];
      let mut exponents = [vec![0u8; bytes], vec![0xff; bytes], random(), random()];
      // The two halves of a pair get different kinds.
      bases.rotate_left(half);
      exponents.rotate_left(half.strict_mul(2));
      let component = private_component_modulus(&modulus).expect("odd test modulus must import");
      (modulus, component, bases, exponents)
    });
    let mut scratch = RsaPrivateExponentScratch::new(limbs.strict_mul(2));
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple", not(feature = "portable-only")))]
    assert!(private_crt_pair_neon_shape(&p, &q, &scratch).is_some());
    for (base_p, base_q) in bases_p.iter().zip(&bases_q) {
      for (exponent_p, exponent_q) in exponents_p.iter().zip(&exponents_q) {
        let expected_p = big_integer_power(base_p, exponent_p, &modulus_p);
        let expected_q = big_integer_power(base_q, exponent_q, &modulus_q);
        let (mut out_p, mut out_q) = (vec![0u8; bytes], vec![0u8; bytes]);
        private_exponentiate_crt_with_scratch(
          (&p, exponent_p, base_p, &mut out_p),
          (&q, exponent_q, base_q, &mut out_q),
          &mut scratch,
        )
        .expect("the CRT pair must succeed");
        for (out, modulus, exponent, base, expected) in [
          (&mut out_p, &p, exponent_p, base_p, expected_p),
          (&mut out_q, &q, exponent_q, base_q, expected_q),
        ] {
          assert_eq!(BigUint::from_bytes_be(out), expected, "{limbs} limbs, pair");
          private_exponentiate_representative_with_scratch(modulus, exponent, base, out, &mut scratch)
            .expect("the single exponentiation must succeed");
          assert_eq!(BigUint::from_bytes_be(out), expected, "{limbs} limbs, single");
        }
      }
    }
  }
}

// The NEON selector takes each limb's low and high 32 bits from the entries the two halves of
// `windows` name; the paired engine keeps the two CRT primes in those halves.
#[cfg(all(target_arch = "aarch64", not(feature = "portable-only"), not(miri)))]
#[test]
fn neon_window_select_takes_each_half_from_its_window() {
  let entry_limbs = 8usize;
  let table: Vec<u64> = (0..PRIVATE_FIXED_WINDOW_TABLE_ENTRIES.strict_mul(entry_limbs))
    .map(|index| {
      let index = index as u64;
      (index.wrapping_mul(0x9e37_79b9) << 32) | index.wrapping_mul(0x85eb_ca6b) & 0xffff_ffff
    })
    .collect();
  for low in 0..16u64 {
    for high in 0..16u64 {
      let mut out = [u64::MAX; 8];
      // SAFETY: Two chunks: `out` has eight writable limbs, and `table` holds sixteen
      // eight-limb entries, so the reads of eight limbs at `8·i` stay inside it.
      unsafe { private_select_window_power_neon(out.as_mut_ptr(), table.as_ptr(), entry_limbs, 2, low | high << 32) };
      for (limb, &value) in out.iter().enumerate() {
        let from_low = table[usize::try_from(low)
          .expect("window fits usize")
          .strict_mul(entry_limbs)
          .strict_add(limb)];
        let from_high = table[usize::try_from(high)
          .expect("window fits usize")
          .strict_mul(entry_limbs)
          .strict_add(limb)];
        assert_eq!(
          value,
          (from_low & 0xffff_ffff) | (from_high & !0xffff_ffff),
          "windows {low}, {high}, limb {limb}"
        );
      }
    }
  }
}

#[cfg(all(
  target_arch = "aarch64",
  target_vendor = "apple",
  not(feature = "portable-only"),
  not(miri)
))]
#[test]
fn neon_pair_workspace_covers_crt_prime_widths() {
  for prime_limbs in [16usize, 24, 32] {
    let scratch = RsaPrivateExponentScratch::new(prime_limbs.strict_mul(2));
    assert!(
      scratch.pair.as_slice().len() >= rsa_aarch64_pair::workspace_words(prime_limbs),
      "{prime_limbs}-limb primes"
    );
    assert!(
      rsa_aarch64_pair::shape(prime_limbs).is_some(),
      "{prime_limbs}-limb primes"
    );
  }
}

#[cfg(any(
  all(
    target_arch = "aarch64",
    target_os = "linux",
    not(feature = "portable-only"),
    not(miri)
  ),
  target_arch = "powerpc64",
  target_arch = "s390x",
  target_arch = "riscv64"
))]
#[test]
fn five_bit_crt_exponentiation_matches_big_integer_power() {
  for words in [8usize, 16, 20, 24, 32] {
    let bytes = words.strict_mul(8);
    let mut modulus_bytes = vec![0xffu8; bytes];
    modulus_bytes[0] = 0xbf;
    let modulus = private_component_modulus(&modulus_bytes).expect("odd modulus imports");
    let reference_modulus = BigUint::from_bytes_be(&modulus_bytes);
    let mut scratch = RsaPrivateExponentScratch::new(words.strict_mul(2));
    assert!(scratch.table.as_slice().len() >= words.strict_mul(32));
    for pattern in [0u8, 0xff, 0xa5, 0x81] {
      let exponent = vec![pattern; bytes];
      for base in [0u8, 7] {
        let mut input = vec![0u8; bytes];
        input[bytes.strict_sub(1)] = base;
        let mut out = vec![0u8; bytes];
        private_exponentiate_representative_with_scratch(&modulus, &exponent, &input, &mut out, &mut scratch)
          .expect("five-bit exponentiation succeeds");
        let expected = BigUint::from_bytes_be(&input).modpow(&BigUint::from_bytes_be(&exponent), &reference_modulus);
        assert_eq!(
          BigUint::from_bytes_be(&out),
          expected,
          "{words} words, {pattern:#x}, base {base}"
        );
      }
    }
    if words == 16 {
      // Alternate both halves to expose a stale contribution or a bad 16-entry offset.
      for window in (0u8..16).flat_map(|low| [low, 31u8.strict_sub(low)]) {
        let mut exponent = vec![0u8; bytes];
        exponent[bytes.strict_sub(1)] = window;
        let mut input = vec![0u8; bytes];
        input[bytes.strict_sub(1)] = 7;
        let mut out = vec![0u8; bytes];
        private_exponentiate_representative_with_scratch(&modulus, &exponent, &input, &mut out, &mut scratch)
          .expect("every five-bit window succeeds");
        let expected = BigUint::from(7u8).modpow(&BigUint::from(window), &reference_modulus);
        assert_eq!(BigUint::from_bytes_be(&out), expected, "window {window}");
      }
    }
  }
}
