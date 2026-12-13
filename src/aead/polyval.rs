//! Fixed-schedule, table-free POLYVAL universal hash (RFC 8452).
//!
//! Generated-code timing claims remain configuration- and
//! release-evidence-bound; see `ct.toml`.
//!
//! POLYVAL operates in GF(2^128) with the irreducible polynomial
//! x^128 + x^127 + x^126 + x^121 + 1 (the bit-reversal of GHASH's
//! polynomial).
//!
//! The portable implementation uses:
//! - **Pornin's bmul64** for fixed-schedule 64×64 carryless multiplication (16 integer multiplies
//!   per call, no table lookups)
//! - **Karatsuba** decomposition for the 128×128 product (6 bmul64 calls)
//! - **Montgomery reduction** (2-pass fold from the bottom) for modular reduction — the key
//!   structural insight that makes POLYVAL's high-tap polynomial efficient to reduce

/// POLYVAL block size in bytes (128 bits).
#[cfg(feature = "aes-gcm-siv")]
pub(crate) const BLOCK_SIZE: usize = 16;

/// POLYVAL key size in bytes.
#[cfg(feature = "aes-gcm-siv")]
pub(crate) const KEY_SIZE: usize = 16;

#[inline(always)]
fn split_u128_le(value: u128) -> (u64, u64) {
  let [
    lo_0,
    lo_1,
    lo_2,
    lo_3,
    lo_4,
    lo_5,
    lo_6,
    lo_7,
    hi_0,
    hi_1,
    hi_2,
    hi_3,
    hi_4,
    hi_5,
    hi_6,
    hi_7,
  ] = value.to_le_bytes();
  (
    u64::from_le_bytes([lo_0, lo_1, lo_2, lo_3, lo_4, lo_5, lo_6, lo_7]),
    u64::from_le_bytes([hi_0, hi_1, hi_2, hi_3, hi_4, hi_5, hi_6, hi_7]),
  )
}

// x86_64 PCLMULQDQ backend

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod pclmul {
  use core::arch::x86_64::*;

  /// Combined 128×128 carryless multiply + Montgomery reduce using PCLMULQDQ.
  ///
  /// Returns the 128-bit field product in GF(2^128) mod POLYVAL's polynomial.
  ///
  /// # Safety
  /// Caller must ensure the CPU supports PCLMULQDQ and SSE2.
  #[target_feature(enable = "pclmulqdq,sse2")]
  #[inline]
  pub(super) unsafe fn clmul128_reduce(a: u128, b: u128) -> u128 {
    // SAFETY: target_feature gate guarantees PCLMULQDQ + SSE2.
    unsafe {
      let a_xmm = _mm_loadu_si128(core::ptr::from_ref(&a).cast());
      let b_xmm = _mm_loadu_si128(core::ptr::from_ref(&b).cast());

      // Schoolbook 128×128 → 256-bit product (4 PCLMULQDQ instructions).
      let lo = _mm_clmulepi64_si128(a_xmm, b_xmm, 0x00); // a_lo × b_lo
      let hi = _mm_clmulepi64_si128(a_xmm, b_xmm, 0x11); // a_hi × b_hi
      let m1 = _mm_clmulepi64_si128(a_xmm, b_xmm, 0x10); // a_hi × b_lo
      let m2 = _mm_clmulepi64_si128(a_xmm, b_xmm, 0x01); // a_lo × b_hi
      let mid = _mm_xor_si128(m1, m2);

      // Assemble 256-bit product [lo_128 : hi_128].
      let lo_128 = _mm_xor_si128(lo, _mm_slli_si128(mid, 8));
      let hi_128 = _mm_xor_si128(hi, _mm_srli_si128(mid, 8));

      // Montgomery reduction for x^128 + x^127 + x^126 + x^121 + 1.
      let result = mont_reduce_sse2(lo_128, hi_128);

      let mut out = 0u128;
      _mm_storeu_si128(core::ptr::from_mut(&mut out).cast(), result);
      out
    }
  }

  /// Process 4 POLYVAL-domain blocks using PCLMULQDQ and one shared reduction.
  ///
  /// Computes `(acc ^ b0) * H^4 ^ b1 * H^3 ^ b2 * H^2 ^ b3 * H`.
  ///
  /// # Safety
  /// Caller must ensure PCLMULQDQ and SSE2 are available.
  #[cfg(any(feature = "aes-gcm", test))]
  #[target_feature(enable = "pclmulqdq,sse2")]
  pub(super) unsafe fn aggregate_4blocks(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u128; 4]) -> u128 {
    // SAFETY: target_feature gate guarantees PCLMULQDQ + SSE2; all loads read initialized
    // fixed-size stack/reference values.
    unsafe {
      let b0 = acc ^ blocks[0];
      let d0 = _mm_loadu_si128(core::ptr::from_ref(&b0).cast());
      let d1 = _mm_loadu_si128(core::ptr::from_ref(&blocks[1]).cast());
      let d2 = _mm_loadu_si128(core::ptr::from_ref(&blocks[2]).cast());
      let d3 = _mm_loadu_si128(core::ptr::from_ref(&blocks[3]).cast());
      let h0 = _mm_loadu_si128(core::ptr::from_ref(&h_powers_rev[0]).cast());
      let h1 = _mm_loadu_si128(core::ptr::from_ref(&h_powers_rev[1]).cast());
      let h2 = _mm_loadu_si128(core::ptr::from_ref(&h_powers_rev[2]).cast());
      let h3 = _mm_loadu_si128(core::ptr::from_ref(&h_powers_rev[3]).cast());

      aggregate_xmms([d0, d1, d2, d3], [h0, h1, h2, h3])
    }
  }

  /// Process 4 big-endian GHASH blocks already held in XMM registers.
  ///
  /// The input registers contain ciphertext bytes in memory order. This helper reverses each lane
  /// into the POLYVAL-domain representation used by GHASH internally, folds `acc` into the first
  /// lane, and performs one 4-block aggregate.
  ///
  /// # Safety
  /// Caller must ensure PCLMULQDQ, SSE2, and SSSE3 are available.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "pclmulqdq,sse2,ssse3")]
  pub(super) unsafe fn aggregate_4blocks_be_xmm(
    acc: u128,
    h_powers_rev: &[u128; 4],
    raw0: __m128i,
    raw1: __m128i,
    raw2: __m128i,
    raw3: __m128i,
  ) -> u128 {
    // SAFETY: target_feature gate guarantees PCLMULQDQ + SSE2 + SSSE3; all loads read initialized
    // fixed-size references, and PSHUFB only shuffles bytes within each register.
    unsafe {
      let reverse_bytes = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      let acc_xmm = _mm_loadu_si128(core::ptr::from_ref(&acc).cast());
      let d0 = _mm_xor_si128(_mm_shuffle_epi8(raw0, reverse_bytes), acc_xmm);
      let d1 = _mm_shuffle_epi8(raw1, reverse_bytes);
      let d2 = _mm_shuffle_epi8(raw2, reverse_bytes);
      let d3 = _mm_shuffle_epi8(raw3, reverse_bytes);
      let h0 = _mm_loadu_si128(core::ptr::from_ref(&h_powers_rev[0]).cast());
      let h1 = _mm_loadu_si128(core::ptr::from_ref(&h_powers_rev[1]).cast());
      let h2 = _mm_loadu_si128(core::ptr::from_ref(&h_powers_rev[2]).cast());
      let h3 = _mm_loadu_si128(core::ptr::from_ref(&h_powers_rev[3]).cast());

      aggregate_xmms([d0, d1, d2, d3], [h0, h1, h2, h3])
    }
  }

  /// # Safety
  /// Caller must ensure PCLMULQDQ and SSE2 are available.
  #[cfg(any(feature = "aes-gcm", test))]
  #[target_feature(enable = "pclmulqdq,sse2")]
  #[inline]
  unsafe fn aggregate_xmms(data: [__m128i; 4], h: [__m128i; 4]) -> u128 {
    // SAFETY: caller is inside a PCLMULQDQ + SSE2 target-feature chain.
    unsafe {
      let mut lo_sum = _mm_setzero_si128();
      let mut hi_sum = _mm_setzero_si128();

      macro_rules! fold_product {
        ($data:expr, $h:expr) => {{
          let lo = _mm_clmulepi64_si128($data, $h, 0x00);
          let hi = _mm_clmulepi64_si128($data, $h, 0x11);
          let m1 = _mm_clmulepi64_si128($data, $h, 0x10);
          let m2 = _mm_clmulepi64_si128($data, $h, 0x01);
          let mid = _mm_xor_si128(m1, m2);
          lo_sum = _mm_xor_si128(lo_sum, _mm_xor_si128(lo, _mm_slli_si128(mid, 8)));
          hi_sum = _mm_xor_si128(hi_sum, _mm_xor_si128(hi, _mm_srli_si128(mid, 8)));
        }};
      }

      fold_product!(data[0], h[0]);
      fold_product!(data[1], h[1]);
      fold_product!(data[2], h[2]);
      fold_product!(data[3], h[3]);

      let result = mont_reduce_sse2(lo_sum, hi_sum);
      let mut out = 0u128;
      _mm_storeu_si128(core::ptr::from_mut(&mut out).cast(), result);
      out
    }
  }

  /// Montgomery reduction of a 256-bit product [lo:hi] modulo POLYVAL's polynomial.
  ///
  /// Equivalent to the portable `mont_reduce` but uses SSE2 lane-parallel shifts.
  #[inline]
  pub(super) fn mont_reduce_sse2(lo: __m128i, hi: __m128i) -> __m128i {
    // SAFETY: caller guarantees SSE2 availability via target_feature chain.
    unsafe {
      // Phase 1: Compute left-shift contribution from both lo lanes.
      // For POLYVAL: shifts by 63, 62, 57 correspond to polynomial taps 127, 126, 121.
      let left = _mm_xor_si128(
        _mm_xor_si128(_mm_slli_epi64(lo, 63), _mm_slli_epi64(lo, 62)),
        _mm_slli_epi64(lo, 57),
      );

      // Fold v0's left shifts into v1 (cross-lane: lo→hi via byte shift).
      // slli_si128(left, 8) moves the low 64 bits to the high 64 bits.
      let lo_folded = _mm_xor_si128(lo, _mm_slli_si128(left, 8));

      // Right-shift + identity contribution from [v0 : v1'].
      let right = _mm_xor_si128(
        _mm_xor_si128(lo_folded, _mm_srli_epi64(lo_folded, 1)),
        _mm_xor_si128(_mm_srli_epi64(lo_folded, 2), _mm_srli_epi64(lo_folded, 7)),
      );

      // Left-shift contribution from v1' (Phase 2 → v2).
      let left2 = _mm_xor_si128(
        _mm_xor_si128(_mm_slli_epi64(lo_folded, 63), _mm_slli_epi64(lo_folded, 62)),
        _mm_slli_epi64(lo_folded, 57),
      );

      // Final: hi XOR right XOR (left2's high lane shifted to low position).
      _mm_xor_si128(_mm_xor_si128(hi, right), _mm_srli_si128(left2, 8))
    }
  }
}

// aarch64 PMULL backend

#[cfg(target_arch = "aarch64")]
mod pmull {
  use super::split_u128_le;
  use core::arch::aarch64::*;

  /// Core PMULL multiply + reduce — `#[inline(always)]` for guaranteed inlining.
  ///
  /// Uses `#[target_feature]` because aarch64 intrinsics require matching
  /// features on the immediate caller. Combined with `#[inline(always)]`,
  /// the function body is inlined into the caller — no function call boundary,
  /// no register spills.
  ///
  /// # Safety
  ///
  /// The current CPU must support NEON and PMULL. The caller must enter through
  /// an `aes,neon` target-feature scope selected by validated runtime capabilities.
  #[target_feature(enable = "neon", enable = "aes")]
  #[inline]
  pub(super) unsafe fn clmul128_reduce_core(a: u128, b: u128) -> u128 {
    // SAFETY: caller guarantees NEON + PMULL via target_feature chain.
    unsafe {
      let (a_lo, a_hi) = split_u128_le(a);
      let (b_lo, b_hi) = split_u128_le(b);

      // Karatsuba 128×128 → 256-bit product (3 PMULL instructions).
      let ll = vreinterpretq_u64_p128(vmull_p64(a_lo, b_lo));
      let hh = vreinterpretq_u64_p128(vmull_p64(a_hi, b_hi));
      let mm = vreinterpretq_u64_p128(vmull_p64(a_lo ^ a_hi, b_lo ^ b_hi));
      let mid = veorq_u64(veorq_u64(mm, ll), hh);

      // Assemble 256-bit product [lo_128 : hi_128].
      let zero = vdupq_n_u64(0);
      let lo = veorq_u64(ll, vextq_u64(zero, mid, 1)); // ll XOR (mid << 64)
      let hi = veorq_u64(hh, vextq_u64(mid, zero, 1)); // hh XOR (mid >> 64)

      // Montgomery reduction for POLYVAL's polynomial.
      let result = mont_reduce_neon(lo, hi);

      // Extract result as u128 (LE).
      let r_lo = vgetq_lane_u64(result, 0) as u128;
      let r_hi = vgetq_lane_u64(result, 1) as u128;
      r_lo | (r_hi << 64)
    }
  }

  /// Square a POLYVAL element with two PMULL products and the existing reduction.
  ///
  /// The two cross terms cancel in characteristic two. Both halves therefore
  /// square independently before the same Montgomery reduction as multiplication.
  ///
  /// # Safety
  ///
  /// Caller must establish NEON and PMULL availability.
  #[cfg(all(feature = "aes-gcm", target_endian = "little", not(feature = "portable-only")))]
  #[target_feature(enable = "aes,neon")]
  #[inline]
  pub(super) unsafe fn square128_reduce(a: u128) -> u128 {
    // SAFETY: the caller established NEON and PMULL. Scalar halves and every
    // intermediate vector bit pattern are valid; the block dereferences no pointers.
    unsafe {
      let (lo, hi) = split_u128_le(a);
      let ll = vreinterpretq_u64_p128(vmull_p64(lo, lo));
      let hh = vreinterpretq_u64_p128(vmull_p64(hi, hi));
      let result = mont_reduce_neon(ll, hh);
      (vgetq_lane_u64(result, 0) as u128) | ((vgetq_lane_u64(result, 1) as u128) << 64)
    }
  }

  /// Write `[H^8, ..., H^2, H]` to `table`.
  ///
  /// Even powers square `H^m`, and odd powers multiply `H^m` by `H^(m + 1)`: the dependency
  /// depth is logarithmic, four of the products are the cheaper squares, and every product is
  /// inline. Montgomery products compose (`M(H^a, H^b) = H^(a + b)`), so each power equals the
  /// serial chain exactly. Operand indices depend only on the public table length.
  ///
  /// # Safety
  ///
  /// Caller must establish NEON and PMULL availability.
  #[cfg(all(feature = "aes-gcm", target_endian = "little", not(feature = "portable-only")))]
  #[target_feature(enable = "aes,neon")]
  pub(super) unsafe fn powers_rev_8(h: u128, table: &mut [core::mem::MaybeUninit<u128>; 8]) {
    // The exponent `e` is at index `8 - e`.
    table[7].write(h);
    // SAFETY: the caller established NEON and PMULL.
    table[6].write(unsafe { square128_reduce(h) });
    for m in 1..4usize {
      // SAFETY: the caller established NEON and PMULL. The exponents `m` and `m + 1` are at
      // most 4, and the statements above or an earlier iteration wrote them.
      unsafe {
        let low = table[8usize.strict_sub(m)].assume_init();
        let high = table[7usize.strict_sub(m)].assume_init();
        table[7usize.strict_sub(m.strict_mul(2))].write(clmul128_reduce_core(low, high));
        table[6usize.strict_sub(m.strict_mul(2))].write(square128_reduce(high));
      }
    }
  }

  /// Combined 128×128 carryless multiply + Montgomery reduce using PMULL.
  ///
  /// Uses 4 `vmull_p64` instructions for the schoolbook product, then
  /// lane-parallel NEON shifts for Montgomery reduction — the same
  /// 2-pass fold-from-bottom structure as the SSE2 and portable paths.
  ///
  /// # Safety
  /// Caller must ensure the CPU supports PMULL (gated via `target_feature = "aes"`
  /// because ARM bundles PMULL in the crypto extension alongside AES).
  #[target_feature(enable = "neon", enable = "aes")]
  pub(super) unsafe fn clmul128_reduce(a: u128, b: u128) -> u128 {
    // SAFETY: target_feature gate guarantees NEON + PMULL.
    unsafe { clmul128_reduce_core(a, b) }
  }

  /// Montgomery reduction of [lo:hi] modulo POLYVAL's polynomial.
  ///
  /// Polynomial: x^128 + x^127 + x^126 + x^121 + 1
  /// Shifts: 63, 62, 57 (complement of taps relative to 64-bit boundary)
  ///
  /// Uses NEON lane-parallel shifts (`vshlq_n_u64`, `vshrq_n_u64`) and
  /// `vextq_u64` for cross-lane propagation — structurally identical to
  /// the SSE2 `mont_reduce_sse2` path.
  ///
  /// # Safety
  ///
  /// The caller must execute in a NEON target-feature scope. Every bit pattern
  /// in `lo` and `hi` is a valid unreduced field product.
  #[inline]
  unsafe fn mont_reduce_neon(lo: uint64x2_t, hi: uint64x2_t) -> uint64x2_t {
    // SAFETY: caller guarantees NEON availability via target_feature chain.
    unsafe {
      let zero = vdupq_n_u64(0);

      // Phase 1: left-shift contribution from both lo lanes.
      let left = veorq_u64(veorq_u64(vshlq_n_u64(lo, 63), vshlq_n_u64(lo, 62)), vshlq_n_u64(lo, 57));

      // Fold lo[0]'s left shifts into lo[1] (cross-lane: lo → hi).
      let lo_folded = veorq_u64(lo, vextq_u64(zero, left, 1));

      // Right-shift + identity contribution.
      let right = veorq_u64(
        veorq_u64(lo_folded, vshrq_n_u64(lo_folded, 1)),
        veorq_u64(vshrq_n_u64(lo_folded, 2), vshrq_n_u64(lo_folded, 7)),
      );

      // Phase 2: left-shift from lo_folded.
      let left2 = veorq_u64(
        veorq_u64(vshlq_n_u64(lo_folded, 63), vshlq_n_u64(lo_folded, 62)),
        vshlq_n_u64(lo_folded, 57),
      );

      // Final: hi XOR right XOR (left2 >> 64).
      veorq_u64(veorq_u64(hi, right), vextq_u64(left2, zero, 1))
    }
  }

  /// 4-block wide Karatsuba multiply + single Montgomery reduction.
  ///
  /// Computes `(acc ^ b0) * H^4 ^ b1 * H^3 ^ b2 * H^2 ^ b3 * H` using
  /// 12 independent `vmull_p64` instructions that the OOO core on Neoverse
  /// V1/V2 (2 crypto pipes) can schedule freely, then a single reduction.
  ///
  /// # Safety
  ///
  /// The current CPU must support NEON and PMULL. The caller must enter through
  /// an `aes,neon` target-feature scope selected by validated runtime capabilities.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "neon", enable = "aes")]
  #[inline]
  pub(super) unsafe fn aggregate_4blocks(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u128; 4]) -> u128 {
    // SAFETY: target_feature gate guarantees NEON + PMULL.
    unsafe {
      let b0 = acc ^ blocks[0];
      let b1 = blocks[1];
      let b2 = blocks[2];
      let b3 = blocks[3];

      // 12 vmull_p64: 4 blocks × 3 Karatsuba products.
      let (b0_lo, b0_hi) = split_u128_le(b0);
      let (h0_lo, h0_hi) = split_u128_le(h_powers_rev[0]);
      let ll0 = vreinterpretq_u64_p128(vmull_p64(b0_lo, h0_lo));
      let hh0 = vreinterpretq_u64_p128(vmull_p64(b0_hi, h0_hi));
      let mm0 = vreinterpretq_u64_p128(vmull_p64(b0_lo ^ b0_hi, h0_lo ^ h0_hi));

      let (b1_lo, b1_hi) = split_u128_le(b1);
      let (h1_lo, h1_hi) = split_u128_le(h_powers_rev[1]);
      let ll1 = vreinterpretq_u64_p128(vmull_p64(b1_lo, h1_lo));
      let hh1 = vreinterpretq_u64_p128(vmull_p64(b1_hi, h1_hi));
      let mm1 = vreinterpretq_u64_p128(vmull_p64(b1_lo ^ b1_hi, h1_lo ^ h1_hi));

      let (b2_lo, b2_hi) = split_u128_le(b2);
      let (h2_lo, h2_hi) = split_u128_le(h_powers_rev[2]);
      let ll2 = vreinterpretq_u64_p128(vmull_p64(b2_lo, h2_lo));
      let hh2 = vreinterpretq_u64_p128(vmull_p64(b2_hi, h2_hi));
      let mm2 = vreinterpretq_u64_p128(vmull_p64(b2_lo ^ b2_hi, h2_lo ^ h2_hi));

      let (b3_lo, b3_hi) = split_u128_le(b3);
      let (h3_lo, h3_hi) = split_u128_le(h_powers_rev[3]);
      let ll3 = vreinterpretq_u64_p128(vmull_p64(b3_lo, h3_lo));
      let hh3 = vreinterpretq_u64_p128(vmull_p64(b3_hi, h3_hi));
      let mm3 = vreinterpretq_u64_p128(vmull_p64(b3_lo ^ b3_hi, h3_lo ^ h3_hi));

      // XOR the 4 products.
      let ll = veorq_u64(veorq_u64(ll0, ll1), veorq_u64(ll2, ll3));
      let hh = veorq_u64(veorq_u64(hh0, hh1), veorq_u64(hh2, hh3));
      let mm = veorq_u64(veorq_u64(mm0, mm1), veorq_u64(mm2, mm3));

      // Assemble + reduce (same as single-block path).
      let mid = veorq_u64(veorq_u64(mm, ll), hh);
      let zero = vdupq_n_u64(0);
      let lo = veorq_u64(ll, vextq_u64(zero, mid, 1));
      let hi = veorq_u64(hh, vextq_u64(mid, zero, 1));
      let result = mont_reduce_neon(lo, hi);

      let r_lo = vgetq_lane_u64(result, 0) as u128;
      let r_hi = vgetq_lane_u64(result, 1) as u128;
      r_lo | (r_hi << 64)
    }
  }

  /// 8-block GHASH aggregate from big-endian ciphertext lanes already held in NEON registers.
  ///
  /// # Safety
  ///
  /// The current CPU must support NEON and PMULL. The caller must enter through
  /// an `aes,neon` target-feature scope selected by validated runtime capabilities.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "neon", enable = "aes")]
  #[inline]
  pub(super) unsafe fn aggregate_8blocks_be_lanes(
    acc: u128,
    h_powers_rev: &[u128; 8],
    blocks: &[uint8x16_t; 8],
  ) -> u128 {
    // SAFETY: target_feature gate guarantees NEON + PMULL. The byte-reversal maps memory-order
    // GHASH lanes to the little-endian POLYVAL-domain lane representation.
    unsafe {
      #[inline(always)]
      /// Loads one little-endian field element into two NEON lanes.
      ///
      /// # Safety
      ///
      /// `power` must be valid to read one initialized `u128`. The caller must
      /// execute in a NEON target-feature scope.
      unsafe fn load_power(power: *const u128) -> uint64x2_t {
        // SAFETY: caller passes a pointer into `h_powers_rev`; `vld1q_u64`
        // accepts arbitrary alignment and reads exactly one initialized u128.
        unsafe { vld1q_u64(power.cast::<u64>()) }
      }

      #[inline(always)]
      /// Places one little-endian field element into two NEON lanes.
      ///
      /// # Safety
      ///
      /// The caller must execute in a NEON target-feature scope.
      unsafe fn u128_to_lanes(x: u128) -> uint64x2_t {
        let (lo, hi) = split_u128_le(x);
        // SAFETY: caller is inside a NEON target scope. `vcreate_u64`
        // initializes one 64-bit lane and `vcombine_u64` builds the pair.
        unsafe { vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)) }
      }

      let mut ll = vdupq_n_u64(0);
      let mut hh = vdupq_n_u64(0);
      let mut mm = vdupq_n_u64(0);
      let acc_lanes = u128_to_lanes(acc);

      macro_rules! fold_product_with_acc {
        ($idx:expr, $acc_lanes:expr) => {{
          let rev64 = vrev64q_u8(blocks[$idx]);
          let rev = vextq_u8(rev64, rev64, 8);
          let lanes = veorq_u64(vreinterpretq_u64_u8(rev), $acc_lanes);
          let h = load_power(h_powers_rev.as_ptr().add($idx));

          let b_poly = vreinterpretq_p64_u64(lanes);
          let h_poly = vreinterpretq_p64_u64(h);
          ll = veorq_u64(
            ll,
            vreinterpretq_u64_p128(vmull_p64(vgetq_lane_p64(b_poly, 0), vgetq_lane_p64(h_poly, 0))),
          );
          hh = veorq_u64(hh, vreinterpretq_u64_p128(vmull_high_p64(b_poly, h_poly)));

          let b_mid = veorq_u64(lanes, vextq_u64(lanes, lanes, 1));
          let h_mid = veorq_u64(h, vextq_u64(h, h, 1));
          let b_mid_poly = vreinterpretq_p64_u64(b_mid);
          let h_mid_poly = vreinterpretq_p64_u64(h_mid);
          mm = veorq_u64(
            mm,
            vreinterpretq_u64_p128(vmull_p64(
              vgetq_lane_p64(b_mid_poly, 0),
              vgetq_lane_p64(h_mid_poly, 0),
            )),
          );
        }};
      }

      fold_product_with_acc!(0, acc_lanes);
      fold_product_with_acc!(1, vdupq_n_u64(0));
      fold_product_with_acc!(2, vdupq_n_u64(0));
      fold_product_with_acc!(3, vdupq_n_u64(0));
      fold_product_with_acc!(4, vdupq_n_u64(0));
      fold_product_with_acc!(5, vdupq_n_u64(0));
      fold_product_with_acc!(6, vdupq_n_u64(0));
      fold_product_with_acc!(7, vdupq_n_u64(0));

      let mid = veorq_u64(veorq_u64(mm, ll), hh);
      let zero = vdupq_n_u64(0);
      let lo = veorq_u64(ll, vextq_u64(zero, mid, 1));
      let hi = veorq_u64(hh, vextq_u64(mid, zero, 1));
      let result = mont_reduce_neon(lo, hi);

      let r_lo = vgetq_lane_u64(result, 0) as u128;
      let r_hi = vgetq_lane_u64(result, 1) as u128;
      r_lo | (r_hi << 64)
    }
  }
}

// s390x VGFM backend (Galois field multiply)

#[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
mod s390x_vgfm {
  use core::{arch::asm, simd::i64x2};

  /// 64×64→128 carryless multiply using VGFM mode 3 (doubleword).
  ///
  /// Places operands in the low lane (element 1) with the high lane zeroed,
  /// so VGFM computes `0*0 XOR a*b = a*b`.
  ///
  /// # Safety
  /// Caller must ensure the z/Vector facility is available.
  #[inline]
  #[target_feature(enable = "vector")]
  unsafe fn mul64(a: u64, b: u64) -> i64x2 {
    let va = i64x2::from_array([0, a.cast_signed()]);
    let vb = i64x2::from_array([0, b.cast_signed()]);
    // SAFETY: Caller guarantees z/Vector facility is available.
    unsafe {
      let out: i64x2;
      asm!(
        "vgfm {out}, {a}, {b}, 3",
        out = lateout(vreg) out,
        a = in(vreg) va,
        b = in(vreg) vb,
        options(nomem, nostack, pure),
      );
      out
    }
  }

  /// Per-lane left shift of both 64-bit elements.
  ///
  /// # Safety
  /// Caller must ensure the z/Vector facility is available.
  #[inline]
  #[target_feature(enable = "vector")]
  unsafe fn veslg<const N: u32>(a: i64x2) -> i64x2 {
    // SAFETY: Caller guarantees z/Vector facility is available via target_feature gate.
    unsafe {
      let out: i64x2;
      asm!(
        "veslg {out}, {a}, {n}",
        out = lateout(vreg) out,
        a = in(vreg) a,
        n = const N,
        options(nomem, nostack, pure),
      );
      out
    }
  }

  /// Per-lane logical right shift of both 64-bit elements.
  ///
  /// # Safety
  /// Caller must ensure the z/Vector facility is available.
  #[inline]
  #[target_feature(enable = "vector")]
  unsafe fn vesrlg<const N: u32>(a: i64x2) -> i64x2 {
    // SAFETY: Caller guarantees z/Vector facility is available via target_feature gate.
    unsafe {
      let out: i64x2;
      asm!(
        "vesrlg {out}, {a}, {n}",
        out = lateout(vreg) out,
        a = in(vreg) a,
        n = const N,
        options(nomem, nostack, pure),
      );
      out
    }
  }

  /// Cross-lane byte shift: `high128((a || b) << N*8 bits)`.
  ///
  /// - `vsldb(v, zero, 8)`: moves low lane to high, zeros low = `v << 64`
  /// - `vsldb(zero, v, 8)`: moves high lane to low, zeros high = `v >> 64`
  ///
  /// # Safety
  /// Caller must ensure the z/Vector facility is available.
  #[inline]
  #[target_feature(enable = "vector")]
  unsafe fn vsldb<const N: u32>(a: i64x2, b: i64x2) -> i64x2 {
    // SAFETY: Caller guarantees z/Vector facility is available via target_feature gate.
    unsafe {
      let out: i64x2;
      asm!(
        "vsldb {out}, {a}, {b}, {n}",
        out = lateout(vreg) out,
        a = in(vreg) a,
        b = in(vreg) b,
        n = const N,
        options(nomem, nostack, pure),
      );
      out
    }
  }

  /// Montgomery reduction of a 256-bit product [lo:hi] modulo POLYVAL's polynomial.
  ///
  /// Structurally identical to `mont_reduce_sse2` / `mont_reduce_neon`,
  /// using s390x VESLG/VESRLG for per-lane shifts and VSLDB for cross-lane
  /// byte shifts.
  ///
  /// # Safety
  /// Caller must ensure the z/Vector facility is available.
  #[inline]
  #[target_feature(enable = "vector")]
  unsafe fn mont_reduce(lo: i64x2, hi: i64x2) -> i64x2 {
    // SAFETY: target_feature gate guarantees z/Vector availability.
    unsafe {
      let zero = i64x2::from_array([0, 0]);

      // Phase 1: left-shift contribution from both lo lanes.
      // Shifts 63, 62, 57 correspond to polynomial taps 127, 126, 121.
      let left = veslg::<63>(lo) ^ veslg::<62>(lo) ^ veslg::<57>(lo);

      // Fold: move low lane's left shifts to high lane (lo → hi propagation).
      // On s390x (BE): element 1 (low) → element 0 (high).
      let lo_folded = lo ^ vsldb::<8>(left, zero);

      // Right-shift + identity contribution.
      let right = lo_folded ^ vesrlg::<1>(lo_folded) ^ vesrlg::<2>(lo_folded) ^ vesrlg::<7>(lo_folded);

      // Phase 2: left-shift from lo_folded.
      let left2 = veslg::<63>(lo_folded) ^ veslg::<62>(lo_folded) ^ veslg::<57>(lo_folded);

      // Final: hi XOR right XOR (high lane of left2 moved to low position).
      hi ^ right ^ vsldb::<8>(zero, left2)
    }
  }

  /// Core VGFM multiply + reduce — `#[inline(always)]` for guaranteed inlining.
  ///
  /// # Safety
  /// Caller must ensure the z/Vector facility is available.
  #[target_feature(enable = "vector")]
  #[inline]
  pub(super) unsafe fn clmul128_reduce_core(a: u128, b: u128) -> u128 {
    // SAFETY: caller guarantees z/Vector availability via target_feature chain.
    unsafe {
      let (a_lo, a_hi) = super::split_u128_le(a);
      let (b_lo, b_hi) = super::split_u128_le(b);
      let zero = i64x2::from_array([0, 0]);

      // Karatsuba: 3 VGFM multiplies.
      let v0 = mul64(a_lo, b_lo);
      let v1 = mul64(a_hi, b_hi);
      let v2 = mul64(a_lo ^ a_hi, b_lo ^ b_hi);
      let mid = v2 ^ v0 ^ v1;

      // Assemble 256-bit product [lo_128 : hi_128].
      let lo_128 = v0 ^ vsldb::<8>(mid, zero);
      let hi_128 = v1 ^ vsldb::<8>(zero, mid);

      let result = mont_reduce(lo_128, hi_128);
      let arr = result.to_array();
      (u128::from(arr[0].cast_unsigned()) << 64) | u128::from(arr[1].cast_unsigned())
    }
  }

  /// Combined 128×128 carryless multiply + Montgomery reduce using VGFM.
  ///
  /// Karatsuba decomposition with 3 VGFM multiplies (vs 4 schoolbook).
  ///
  /// # Safety
  /// Caller must ensure the z/Vector facility is available.
  #[target_feature(enable = "vector")]
  pub(super) unsafe fn clmul128_reduce(a: u128, b: u128) -> u128 {
    // SAFETY: target_feature gate guarantees z/Vector availability.
    unsafe { clmul128_reduce_core(a, b) }
  }

  /// 4-block wide Karatsuba multiply + single Montgomery reduction.
  ///
  /// 12 independent VGFM (4 × 3 Karatsuba), then one vector
  /// Montgomery reduction.
  ///
  /// # Safety
  /// Caller must ensure the z/Vector facility is available.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "vector")]
  #[inline]
  pub(super) unsafe fn aggregate_4blocks(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u128; 4]) -> u128 {
    // SAFETY: target_feature gate guarantees z/Vector availability.
    unsafe {
      let b0 = acc ^ blocks[0];
      let b1 = blocks[1];
      let b2 = blocks[2];
      let b3 = blocks[3];
      let (b0_lo, b0_hi) = super::split_u128_le(b0);
      let (b1_lo, b1_hi) = super::split_u128_le(b1);
      let (b2_lo, b2_hi) = super::split_u128_le(b2);
      let (b3_lo, b3_hi) = super::split_u128_le(b3);
      let (h0_lo, h0_hi) = super::split_u128_le(h_powers_rev[0]);
      let (h1_lo, h1_hi) = super::split_u128_le(h_powers_rev[1]);
      let (h2_lo, h2_hi) = super::split_u128_le(h_powers_rev[2]);
      let (h3_lo, h3_hi) = super::split_u128_le(h_powers_rev[3]);
      let zero = i64x2::from_array([0, 0]);

      // 12 VGFM: 4 blocks × 3 Karatsuba multiplies.
      let v0_0 = mul64(b0_lo, h0_lo);
      let v1_0 = mul64(b0_hi, h0_hi);
      let v2_0 = mul64(b0_lo ^ b0_hi, h0_lo ^ h0_hi);

      let v0_1 = mul64(b1_lo, h1_lo);
      let v1_1 = mul64(b1_hi, h1_hi);
      let v2_1 = mul64(b1_lo ^ b1_hi, h1_lo ^ h1_hi);

      let v0_2 = mul64(b2_lo, h2_lo);
      let v1_2 = mul64(b2_hi, h2_hi);
      let v2_2 = mul64(b2_lo ^ b2_hi, h2_lo ^ h2_hi);

      let v0_3 = mul64(b3_lo, h3_lo);
      let v1_3 = mul64(b3_hi, h3_hi);
      let v2_3 = mul64(b3_lo ^ b3_hi, h3_lo ^ h3_hi);

      // XOR all 4 Karatsuba intermediates (i64x2 vector XOR).
      let v0 = v0_0 ^ v0_1 ^ v0_2 ^ v0_3;
      let v1 = v1_0 ^ v1_1 ^ v1_2 ^ v1_3;
      let v2 = v2_0 ^ v2_1 ^ v2_2 ^ v2_3;
      let mid = v2 ^ v0 ^ v1;

      let lo_128 = v0 ^ vsldb::<8>(mid, zero);
      let hi_128 = v1 ^ vsldb::<8>(zero, mid);

      let result = mont_reduce(lo_128, hi_128);
      let arr = result.to_array();
      (u128::from(arr[0].cast_unsigned()) << 64) | u128::from(arr[1].cast_unsigned())
    }
  }
}

// powerpc64 VPMSUMD backend (polynomial multiply-sum doubleword)

#[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
mod ppc_vpmsum {
  use core::{arch::asm, simd::i64x2};

  /// 64×64→128 carryless multiply using vpmsumd.
  ///
  /// Match the existing POWER checksum kernels' lane convention:
  /// lane 0 carries the low 64 bits, lane 1 the high 64 bits.
  ///
  /// # Safety
  /// Caller must ensure POWER8 vector crypto is available.
  #[inline]
  #[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
  unsafe fn mul64(a: u64, b: u64) -> (u64, u64) {
    let va = i64x2::from_array([a.cast_signed(), 0]);
    let vb = i64x2::from_array([b.cast_signed(), 0]);
    // SAFETY: Caller guarantees POWER8 crypto availability.
    unsafe {
      let out: i64x2;
      asm!(
        "vpmsumd {out}, {a}, {b}",
        out = lateout(vreg) out,
        a = in(vreg) va,
        b = in(vreg) vb,
        options(nomem, nostack, pure),
      );
      let [lo, hi] = out.to_array();
      (lo.cast_unsigned(), hi.cast_unsigned())
    }
  }

  /// Core VPMSUMD multiply + reduce — `#[inline(always)]` for guaranteed inlining.
  ///
  /// # Safety
  /// Caller must ensure POWER8 vector crypto is available.
  #[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
  #[inline]
  pub(super) unsafe fn clmul128_reduce_core(a: u128, b: u128) -> u128 {
    // SAFETY: caller guarantees POWER8 crypto availability via target_feature chain.
    unsafe {
      let (a_lo, a_hi) = super::split_u128_le(a);
      let (b_lo, b_hi) = super::split_u128_le(b);

      // Karatsuba: 3 vpmsumd multiplies.
      let (v0_lo, v0_hi) = mul64(a_lo, b_lo);
      let (v1_lo, v1_hi) = mul64(a_hi, b_hi);
      let (v2_lo, v2_hi) = mul64(a_lo ^ a_hi, b_lo ^ b_hi);

      let mid_lo = v2_lo ^ v0_lo ^ v1_lo;
      let mid_hi = v2_hi ^ v0_hi ^ v1_hi;

      super::mont_reduce([v0_lo, v0_hi ^ mid_lo, v1_lo ^ mid_hi, v1_hi])
    }
  }

  /// Combined 128×128 carryless multiply + Montgomery reduce using vpmsumd.
  ///
  /// Karatsuba decomposition with 3 `vpmsumd` multiplies, then the same
  /// scalar Montgomery reduction as the portable path.
  ///
  /// # Safety
  /// Caller must ensure POWER8 crypto instructions are available.
  #[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
  pub(super) unsafe fn clmul128_reduce(a: u128, b: u128) -> u128 {
    // SAFETY: target_feature gate guarantees POWER8 crypto availability.
    unsafe { clmul128_reduce_core(a, b) }
  }

  /// 4-block wide Karatsuba multiply + single Montgomery reduction.
  ///
  /// 12 independent `vpmsumd` (4 × 3 Karatsuba), then one scalar
  /// Montgomery reduction.
  ///
  /// # Safety
  /// Caller must ensure POWER8 vector crypto is available.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
  #[inline]
  pub(super) unsafe fn aggregate_4blocks(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u128; 4]) -> u128 {
    // SAFETY: target_feature gate guarantees POWER8 crypto availability.
    unsafe {
      let b0 = acc ^ blocks[0];
      let b1 = blocks[1];
      let b2 = blocks[2];
      let b3 = blocks[3];
      let (b0_lo, b0_hi) = super::split_u128_le(b0);
      let (b1_lo, b1_hi) = super::split_u128_le(b1);
      let (b2_lo, b2_hi) = super::split_u128_le(b2);
      let (b3_lo, b3_hi) = super::split_u128_le(b3);
      let (h0_lo, h0_hi) = super::split_u128_le(h_powers_rev[0]);
      let (h1_lo, h1_hi) = super::split_u128_le(h_powers_rev[1]);
      let (h2_lo, h2_hi) = super::split_u128_le(h_powers_rev[2]);
      let (h3_lo, h3_hi) = super::split_u128_le(h_powers_rev[3]);

      // 12 vpmsumd: 4 blocks × 3 Karatsuba multiplies.
      let (z0_0l, z0_0h) = mul64(b0_lo, h0_lo);
      let (z1_0l, z1_0h) = mul64(b0_hi, h0_hi);
      let (z2_0l, z2_0h) = mul64(b0_lo ^ b0_hi, h0_lo ^ h0_hi);

      let (z0_1l, z0_1h) = mul64(b1_lo, h1_lo);
      let (z1_1l, z1_1h) = mul64(b1_hi, h1_hi);
      let (z2_1l, z2_1h) = mul64(b1_lo ^ b1_hi, h1_lo ^ h1_hi);

      let (z0_2l, z0_2h) = mul64(b2_lo, h2_lo);
      let (z1_2l, z1_2h) = mul64(b2_hi, h2_hi);
      let (z2_2l, z2_2h) = mul64(b2_lo ^ b2_hi, h2_lo ^ h2_hi);

      let (z0_3l, z0_3h) = mul64(b3_lo, h3_lo);
      let (z1_3l, z1_3h) = mul64(b3_hi, h3_hi);
      let (z2_3l, z2_3h) = mul64(b3_lo ^ b3_hi, h3_lo ^ h3_hi);

      // XOR all 4 Karatsuba intermediates.
      let z0_lo = z0_0l ^ z0_1l ^ z0_2l ^ z0_3l;
      let z0_hi = z0_0h ^ z0_1h ^ z0_2h ^ z0_3h;
      let z1_lo = z1_0l ^ z1_1l ^ z1_2l ^ z1_3l;
      let z1_hi = z1_0h ^ z1_1h ^ z1_2h ^ z1_3h;
      let z2_lo = z2_0l ^ z2_1l ^ z2_2l ^ z2_3l;
      let z2_hi = z2_0h ^ z2_1h ^ z2_2h ^ z2_3h;

      let mid_lo = z2_lo ^ z0_lo ^ z1_lo;
      let mid_hi = z2_hi ^ z0_hi ^ z1_hi;

      super::mont_reduce([z0_lo, z0_hi ^ mid_lo, z1_lo ^ mid_hi, z1_hi])
    }
  }
}

// riscv64 Zvbc backend (vector carryless multiply)

#[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
mod rv_clmul {
  use core::arch::asm;

  /// 64×64→128 carryless multiply using Zvbc (vclmul.vx + vclmulh.vx).
  ///
  /// Uses the clobber-only vreg workaround: data shuttled through GPRs
  /// and memory; vector registers referenced by explicit names.
  ///
  /// # Safety
  /// Caller must ensure the V and Zvbc extensions are available.
  #[inline]
  #[target_feature(enable = "v", enable = "zvbc")]
  unsafe fn mul64(a: u64, b: u64) -> (u64, u64) {
    // SAFETY: Caller guarantees Zvbc availability.
    unsafe {
      let lo: u64;
      let hi: u64;
      asm!(
        "vsetivli zero, 1, e64, m1, ta, ma",
        "vmv.v.x v0, {a}",
        "vclmul.vx v1, v0, {b}",
        "vclmulh.vx v2, v0, {b}",
        "vmv.x.s {lo}, v1",
        "vmv.x.s {hi}, v2",
        a = in(reg) a,
        b = in(reg) b,
        lo = lateout(reg) lo,
        hi = lateout(reg) hi,
        out("v0") _,
        out("v1") _,
        out("v2") _,
        options(nostack),
      );
      (lo, hi)
    }
  }

  /// Combined 128×128 carryless multiply + Montgomery reduce using Zvbc.
  ///
  /// Karatsuba decomposition with 3 vclmul/vclmulh pairs, then scalar
  /// Montgomery reduction (reuses the portable `mont_reduce`).
  ///
  /// # Safety
  /// Caller must ensure Zvbc vector extension is available.
  #[target_feature(enable = "v", enable = "zvbc")]
  pub(super) unsafe fn clmul128_reduce(a: u128, b: u128) -> u128 {
    // SAFETY: target_feature gate guarantees Zvbc availability.
    unsafe {
      let (a_lo, a_hi) = super::split_u128_le(a);
      let (b_lo, b_hi) = super::split_u128_le(b);

      // Karatsuba: 3 multiplies.
      let (v0_lo, v0_hi) = mul64(a_lo, b_lo);
      let (v1_lo, v1_hi) = mul64(a_hi, b_hi);
      let (v2_lo, v2_hi) = mul64(a_lo ^ a_hi, b_lo ^ b_hi);

      // Cross term.
      let mid_lo = v2_lo ^ v0_lo ^ v1_lo;
      let mid_hi = v2_hi ^ v0_hi ^ v1_hi;

      // Assemble 256-bit product as [w0, w1, w2, w3] (low to high).
      let w0 = v0_lo;
      let w1 = v0_hi ^ mid_lo;
      let w2 = v1_lo ^ mid_hi;
      let w3 = v1_hi;

      // Reuse portable Montgomery reduction.
      super::mont_reduce([w0, w1, w2, w3])
    }
  }
}

// riscv64 Zbc backend (scalar carryless multiply)

#[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
mod rv_scalar_clmul {
  use core::arch::asm;

  /// 64×64→128 carryless multiply using scalar Zbc (clmul + clmulh).
  ///
  /// Identical encoding to Zbkc — dispatch checks either cap at runtime.
  ///
  /// # Safety
  /// Caller must ensure the Zbc or Zbkc extension is available.
  #[inline]
  #[target_feature(enable = "zbc")]
  unsafe fn mul64(a: u64, b: u64) -> (u64, u64) {
    // SAFETY: Caller guarantees Zbc availability; clmul/clmulh are pure
    // register-to-register instructions with no memory side effects. `lo` is
    // written before `clmulh` reads `a` and `b`, so it must not share their
    // register (`out`, not `lateout`); `hi` is written last.
    unsafe {
      let lo: u64;
      let hi: u64;
      asm!(
        "clmul {lo}, {a}, {b}",
        "clmulh {hi}, {a}, {b}",
        a = in(reg) a,
        b = in(reg) b,
        lo = out(reg) lo,
        hi = lateout(reg) hi,
        options(nomem, nostack, pure),
      );
      (lo, hi)
    }
  }

  /// Combined 128×128 carryless multiply + Montgomery reduce using scalar Zbc.
  ///
  /// Karatsuba decomposition with 3 × clmul/clmulh pairs, followed by portable
  /// Montgomery reduction.
  ///
  /// # Safety
  /// Caller must ensure Zbc or Zbkc scalar extension is available.
  #[target_feature(enable = "zbc")]
  pub(super) unsafe fn clmul128_reduce(a: u128, b: u128) -> u128 {
    // SAFETY: target_feature gate guarantees Zbc availability. mul64 calls
    // are safe within this target_feature scope.
    unsafe {
      let (a_lo, a_hi) = super::split_u128_le(a);
      let (b_lo, b_hi) = super::split_u128_le(b);

      // Karatsuba: 3 multiplies instead of 4.
      let (v0_lo, v0_hi) = mul64(a_lo, b_lo);
      let (v1_lo, v1_hi) = mul64(a_hi, b_hi);
      let (v2_lo, v2_hi) = mul64(a_lo ^ a_hi, b_lo ^ b_hi);

      // Cross term.
      let mid_lo = v2_lo ^ v0_lo ^ v1_lo;
      let mid_hi = v2_hi ^ v0_hi ^ v1_hi;

      super::mont_reduce([v0_lo, v0_hi ^ mid_lo, v1_lo ^ mid_hi, v1_hi])
    }
  }
}

// x86_64 VPCLMULQDQ wide backend (4-block aggregate)

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod vpclmul {
  use core::arch::x86_64::*;

  /// `mont_reduce_sse2` on each 128-bit lane.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  fn mont_reduce4(lo: __m512i, hi: __m512i) -> __m512i {
    // Per-lane image of `pclmul::mont_reduce_sse2`: 64-bit element shifts stay within
    // elements and the 8-byte shifts stay within each 128-bit lane.
    let left = _mm512_xor_si512(
      _mm512_xor_si512(_mm512_slli_epi64::<63>(lo), _mm512_slli_epi64::<62>(lo)),
      _mm512_slli_epi64::<57>(lo),
    );
    let lo_folded = _mm512_xor_si512(lo, _mm512_bslli_epi128::<8>(left));
    let right = _mm512_xor_si512(
      _mm512_xor_si512(lo_folded, _mm512_srli_epi64::<1>(lo_folded)),
      _mm512_xor_si512(_mm512_srli_epi64::<2>(lo_folded), _mm512_srli_epi64::<7>(lo_folded)),
    );
    let left2 = _mm512_xor_si512(
      _mm512_xor_si512(_mm512_slli_epi64::<63>(lo_folded), _mm512_slli_epi64::<62>(lo_folded)),
      _mm512_slli_epi64::<57>(lo_folded),
    );
    _mm512_xor_si512(_mm512_xor_si512(hi, right), _mm512_bsrli_epi128::<8>(left2))
  }

  /// Four lane-wise Montgomery products `M(a_i, b_i)`, each equal to `pclmul::clmul128_reduce`.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  fn mul4(a: __m512i, b: __m512i) -> __m512i {
    let lo = _mm512_clmulepi64_epi128(a, b, 0x00);
    let hi = _mm512_clmulepi64_epi128(a, b, 0x11);
    let mid = _mm512_xor_si512(
      _mm512_clmulepi64_epi128(a, b, 0x10),
      _mm512_clmulepi64_epi128(a, b, 0x01),
    );
    let lo_128 = _mm512_xor_si512(lo, _mm512_bslli_epi128::<8>(mid));
    let hi_128 = _mm512_xor_si512(hi, _mm512_bsrli_epi128::<8>(mid));
    mont_reduce4(lo_128, hi_128)
  }

  /// Fill `powers[i]` with `H^(i + 1)` four lanes at a time.
  ///
  /// After the scalar `H .. H^4`, each step multiplies every existing group of four by
  /// `H^k`, where `k` is the current table length, doubling the table: 31 vector products
  /// for 128 powers, and each step's products are independent. Montgomery products compose
  /// (`M(H^a, H^b) = H^(a + b)`), so every lane equals the serial chain exactly. All indices
  /// depend only on the public table length.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ.
  #[cfg(feature = "aes-gcm-siv")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  pub(super) fn precompute_powers<const N: usize>(h: u128, powers: &mut [u128; N]) {
    // The caller selects this path only for N >= 4 with N a multiple of 4.
    debug_assert!(N >= 4 && N.is_multiple_of(4));
    // SAFETY: PCLMULQDQ and SSE2 are part of this function's target features.
    unsafe {
      powers[0] = h;
      powers[1] = super::pclmul::clmul128_reduce(h, h);
      powers[2] = super::pclmul::clmul128_reduce(powers[1], h);
      powers[3] = super::pclmul::clmul128_reduce(powers[1], powers[1]);
    }
    let mut filled = 4usize;
    while filled < N {
      let count = filled.min(N.strict_sub(filled));
      let (done, rest) = powers.split_at_mut(filled);
      let factor = _mm512_broadcast_i32x4(u128_to_m128(done[filled.strict_sub(1)]));
      for (source, target) in done[..count]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rest[..count].as_chunks_mut::<4>().0)
      {
        // SAFETY: each chunk is four initialized, contiguous u128 values (64 bytes), and
        // unaligned loads and stores are permitted. `source` and `target` are disjoint.
        unsafe {
          let product = mul4(_mm512_loadu_si512(source.as_ptr().cast()), factor);
          _mm512_storeu_si512(target.as_mut_ptr().cast(), product);
        }
      }
      filled = filled.strict_add(count);
    }
  }

  /// Write `[H^16, ..., H^2, H]` to the 16 powers before `end`.
  ///
  /// Five lane-wise products in registers, with a dependency depth of four: `H^2`, then `H^4`
  /// and `H^3`, then one group of four, then two. Montgomery products compose
  /// (`M(H^a, H^b) = H^(a + b)`), so every lane equals the serial chain exactly.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ, and the 16
  /// powers before `end` must be writable.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  pub(super) unsafe fn powers_rev_16(h: u128, end: *mut u128) {
    let h1 = u128_to_m128(h);
    let h1_lane = _mm512_zextsi128_si512(h1);
    let h2 = _mm512_castsi512_si128(mul4(h1_lane, h1_lane));
    // `[H^2, H]` gives `[H^4, H^3]`, and both pairs form the first group of four.
    let pair = _mm256_set_m128i(h1, h2);
    let squares = mul4(_mm512_broadcast_i32x4(h2), _mm512_zextsi256_si512(pair));
    let low = _mm512_inserti64x4::<1>(squares, pair);
    let mid = mul4(low, _mm512_broadcast_i32x4(_mm512_castsi512_si128(squares)));
    let h8 = _mm512_broadcast_i32x4(_mm512_castsi512_si128(mid));
    // SAFETY: the caller's contract covers the four 64-byte stores, which fill the 16 powers
    // before `end`. Unaligned vector stores are permitted.
    unsafe {
      _mm512_storeu_si512(end.sub(16).cast(), mul4(mid, h8));
      _mm512_storeu_si512(end.sub(12).cast(), mul4(low, h8));
      _mm512_storeu_si512(end.sub(8).cast(), mid);
      _mm512_storeu_si512(end.sub(4).cast(), low);
    }
  }

  /// Extend the reversed powers that end at `end` from `[H^filled, ..., H]` to `[H^want, ..., H]`.
  ///
  /// Each step multiplies every group of four powers by `H^filled`, which doubles the table:
  /// the products of one step are independent, and 28 of them extend 16 powers to 128. Every
  /// lane equals the serial chain exactly, as in [`powers_rev_16`]. All indices depend only on
  /// the public table lengths.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ. `filled` is a
  /// multiple of 4, and `want` is `filled` times a power of two. The `want` powers before `end`
  /// are writable, no other reference covers the `want - filled` new ones, and the last `filled`
  /// are initialized.
  #[cfg(all(feature = "aes-gcm", any(target_os = "linux", target_os = "windows")))]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  pub(super) unsafe fn extend_powers_rev(end: *mut u128, mut filled: usize, want: usize) {
    // SAFETY: the caller's contract covers the features and every read and write below: each
    // step reads the last `filled` powers and writes the `filled` powers before them, within
    // the `want` powers before `end`. Unaligned vector loads and stores are permitted.
    unsafe {
      while filled < want {
        let source = end.sub(filled);
        let factor = _mm512_broadcast_i32x4(_mm_loadu_si128(source.cast()));
        for group in (0..filled).step_by(4) {
          let lanes = source.add(group);
          let product = mul4(_mm512_loadu_si512(lanes.cast()), factor);
          _mm512_storeu_si512(lanes.sub(filled).cast(), product);
        }
        filled = filled.strict_mul(2);
      }
    }
  }

  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[inline]
  fn u128_to_m128(value: u128) -> __m128i {
    // SAFETY: SSE2 is the x86-64 baseline; the load reads the 16 initialized bytes of `value`.
    unsafe { _mm_loadu_si128(core::ptr::from_ref(&value).cast()) }
  }

  /// Reduce four already packed POLYVAL-domain lanes into one accumulator.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
  /// VPCLMULQDQ + PCLMULQDQ + SSE2.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  unsafe fn aggregate_lanes(data: __m512i, h_powers_rev: &[u128; 4]) -> u128 {
    // SAFETY: x86 VPCLMUL aggregation because:
    // 1. This function's caller guarantees all required target features.
    // 2. `data` contains four initialized POLYVAL-domain lanes and `h_powers_rev` has four powers.
    unsafe {
      // Load H powers [H^4, H^3, H^2, H].
      let h_vec = _mm512_loadu_si512(h_powers_rev.as_ptr().cast());

      // 4-way parallel Karatsuba: 3 VPCLMULQDQ instructions.
      let lo = _mm512_clmulepi64_epi128(data, h_vec, 0x00); // a_lo * b_lo
      let hi = _mm512_clmulepi64_epi128(data, h_vec, 0x11); // a_hi * b_hi
      let data_mid = _mm512_xor_si512(data, _mm512_shuffle_epi32::<0x4e>(data));
      let h_mid = _mm512_xor_si512(h_vec, _mm512_shuffle_epi32::<0x4e>(h_vec));
      let mid = _mm512_xor_si512(
        _mm512_xor_si512(_mm512_clmulepi64_epi128(data_mid, h_mid, 0x00), lo),
        hi,
      );

      // Assemble per-lane 256-bit products [lo_128 : hi_128].
      let lo_128 = _mm512_xor_si512(lo, _mm512_bslli_epi128(mid, 8));
      let hi_128 = _mm512_xor_si512(hi, _mm512_bsrli_epi128(mid, 8));

      // Reduce 4 lanes -> 1 lane via cascading XOR.
      let lo_0 = _mm512_extracti64x2_epi64(lo_128, 0);
      let lo_1 = _mm512_extracti64x2_epi64(lo_128, 1);
      let lo_2 = _mm512_extracti64x2_epi64(lo_128, 2);
      let lo_3 = _mm512_extracti64x2_epi64(lo_128, 3);
      let lo_sum = _mm_xor_si128(_mm_xor_si128(lo_0, lo_1), _mm_xor_si128(lo_2, lo_3));

      let hi_0 = _mm512_extracti64x2_epi64(hi_128, 0);
      let hi_1 = _mm512_extracti64x2_epi64(hi_128, 1);
      let hi_2 = _mm512_extracti64x2_epi64(hi_128, 2);
      let hi_3 = _mm512_extracti64x2_epi64(hi_128, 3);
      let hi_sum = _mm_xor_si128(_mm_xor_si128(hi_0, hi_1), _mm_xor_si128(hi_2, hi_3));

      // Single Montgomery reduction.
      let result = super::pclmul::mont_reduce_sse2(lo_sum, hi_sum);

      let mut out = 0u128;
      _mm_storeu_si128(core::ptr::from_mut(&mut out).cast(), result);
      out
    }
  }

  /// Reduce sixteen already packed POLYVAL-domain lanes into one accumulator.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
  /// VPCLMULQDQ + PCLMULQDQ + SSE2.
  #[cfg(feature = "aes-gcm-siv")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  unsafe fn aggregate_16_lanes(data: [__m512i; 4], h_powers_rev: &[u128; 16]) -> u128 {
    // SAFETY: x86 VPCLMUL 16-block aggregation because:
    // 1. This function's caller guarantees all required target features.
    // 2. `data` contains sixteen initialized POLYVAL-domain lanes in order.
    // 3. `h_powers_rev` contains exactly [H^16, H^15, ..., H], matching the lanes.
    unsafe {
      let mut lo_sum = _mm512_setzero_si512();
      let mut hi_sum = _mm512_setzero_si512();

      macro_rules! fold_lanes {
        ($data:expr, $power_offset:expr) => {{
          let h_vec = _mm512_loadu_si512(h_powers_rev.as_ptr().add($power_offset).cast());
          let lo = _mm512_clmulepi64_epi128($data, h_vec, 0x00);
          let hi = _mm512_clmulepi64_epi128($data, h_vec, 0x11);
          let data_mid = _mm512_xor_si512($data, _mm512_shuffle_epi32::<0x4e>($data));
          let h_mid = _mm512_xor_si512(h_vec, _mm512_shuffle_epi32::<0x4e>(h_vec));
          let mid = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_clmulepi64_epi128(data_mid, h_mid, 0x00), lo),
            hi,
          );

          lo_sum = _mm512_xor_si512(lo_sum, _mm512_xor_si512(lo, _mm512_bslli_epi128(mid, 8)));
          hi_sum = _mm512_xor_si512(hi_sum, _mm512_xor_si512(hi, _mm512_bsrli_epi128(mid, 8)));
        }};
      }

      fold_lanes!(data[0], 0);
      fold_lanes!(data[1], 4);
      fold_lanes!(data[2], 8);
      fold_lanes!(data[3], 12);

      let lo_0 = _mm512_extracti64x2_epi64(lo_sum, 0);
      let lo_1 = _mm512_extracti64x2_epi64(lo_sum, 1);
      let lo_2 = _mm512_extracti64x2_epi64(lo_sum, 2);
      let lo_3 = _mm512_extracti64x2_epi64(lo_sum, 3);
      let lo = _mm_xor_si128(_mm_xor_si128(lo_0, lo_1), _mm_xor_si128(lo_2, lo_3));

      let hi_0 = _mm512_extracti64x2_epi64(hi_sum, 0);
      let hi_1 = _mm512_extracti64x2_epi64(hi_sum, 1);
      let hi_2 = _mm512_extracti64x2_epi64(hi_sum, 2);
      let hi_3 = _mm512_extracti64x2_epi64(hi_sum, 3);
      let hi = _mm_xor_si128(_mm_xor_si128(hi_0, hi_1), _mm_xor_si128(hi_2, hi_3));

      let result = super::pclmul::mont_reduce_sse2(lo, hi);
      let mut out = 0u128;
      _mm_storeu_si128(core::ptr::from_mut(&mut out).cast(), result);
      out
    }
  }

  /// Convert four big-endian GHASH lanes into POLYVAL-domain lanes.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq")]
  #[inline]
  unsafe fn be_lanes(raw: __m512i) -> __m512i {
    let reverse_bytes = _mm512_set_epi32(
      0x0001_0203,
      0x0405_0607,
      0x0809_0a0b,
      0x0c0d_0e0f,
      0x0001_0203,
      0x0405_0607,
      0x0809_0a0b,
      0x0c0d_0e0f,
      0x0001_0203,
      0x0405_0607,
      0x0809_0a0b,
      0x0c0d_0e0f,
      0x0001_0203,
      0x0405_0607,
      0x0809_0a0b,
      0x0c0d_0e0f,
    );
    _mm512_shuffle_epi8(raw, reverse_bytes)
  }

  /// Convert four big-endian GHASH lanes and XOR `acc` into the first lane.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + SSE2.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  unsafe fn be_lanes_with_acc(acc: u128, raw: __m512i) -> __m512i {
    // SAFETY: direct GHASH lane conversion because:
    // 1. This function's caller guarantees the required x86 target features.
    // 2. `raw` contains four initialized big-endian GHASH lanes and `acc` is initialized.
    unsafe {
      let data = be_lanes(raw);
      let acc_lane = _mm512_zextsi128_si512(_mm_loadu_si128(core::ptr::from_ref(&acc).cast()));
      _mm512_xor_si512(data, acc_lane)
    }
  }

  /// Load four big-endian GHASH blocks and XOR `acc` into the first lane.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + SSE2.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  unsafe fn load_be_4blocks(acc: u128, block_bytes: &[u8; 64]) -> __m512i {
    // SAFETY: direct GHASH byte loading because:
    // 1. This function's caller guarantees the required x86 target features.
    // 2. `block_bytes` is exactly 64 initialized bytes and `acc` is an initialized field element.
    unsafe {
      let raw = _mm512_loadu_si512(block_bytes.as_ptr().cast());
      be_lanes_with_acc(acc, raw)
    }
  }

  /// Process 4 blocks in parallel using VPCLMULQDQ schoolbook-then-reduce.
  ///
  /// Computes: (acc ^ b0) * H4 ^ b1 * H3 ^ b2 * H2 ^ b3 * H
  ///
  /// The 4 schoolbook 128x128 products are computed in parallel with 4
  /// `_mm512_clmulepi64_epi128` instructions, XOR'd together into one
  /// 256-bit aggregate, then reduced with a single Montgomery reduction.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
  /// VPCLMULQDQ + PCLMULQDQ + SSE2.
  #[cfg(any(feature = "aes-gcm", test))]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  pub(super) unsafe fn aggregate_4blocks(
    acc: u128,
    h_powers_rev: &[u128; 4], // [H^4, H^3, H^2, H]
    blocks: &[u128; 4],       // [b0, b1, b2, b3] in correct domain
  ) -> u128 {
    // SAFETY: x86 VPCLMUL aggregation because:
    // 1. This function's caller guarantees all required target features.
    // 2. `blocks` and `h_powers_rev` are fixed 4-lane initialized arrays.
    unsafe {
      // XOR accumulator into the first block.
      let mut block_data = *blocks;
      block_data[0] ^= acc;
      let data = _mm512_loadu_si512(block_data.as_ptr().cast());
      aggregate_lanes(data, h_powers_rev)
    }
  }

  /// Process 4 little-endian POLYVAL blocks directly from bytes.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
  /// VPCLMULQDQ + PCLMULQDQ + SSE2, and `block_ptr` must point at at least
  /// 64 initialized bytes.
  #[cfg(feature = "aes-gcm-siv")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  pub(super) unsafe fn aggregate_4blocks_le_bytes(acc: u128, h_powers_rev: &[u128; 4], block_ptr: *const u8) -> u128 {
    // SAFETY: direct-byte POLYVAL aggregation because:
    // 1. This function's caller guarantees all required x86 target features.
    // 2. `block_ptr` points at four initialized 16-byte POLYVAL blocks.
    // 3. POLYVAL uses little-endian field encoding, so byte memory order already matches the lane
    //    representation expected by `aggregate_lanes`.
    unsafe {
      let data = _mm512_loadu_si512(block_ptr.cast());
      let acc_lane = _mm512_zextsi128_si512(_mm_loadu_si128(core::ptr::from_ref(&acc).cast()));
      aggregate_lanes(_mm512_xor_si512(data, acc_lane), h_powers_rev)
    }
  }

  /// Process 16 little-endian POLYVAL blocks directly from bytes.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
  /// VPCLMULQDQ + PCLMULQDQ + SSE2, and `block_ptr` must point at at least
  /// 256 initialized bytes.
  #[cfg(feature = "aes-gcm-siv")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  pub(super) unsafe fn aggregate_16blocks_le_bytes(acc: u128, h_powers_rev: &[u128; 16], block_ptr: *const u8) -> u128 {
    // SAFETY: direct-byte POLYVAL aggregation because:
    // 1. This function's caller guarantees all required x86 target features.
    // 2. `block_ptr` points at sixteen initialized 16-byte POLYVAL blocks.
    // 3. Only the first lane receives the incoming accumulator, matching the POLYVAL recurrence.
    unsafe {
      let data0 = _mm512_loadu_si512(block_ptr.cast());
      let acc_lane = _mm512_zextsi128_si512(_mm_loadu_si128(core::ptr::from_ref(&acc).cast()));
      aggregate_16_lanes(
        [
          _mm512_xor_si512(data0, acc_lane),
          _mm512_loadu_si512(block_ptr.add(64).cast()),
          _mm512_loadu_si512(block_ptr.add(128).cast()),
          _mm512_loadu_si512(block_ptr.add(192).cast()),
        ],
        h_powers_rev,
      )
    }
  }

  /// Process 4 big-endian GHASH blocks directly from bytes.
  ///
  /// Equivalent to `aggregate_4blocks(acc, h_powers_rev, blocks)` with
  /// `blocks[i] = u128::from_be_bytes(block_bytes[i])`, but keeps the
  /// byte-reversal and lane packing in SIMD.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
  /// VPCLMULQDQ + PCLMULQDQ + SSE2.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  pub(super) unsafe fn aggregate_4blocks_be_bytes(acc: u128, h_powers_rev: &[u128; 4], block_bytes: &[u8; 64]) -> u128 {
    // SAFETY: direct-byte GHASH aggregation because:
    // 1. This function's caller guarantees all required x86 target features.
    // 2. `block_bytes` is exactly four initialized 16-byte GHASH blocks.
    unsafe { aggregate_lanes(load_be_4blocks(acc, block_bytes), h_powers_rev) }
  }

  /// Fold the first `count` big-endian GHASH lanes of `raw` with one reduction.
  ///
  /// Lane `i < count` holds block `i`; every later lane is zero. The result is
  /// `(acc ⊕ X₀)·Hᶜᵒᵘⁿᵗ ⊕ X₁·Hᶜᵒᵘⁿᵗ⁻¹ ⊕ … ⊕ X_{count-1}·H`, the sequential
  /// GHASH update over those blocks.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
  /// VPCLMULQDQ + PCLMULQDQ + SSE2, and `1 <= count <= 16`.
  #[cfg(feature = "aes-gcm")]
  #[inline(always)]
  pub(super) unsafe fn aggregate_prefix_be_lanes(
    acc: u128,
    h_powers_rev: &[u128; 16],
    raw: &[__m512i; 4],
    count: usize,
  ) -> u128 {
    debug_assert!((1..=16).contains(&count));
    // SAFETY: direct-lane GHASH aggregation because:
    // 1. This function's caller guarantees all required x86 target features.
    // 2. `raw` holds initialized lanes; lanes at or after `count` are zero, so
    //    any power multiplies them to zero.
    // 3. A group of four lanes before the last partial group loads powers
    //    `H^(count-4g)..H^(count-4g-3)` from index `16-count+4g`, whose last
    //    element is at most index 15. The partial group shifts `[H⁴..H]`, loaded
    //    from index 12, so no load leaves the table.
    unsafe {
      let full = count.strict_div(4);
      let partial = count.strict_rem(4);
      let mut lo_sum = _mm512_setzero_si512();
      let mut hi_sum = _mm512_setzero_si512();
      for (group, &lanes) in raw.iter().enumerate().take(count.div_ceil(4)) {
        let data = if group == 0 {
          be_lanes_with_acc(acc, lanes)
        } else {
          be_lanes(lanes)
        };
        let h_vec = if group < full {
          _mm512_loadu_si512(
            h_powers_rev
              .as_ptr()
              .add(16usize.strict_sub(count).strict_add(group.strict_mul(4)))
              .cast(),
          )
        } else {
          let last = _mm512_loadu_si512(h_powers_rev.as_ptr().add(12).cast());
          let zero = _mm512_setzero_si512();
          match partial {
            1 => _mm512_alignr_epi64::<6>(zero, last),
            2 => _mm512_alignr_epi64::<4>(zero, last),
            _ => _mm512_alignr_epi64::<2>(zero, last),
          }
        };
        let lo = _mm512_clmulepi64_epi128(data, h_vec, 0x00);
        let hi = _mm512_clmulepi64_epi128(data, h_vec, 0x11);
        let data_mid = _mm512_xor_si512(data, _mm512_shuffle_epi32::<0x4e>(data));
        let h_mid = _mm512_xor_si512(h_vec, _mm512_shuffle_epi32::<0x4e>(h_vec));
        let mid = _mm512_xor_si512(
          _mm512_xor_si512(_mm512_clmulepi64_epi128(data_mid, h_mid, 0x00), lo),
          hi,
        );
        lo_sum = _mm512_xor_si512(lo_sum, _mm512_xor_si512(lo, _mm512_bslli_epi128(mid, 8)));
        hi_sum = _mm512_xor_si512(hi_sum, _mm512_xor_si512(hi, _mm512_bsrli_epi128(mid, 8)));
      }

      let lo_0 = _mm512_extracti64x2_epi64(lo_sum, 0);
      let lo_1 = _mm512_extracti64x2_epi64(lo_sum, 1);
      let lo_2 = _mm512_extracti64x2_epi64(lo_sum, 2);
      let lo_3 = _mm512_extracti64x2_epi64(lo_sum, 3);
      let lo = _mm_xor_si128(_mm_xor_si128(lo_0, lo_1), _mm_xor_si128(lo_2, lo_3));

      let hi_0 = _mm512_extracti64x2_epi64(hi_sum, 0);
      let hi_1 = _mm512_extracti64x2_epi64(hi_sum, 1);
      let hi_2 = _mm512_extracti64x2_epi64(hi_sum, 2);
      let hi_3 = _mm512_extracti64x2_epi64(hi_sum, 3);
      let hi = _mm_xor_si128(_mm_xor_si128(hi_0, hi_1), _mm_xor_si128(hi_2, hi_3));

      let result = super::pclmul::mont_reduce_sse2(lo, hi);
      let mut out = 0u128;
      _mm_storeu_si128(core::ptr::from_mut(&mut out).cast(), result);
      out
    }
  }
}

// x86_64: inline helpers for fused GCM paths

/// PCLMULQDQ-based 128×128 carryless multiply + Montgomery reduce.
///
/// # Safety
/// Caller must ensure PCLMULQDQ and SSE2 are available.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
#[target_feature(enable = "pclmulqdq,sse2")]
#[inline]
pub(super) unsafe fn x86_clmul128_reduce_inline(a: u128, b: u128) -> u128 {
  // SAFETY: x86 carryless multiply because:
  // 1. Caller guarantees PCLMULQDQ and SSE2 availability.
  // 2. `a` and `b` are initialized POLYVAL-domain field elements.
  unsafe { pclmul::clmul128_reduce(a, b) }
}

/// PCLMULQDQ 4-block aggregate helper for already domain-converted blocks.
///
/// # Safety
/// Caller must ensure PCLMULQDQ and SSE2 are available.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", any(feature = "aes-gcm", test)))]
#[target_feature(enable = "pclmulqdq,sse2")]
#[inline]
pub(super) unsafe fn x86_pclmul_aggregate_4blocks_inline(
  acc: u128,
  h_powers_rev: &[u128; 4],
  blocks: &[u128; 4],
) -> u128 {
  // SAFETY: PCLMUL aggregate because:
  // 1. Caller guarantees PCLMULQDQ and SSE2 availability.
  // 2. `h_powers_rev` and `blocks` are initialized fixed-width inputs.
  unsafe { pclmul::aggregate_4blocks(acc, h_powers_rev, blocks) }
}

/// 4-block VPCLMULQDQ aggregate helper for little-endian POLYVAL bytes.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
/// VPCLMULQDQ + PCLMULQDQ + SSE2 are available, and `block_ptr` points at
/// at least 64 initialized bytes.
/// 16-block VPCLMULQDQ aggregate helper for little-endian POLYVAL bytes.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
/// VPCLMULQDQ + PCLMULQDQ + SSE2 are available, and `block_ptr` points at
/// at least 256 initialized bytes.
/// PCLMULQDQ 4-block aggregate helper for big-endian GHASH bytes already in XMM registers.
///
/// # Safety
/// Caller must ensure PCLMULQDQ, SSE2, and SSSE3 are available.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
#[target_feature(enable = "pclmulqdq,sse2,ssse3")]
#[inline]
pub(super) unsafe fn x86_pclmul_aggregate_4blocks_be_xmm_inline(
  acc: u128,
  h_powers_rev: &[u128; 4],
  raw0: core::arch::x86_64::__m128i,
  raw1: core::arch::x86_64::__m128i,
  raw2: core::arch::x86_64::__m128i,
  raw3: core::arch::x86_64::__m128i,
) -> u128 {
  // SAFETY: direct-register PCLMUL GHASH aggregation because:
  // 1. Caller guarantees PCLMULQDQ, SSE2, and SSSE3 availability.
  // 2. `raw*` contain initialized 16-byte GHASH blocks in memory byte order.
  unsafe { pclmul::aggregate_4blocks_be_xmm(acc, h_powers_rev, raw0, raw1, raw2, raw3) }
}

/// 4-block VPCLMULQDQ aggregate helper that loads big-endian GHASH bytes directly.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
/// VPCLMULQDQ + PCLMULQDQ + SSE2 are available.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
#[inline]
pub(super) unsafe fn x86_aggregate_4blocks_be_bytes_inline(
  acc: u128,
  h_powers_rev: &[u128; 4],
  block_bytes: &[u8; 64],
) -> u128 {
  // SAFETY: direct-byte VPCLMUL aggregation because:
  // 1. Caller guarantees all required x86 target features.
  // 2. `h_powers_rev` and `block_bytes` are fixed-size initialized inputs matching the backend
  //    contract.
  unsafe { vpclmul::aggregate_4blocks_be_bytes(acc, h_powers_rev, block_bytes) }
}

/// GHASH update over the first `count` big-endian lanes of four registers, with one reduction.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ +
/// VPCLMULQDQ + PCLMULQDQ + SSE2 are available, `1 <= count <= 16`, and every
/// lane at or after `count` is zero.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
#[inline(always)]
pub(super) unsafe fn x86_aggregate_prefix_be_lanes_inline(
  acc: u128,
  h_powers_rev: &[u128; 16],
  raw: &[core::arch::x86_64::__m512i; 4],
  count: usize,
) -> u128 {
  // SAFETY: the caller guarantees the target features, the lane count, and the
  // zero lanes that `aggregate_prefix_be_lanes` requires.
  unsafe { vpclmul::aggregate_prefix_be_lanes(acc, h_powers_rev, raw, count) }
}

// aarch64: inline helper for fused paths (#[target_feature] + #[inline(always)])

/// PMULL-based 128×128 carryless multiply + Montgomery reduce, guaranteed
/// to inline.
///
/// Hot-path helper for fused `#[target_feature(enable = "aes,neon")]`
/// POLYVAL updates.
///
/// # Safety
/// Caller must ensure PMULL is available.
#[cfg(all(target_arch = "aarch64", any(feature = "aes-gcm", feature = "aes-gcm-siv")))]
#[target_feature(enable = "neon", enable = "aes")]
#[inline]
pub(super) unsafe fn aarch64_clmul128_reduce_inline(a: u128, b: u128) -> u128 {
  // SAFETY: PMULL reduction because:
  // 1. This helper is only callable from an `aes,neon` target-feature scope.
  // 2. The caller guarantees PMULL/AES availability on the current CPU.
  // 3. `a` and `b` are plain 128-bit field elements with no pointer aliasing contract.
  unsafe { pmull::clmul128_reduce_core(a, b) }
}

/// 4-block wide PMULL aggregate helper.
///
/// # Safety
/// Caller must ensure PMULL is available.
#[cfg(all(target_arch = "aarch64", any(feature = "aes-gcm", feature = "aes-gcm-siv")))]
#[target_feature(enable = "neon", enable = "aes")]
#[inline]
pub(super) unsafe fn aarch64_aggregate_4blocks_inline(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u128; 4]) -> u128 {
  // SAFETY: PMULL aggregate call because:
  // 1. Caller guarantees PMULL availability before invoking this unsafe helper.
  // 2. `h_powers_rev` and `blocks` are fixed 4-lane arrays matching the backend contract.
  unsafe { pmull::aggregate_4blocks(acc, h_powers_rev, blocks) }
}

/// 8-block wide PMULL aggregate helper for big-endian GHASH lanes already in NEON registers.
///
/// # Safety
/// Caller must ensure PMULL is available.
#[cfg(all(target_arch = "aarch64", feature = "aes-gcm"))]
#[target_feature(enable = "neon", enable = "aes")]
#[inline]
pub(super) unsafe fn aarch64_aggregate_8blocks_be_lanes_inline(
  acc: u128,
  h_powers_rev: &[u128; 8],
  blocks: &[core::arch::aarch64::uint8x16_t; 8],
) -> u128 {
  // SAFETY: PMULL aggregate call because:
  // 1. Caller guarantees PMULL availability before invoking this unsafe helper.
  // 2. `h_powers_rev` and `blocks` are fixed 8-lane initialized inputs.
  unsafe { pmull::aggregate_8blocks_be_lanes(acc, h_powers_rev, blocks) }
}

/// POWER VPMSUMD multiply + reduce helper.
///
/// # Safety
/// Caller must ensure POWER8 crypto is available.
#[cfg(all(
  target_arch = "powerpc64",
  not(feature = "portable-only"),
  any(feature = "aes-gcm", feature = "aes-gcm-siv")
))]
#[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
#[inline]
pub(super) unsafe fn ppc_clmul128_reduce_inline(a: u128, b: u128) -> u128 {
  // SAFETY: POWER8 VPMSUMD reduction because:
  // 1. This helper is only callable from a POWER8 crypto target-feature scope.
  // 2. The caller guarantees POWER8 crypto availability on the current CPU.
  // 3. `a` and `b` are plain 128-bit field elements with no pointer aliasing contract.
  unsafe { ppc_vpmsum::clmul128_reduce_core(a, b) }
}

/// 4-block wide VPMSUMD aggregate helper.
///
/// # Safety
/// Caller must ensure POWER8 crypto is available.
#[cfg(all(
  target_arch = "powerpc64",
  not(feature = "portable-only"),
  any(feature = "aes-gcm", feature = "aes-gcm-siv")
))]
#[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
#[inline]
pub(super) unsafe fn ppc_aggregate_4blocks_inline(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u128; 4]) -> u128 {
  // SAFETY: POWER8 aggregate call because:
  // 1. Caller guarantees POWER8 crypto availability before invoking this unsafe helper.
  // 2. `h_powers_rev` and `blocks` are fixed 4-lane arrays matching the backend contract.
  unsafe { ppc_vpmsum::aggregate_4blocks(acc, h_powers_rev, blocks) }
}

/// s390x VGFM multiply + reduce helper.
///
/// # Safety
/// Caller must ensure z/Vector is available.
#[cfg(all(target_arch = "s390x", not(feature = "portable-only"), feature = "aes-gcm-siv"))]
#[target_feature(enable = "vector")]
#[inline]
pub(super) unsafe fn s390x_clmul128_reduce_inline(a: u128, b: u128) -> u128 {
  // SAFETY: s390x VGFM reduction because:
  // 1. This helper is only callable from a z/Vector target-feature scope.
  // 2. The caller guarantees z/Vector availability on the current CPU.
  // 3. `a` and `b` are plain 128-bit field elements with no pointer aliasing contract.
  unsafe { s390x_vgfm::clmul128_reduce_core(a, b) }
}

/// 4-block wide s390x VGFM aggregate helper.
///
/// # Safety
/// Caller must ensure z/Vector is available.
#[cfg(all(
  target_arch = "s390x",
  not(feature = "portable-only"),
  any(feature = "aes-gcm", feature = "aes-gcm-siv")
))]
#[target_feature(enable = "vector")]
#[inline]
pub(super) unsafe fn s390x_aggregate_4blocks_inline(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u128; 4]) -> u128 {
  // SAFETY: z/Vector aggregate call because:
  // 1. Caller guarantees vector-facility availability before invoking this unsafe helper.
  // 2. `h_powers_rev` and `blocks` are fixed 4-lane arrays matching the backend contract.
  unsafe { s390x_vgfm::aggregate_4blocks(acc, h_powers_rev, blocks) }
}

#[cfg(all(target_arch = "riscv64", not(feature = "portable-only"), feature = "aes-gcm-siv"))]
/// Explicit portable carryless multiply + reduce.
///
/// Unlike `clmul128_reduce`, this never climbs into a hardware backend.
#[inline(always)]
pub(super) fn portable_clmul128_reduce_inline(a: u128, b: u128) -> u128 {
  mont_reduce(clmul128(a, b))
}

/// RISC-V Zvbc carryless multiply + reduce helper.
///
/// # Safety
/// Caller must ensure Zvbc is available.
#[cfg(all(target_arch = "riscv64", not(feature = "portable-only"), feature = "aes-gcm-siv"))]
#[target_feature(enable = "v", enable = "zvbc")]
#[inline]
pub(super) unsafe fn riscv_vector_clmul128_reduce_inline(a: u128, b: u128) -> u128 {
  // SAFETY: RISC-V vector carryless reduction because:
  // 1. This helper is only callable from a `v,zvbc` target-feature scope.
  // 2. The caller guarantees Zvbc availability on the current CPU.
  // 3. `a` and `b` are plain 128-bit field elements with no pointer aliasing contract.
  unsafe { rv_clmul::clmul128_reduce(a, b) }
}

/// RISC-V Zbc/Zbkc carryless multiply + reduce helper.
///
/// # Safety
/// Caller must ensure Zbc or Zbkc is available.
#[cfg(all(target_arch = "riscv64", not(feature = "portable-only"), feature = "aes-gcm-siv"))]
#[target_feature(enable = "zbc")]
#[inline]
pub(super) unsafe fn riscv_scalar_clmul128_reduce_inline(a: u128, b: u128) -> u128 {
  // SAFETY: RISC-V scalar carryless reduction because:
  // 1. This helper is only callable from a `zbc` target-feature scope.
  // 2. The caller guarantees Zbc/Zbkc availability on the current CPU.
  // 3. `a` and `b` are plain 128-bit field elements with no pointer aliasing contract.
  unsafe { rv_scalar_clmul::clmul128_reduce(a, b) }
}

// Combined multiply + reduce with hardware dispatch

#[inline]
fn current_caps() -> crate::platform::Caps {
  cfg_select! {
    feature = "std" => crate::platform::caps(),
    _ => crate::platform::caps_static(),
  }
}

#[inline]
pub(super) fn clmul128_reduce_portable(a: u128, b: u128) -> u128 {
  mont_reduce(clmul128(a, b))
}

/// Combined 128×128 carryless multiply + Montgomery reduce.
///
/// Calls the first carryless-multiply backend that the capabilities prove:
/// PCLMULQDQ (x86-64), PMULL (AArch64), z/Vector VGFM (IBM Z), POWER8 crypto
/// VPMSUM (POWER), then Zvbc or Zbc/Zbkc (RISC-V). Otherwise it uses the
/// portable Pornin bmul64 + Karatsuba path. Each call tests the cached
/// capabilities and calls its kernel directly; there is no stored function
/// pointer.
#[inline]
pub(super) fn clmul128_reduce(a: u128, b: u128) -> u128 {
  let _caps = current_caps();

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if _caps.has(crate::platform::caps::x86::PCLMULQDQ) {
    // SAFETY: the capability test above establishes PCLMULQDQ; SSE2 is this target's baseline.
    return unsafe { pclmul::clmul128_reduce(a, b) };
  }

  #[cfg(target_arch = "aarch64")]
  if _caps.has(crate::platform::caps::aarch64::PMULL) {
    // SAFETY: the capability test above establishes PMULL.
    return unsafe { pmull::clmul128_reduce(a, b) };
  }

  #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
  if _caps.has(crate::platform::caps::s390x::VECTOR) {
    // SAFETY: the capability test above establishes the z/Vector facility.
    return unsafe { s390x_vgfm::clmul128_reduce(a, b) };
  }

  #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
  if _caps.has(crate::platform::caps::power::POWER8_CRYPTO) {
    // SAFETY: the capability test above establishes POWER8 crypto.
    return unsafe { ppc_vpmsum::clmul128_reduce(a, b) };
  }

  #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
  {
    use crate::platform::caps::riscv;

    if _caps.has(riscv::ZVBC) {
      // SAFETY: the capability test above establishes Zvbc.
      return unsafe { rv_clmul::clmul128_reduce(a, b) };
    }
    if _caps.has(riscv::ZBC) || _caps.has(riscv::ZBKC) {
      // SAFETY: the capability test above establishes Zbc or Zbkc.
      return unsafe { rv_scalar_clmul::clmul128_reduce(a, b) };
    }
  }

  clmul128_reduce_portable(a, b)
}

/// Whether [`clmul128_reduce`] reaches its portable multiply on this RISC-V
/// host. It mirrors the RISC-V capability tests of that dispatch.
#[cfg(all(target_arch = "riscv64", feature = "aes-gcm"))]
#[inline]
pub(super) fn clmul128_reduce_is_portable() -> bool {
  #[cfg(not(feature = "portable-only"))]
  {
    use crate::platform::caps::riscv;

    let caps = current_caps();
    if caps.has(riscv::ZVBC) || caps.has(riscv::ZBC) || caps.has(riscv::ZBKC) {
      return false;
    }
  }
  true
}

/// Precompute hash key powers [H, H^2, H^3, H^4] for 4-block wide processing.
///
/// Used by both GHASH and POLYVAL to enable the schoolbook-then-reduce
/// pattern: 4 parallel multiplies, 1 shared reduction.
#[cfg(any(
  test,
  all(
    feature = "aes-gcm-siv",
    any(
      target_arch = "aarch64",
      all(target_arch = "powerpc64", not(feature = "portable-only")),
      all(target_arch = "s390x", not(feature = "portable-only"))
    )
  )
))]
pub(super) fn precompute_powers(h: u128) -> [u128; 4] {
  let h2 = clmul128_reduce(h, h);
  let h3 = clmul128_reduce(h2, h);
  let h4 = clmul128_reduce(h3, h);
  [h, h2, h3, h4]
}

/// Number of reversed GHASH powers in the table of an x86-64 or AArch64 AES-GCM key. Linux and
/// Windows x86-64 run the 128-block kernels; the other targets use windows of at most 16 blocks.
#[cfg(all(
  feature = "aes-gcm",
  any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
  )
))]
pub(super) const GCM_POWERS: usize = if cfg!(all(
  target_arch = "x86_64",
  any(target_os = "linux", target_os = "windows")
)) {
  128
} else {
  16
};

/// `[H^N, ..., H^2, H]` in the POLYVAL domain: the GHASH powers of one x86-64 or AArch64 AES-GCM
/// key.
///
/// Every GHASH window is a suffix of this one table. Construction computes only the suffix that
/// short messages use: on x86-64, 16 powers when VPCLMULQDQ is ready and four otherwise; on
/// AArch64, eight. The first message that reaches a wider batch kernel computes the powers of
/// its window in place, and on AArch64 the pair-packed table of that kernel. A key pays for a
/// wide window only when a message uses it.
///
/// On x86-64, each suffix starts at a multiple of 64 bytes, so the alignment keeps every
/// window's vector loads within cache lines.
#[cfg(all(
  feature = "aes-gcm",
  any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
  )
))]
#[cfg_attr(target_arch = "x86_64", repr(C, align(64)))]
pub(super) struct GcmPowers {
  table: core::cell::UnsafeCell<[core::mem::MaybeUninit<u128>; GCM_POWERS]>,
  /// The 16 powers in the pair-packed form of the AArch64 assembly kernels. It is initialized
  /// when `ready` counts 16 powers.
  #[cfg(target_arch = "aarch64")]
  pair: core::cell::UnsafeCell<[core::mem::MaybeUninit<u128>; 24]>,
  /// The count of initialized powers at the end of `table`, plus [`Self::EXTENDING`] while one
  /// thread computes more. The count only grows.
  ready: core::sync::atomic::AtomicUsize,
}

#[cfg(all(
  feature = "aes-gcm",
  any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
  )
))]
// SAFETY: shared access is synchronized because:
// 1. Only the thread that sets `EXTENDING` writes, and only powers above the count and the pair
//    table that belongs to them.
// 2. A reader takes a window only after an Acquire load shows a count that covers it. That count
//    comes from construction or from a Release store that follows the writes of its powers.
// 3. No write to an initialized power follows until `clear`, which borrows the table mutably. A
//    context does not implement `Clone`, and a move needs the same exclusive access.
unsafe impl Sync for GcmPowers {}

// A panic cannot leave the table in a state that a later reader observes as broken: a count
// covers only initialized powers.
#[cfg(all(
  feature = "aes-gcm",
  any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
  )
))]
impl core::panic::RefUnwindSafe for GcmPowers {}

#[cfg(all(
  feature = "aes-gcm",
  any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
  )
))]
impl GcmPowers {
  /// Set in `ready` while one thread computes more powers. Each count is a multiple of four.
  const EXTENDING: usize = 1;

  /// Initialize `slot` for the POLYVAL-domain hash key `h`, with the window that short messages
  /// use. The table is filled in place, so no stack copy of the powers is left behind.
  #[inline]
  pub(super) fn init(slot: &mut core::mem::MaybeUninit<Self>, h: u128) -> &mut Self {
    let this = slot.as_mut_ptr();
    // SAFETY: in-place initialization because:
    // 1. `this` is the exclusively borrowed slot. `ready` is written whole, and every power that
    //    it counts is written before the slot is read as initialized. The other powers and the
    //    pair table are `MaybeUninit`.
    // 2. `end` is one past the table of at least 16 powers, so each branch writes inside it.
    // 3. The capability test establishes the vector kernel's features.
    unsafe {
      let end = (&raw mut (*this).table).cast::<u128>().add(GCM_POWERS);
      let ready = cfg_select! {
        target_arch = "x86_64" => {{
          if current_caps().has(crate::platform::caps::x86::VPCLMUL_READY) {
            vpclmul::powers_rev_16(h, end);
            16
          } else {
            let h2 = clmul128_reduce(h, h);
            end
              .sub(4)
              .cast::<[u128; 4]>()
              .write([clmul128_reduce(h2, h2), clmul128_reduce(h2, h), h2, h]);
            4
          }
        }}
        _ => {{
          precompute_powers_rev::<8>(h, &mut *end.sub(8).cast());
          8
        }}
      };
      (&raw mut (*this).ready).write(core::sync::atomic::AtomicUsize::new(ready));
      slot.assume_init_mut()
    }
  }

  /// One past the last power, `H`.
  #[inline]
  fn end(&self) -> *mut u128 {
    // SAFETY: the offset is the table's own length.
    unsafe { self.table.get().cast::<u128>().add(GCM_POWERS) }
  }

  /// `[H^K, ..., H]`, a suffix window that construction computed. x86-64 computes four powers
  /// on every CPU and 16 when VPCLMULQDQ is ready. AArch64 computes eight.
  #[inline]
  pub(super) fn window<const K: usize>(&self) -> &[u128; K] {
    const { assert!(K == 4 || K == if cfg!(target_arch = "x86_64") { 16 } else { 8 }) };
    // The count never falls below its construction value, which any ordering reads.
    #[cfg(target_arch = "x86_64")]
    assert!(K == 4 || self.ready.load(core::sync::atomic::Ordering::Relaxed) >= K);
    // SAFETY: construction initialized the last `K` powers, and nothing writes them before
    // `clear`.
    unsafe { &*self.end().sub(K).cast() }
  }

  /// `[H^K, ..., H]` for a batch kernel's window. The first call that needs more powers computes
  /// them. Returns `None` while another thread computes powers, and on an x86-64 CPU without
  /// VPCLMULQDQ; the caller then takes a narrower window.
  #[cfg(not(all(target_arch = "x86_64", not(any(target_os = "linux", target_os = "windows")))))]
  #[inline]
  pub(super) fn batch_window<const K: usize>(&self) -> Option<&[u128; K]> {
    const { assert!(K > 8 && K <= GCM_POWERS && K.is_power_of_two()) };
    // `EXTENDING` adds one to an even count, so it never turns a count below `K` into `K`.
    if self.ready.load(core::sync::atomic::Ordering::Acquire) < K && !self.extend(K) {
      return None;
    }
    // SAFETY: the count covers the last `K` powers: this thread observed it with an Acquire
    // load, here or in `extend`, or stored it in `extend`. Nothing writes them before `clear`.
    Some(unsafe { &*self.end().sub(K).cast() })
  }

  /// The 16-power window and its pair-packed table, for the AArch64 assembly kernels. See
  /// [`Self::batch_window`].
  #[cfg(target_arch = "aarch64")]
  #[inline]
  pub(super) fn batch_tables(&self) -> Option<(&[u128; 16], &[u128; 24])> {
    let powers = self.batch_window::<16>()?;
    // SAFETY: the count of 16 covers the pair table, which `extend` wrote before the count.
    Some((powers, unsafe { &*self.pair.get().cast() }))
  }

  /// Compute the powers up to `H^want` unless another thread is computing powers. Returns
  /// whether the table now holds them.
  #[cfg(not(all(target_arch = "x86_64", not(any(target_os = "linux", target_os = "windows")))))]
  #[cold]
  #[inline(never)]
  fn extend(&self, want: usize) -> bool {
    use core::sync::atomic::Ordering;

    let ready = self.ready.load(Ordering::Acquire);
    // Another thread can publish the powers after the caller's load. The count must not shrink.
    if ready >= want {
      return true;
    }
    // On x86-64, a table that the scalar multiply built has no vector kernel to grow it.
    if cfg!(target_arch = "x86_64") && ready < 16
      || ready & Self::EXTENDING != 0
      || self
        .ready
        .compare_exchange(ready, ready | Self::EXTENDING, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
      return false;
    }
    // SAFETY: elected in-place extension because:
    // 1. Only the thread that sets `EXTENDING` reaches these writes, and the flag stays set
    //    until the store below, so no other thread writes the table.
    // 2. The Acquire exchange observed the last `ready` powers as initialized, and `ready` is
    //    below `want`. The writes cover only the `want - ready` powers before them and the pair
    //    table, which no reader takes before the store below. The reads cover initialized powers.
    // 3. On x86-64, a count of 16 or more shows that construction established the kernel's
    //    features.
    unsafe {
      let end = self.end();
      cfg_select! {
        target_arch = "x86_64" => {
          vpclmul::extend_powers_rev(end, ready, want);
        }
        _ => {
          // `H^e = H^(e-8)·H^8`: eight independent products.
          let h8 = end.sub(8).read();
          for exponent in ready.strict_add(1)..=want {
            end
              .sub(exponent)
              .write(clmul128_reduce(end.sub(exponent.strict_sub(8)).read(), h8));
          }
          precompute_powers_16_pair(&*end.sub(16).cast(), &mut *self.pair.get());
        }
      }
    }
    self.ready.store(want, Ordering::Release);
    true
  }

  /// Clear the secret-derived powers.
  #[inline]
  pub(super) fn clear(&mut self) {
    let ready = *self.ready.get_mut();
    // The exclusive borrow shows that no thread is extending the table, so the count is exact.
    // The flag stays set only when an extension did not complete: clear every power then.
    let written = if ready & Self::EXTENDING == 0 {
      ready
    } else {
      GCM_POWERS
    };
    let powers = &mut self.table.get_mut()[GCM_POWERS.strict_sub(written)..];
    // SAFETY: the bytes of the exclusively borrowed powers, which need not be initialized.
    crate::traits::ct::zeroize_uninit(unsafe {
      core::slice::from_raw_parts_mut(powers.as_mut_ptr().cast(), core::mem::size_of_val(powers))
    });
    #[cfg(target_arch = "aarch64")]
    if written == GCM_POWERS {
      let pair = self.pair.get_mut();
      // SAFETY: as for the powers.
      crate::traits::ct::zeroize_uninit(unsafe {
        core::slice::from_raw_parts_mut(pair.as_mut_ptr().cast(), core::mem::size_of_val(pair))
      });
    }
  }
}

/// Write the hash key powers `[H^N, ..., H^2, H]` to `table`, and return it initialized.
///
/// AArch64 with PMULL fills eight powers with a balanced chain of inline products. The other
/// tables use eight independent chains: H through H^8 are serial, and every later power is
/// `H^(e-8)·H^8`. Both recurrences produce the same Montgomery-domain powers. The table is
/// filled in place, so no stack copy of the powers is left behind.
#[cfg(all(feature = "aes-gcm", not(all(target_arch = "x86_64", target_feature = "sse2"))))]
pub(super) fn precompute_powers_rev<const N: usize>(
  h: u128,
  table: &mut [core::mem::MaybeUninit<u128>; N],
) -> &mut [u128; N] {
  // The exponent `e` is at index `N - e`.
  let fill = |table: &mut [core::mem::MaybeUninit<u128>; N]| {
    #[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")))]
    if let Ok(table) = <&mut [_; 8]>::try_from(table.as_mut_slice())
      && current_caps().has(crate::platform::caps::aarch64::PMULL)
    {
      // SAFETY: the capability test establishes PMULL and AArch64's NEON baseline.
      unsafe { pmull::powers_rev_8(h, table) };
      return;
    }
    for exponent in 1..=N {
      // SAFETY: each operand has a lower exponent, which an earlier iteration wrote.
      let power = unsafe {
        match exponent {
          1 => h,
          2..=8 => clmul128_reduce(table[N.strict_sub(exponent).strict_add(1)].assume_init(), h),
          _ => clmul128_reduce(
            table[N.strict_sub(exponent).strict_add(8)].assume_init(),
            table[N.strict_sub(8)].assume_init(),
          ),
        }
      };
      table[N.strict_sub(exponent)].write(power);
    }
  };
  fill(table);
  // SAFETY: `fill` wrote every power, and `MaybeUninit<u128>` has the layout of `u128`.
  unsafe { &mut *core::ptr::from_mut(table).cast() }
}

/// Pack eight pairs of GHASH powers as 16 interleaved low/high words followed
/// by eight paired middle words. Each middle half is `lo64 ^ hi64`. Writes every word of `table`.
#[cfg(all(
  feature = "aes-gcm",
  target_arch = "aarch64",
  any(target_os = "macos", target_os = "linux")
))]
pub(super) fn precompute_powers_16_pair<'table>(
  h_powers_rev_16: &[u128; 16],
  table: &'table mut [core::mem::MaybeUninit<u128>; 24],
) -> &'table mut [u128; 24] {
  let (halves, mids) = table.split_at_mut(16);
  for ((pair, halves), mid) in h_powers_rev_16
    .as_chunks::<2>()
    .0
    .iter()
    .zip(halves.as_chunks_mut::<2>().0.iter_mut())
    .zip(mids.iter_mut())
  {
    let (lo0, hi0) = split_u128_le(pair[0]);
    let (lo1, hi1) = split_u128_le(pair[1]);
    halves[0].write((lo0 as u128) | ((lo1 as u128) << 64));
    halves[1].write((hi0 as u128) | ((hi1 as u128) << 64));
    mid.write(((lo0 ^ hi0) as u128) | (((lo1 ^ hi1) as u128) << 64));
  }
  // SAFETY: the eight iterations wrote two halves and one middle word each, which is every
  // word, and `MaybeUninit<u128>` has the layout of `u128`.
  unsafe { &mut *core::ptr::from_mut(table).cast() }
}

/// Process 4 blocks through the hash accumulator in one shot.
///
/// Computes: (acc ^ b0) * H^4 ^ b1 * H^3 ^ b2 * H^2 ^ b3 * H
///
/// Dispatches to a target carryless-multiply aggregate when available,
/// otherwise falls back to 4 sequential `clmul128_reduce` calls.
#[cfg(any(feature = "aes-gcm", test))]
pub(super) fn accumulate_4blocks(
  acc: u128,
  h: u128,
  h_powers_rev: &[u128; 4], // [H^4, H^3, H^2, H]
  blocks: &[u128; 4],
) -> u128 {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    if crate::platform::caps().has(crate::platform::caps::x86::VPCLMUL_READY) {
      // SAFETY: VPCLMULQDQ + AVX-512 availability verified via CPUID.
      return unsafe { vpclmul::aggregate_4blocks(acc, h_powers_rev, blocks) };
    }
    if crate::platform::caps().has(crate::platform::caps::x86::PCLMULQDQ) {
      // SAFETY: PCLMULQDQ availability verified via CPUID; x86_64 guarantees SSE2.
      return unsafe { x86_pclmul_aggregate_4blocks_inline(acc, h_powers_rev, blocks) };
    }
  }

  #[cfg(target_arch = "aarch64")]
  {
    if crate::platform::caps().has(crate::platform::caps::aarch64::PMULL) {
      // SAFETY: PMULL aggregate call because:
      // 1. Runtime caps confirmed PMULL support before entering the target-feature helper.
      // 2. `h_powers_rev` and `blocks` are fixed 4-lane arrays, matching the helper contract.
      return unsafe { aarch64_aggregate_4blocks_inline(acc, h_powers_rev, blocks) };
    }
  }

  #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
  {
    if crate::platform::caps().has(crate::platform::caps::power::POWER8_CRYPTO) {
      // SAFETY: POWER8 crypto aggregate call because:
      // 1. Runtime caps confirmed POWER8_CRYPTO support before entering the target-feature helper.
      // 2. `h_powers_rev` and `blocks` are fixed 4-lane arrays, matching the helper contract.
      return unsafe { ppc_aggregate_4blocks_inline(acc, h_powers_rev, blocks) };
    }
  }

  #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
  {
    if crate::platform::caps().has(crate::platform::caps::s390x::VECTOR) {
      // SAFETY: z/Vector aggregate call because:
      // 1. Runtime caps confirmed vector-facility support before entering the target-feature helper.
      // 2. `h_powers_rev` and `blocks` are fixed 4-lane arrays, matching the helper contract.
      return unsafe { s390x_aggregate_4blocks_inline(acc, h_powers_rev, blocks) };
    }
  }

  #[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(target_arch = "powerpc64", not(feature = "portable-only")),
    all(target_arch = "s390x", not(feature = "portable-only"))
  )))]
  let _ = h_powers_rev;

  // Sequential fallback: equivalent to 4 individual block updates.
  let mut a = acc ^ blocks[0];
  a = clmul128_reduce(a, h);
  a ^= blocks[1];
  a = clmul128_reduce(a, h);
  a ^= blocks[2];
  a = clmul128_reduce(a, h);
  a ^= blocks[3];
  clmul128_reduce(a, h)
}

/// Messages whose AAD or plaintext reaches this many bytes use 16-block POLYVAL windows; shorter
/// ones use 4-block windows, which need three H powers instead of fifteen.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
const X86_GCMSIV_WIDE_POLYVAL_BYTES: usize = 1024;

/// Absorb `data` into a GCM-SIV POLYVAL accumulator: 16-block VPCLMUL windows when
/// `h_powers_rev_16` is given, then 4-block windows, then single blocks. A final partial block is
/// zero-padded as RFC 8452 requires.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ + PCLMULQDQ +
/// SSE2, and must supply `h_powers_rev` whenever `data` holds 64 bytes or more.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
#[inline]
unsafe fn x86_absorb_padded(
  mut acc: u128,
  h: u128,
  h_powers_rev: &[u128; 4],
  h_powers_rev_16: Option<&[u128; 16]>,
  data: &[u8],
) -> u128 {
  // SAFETY: POLYVAL absorption because:
  // 1. The caller guarantees every target feature of the window and multiply helpers.
  // 2. Each window helper reads 256 or 64 bytes at `data[offset..]`, which the loop bounds
  //    establish before the call.
  unsafe {
    let mut offset = 0usize;
    if let Some(h16) = h_powers_rev_16 {
      while offset.strict_add(256) <= data.len() {
        acc = vpclmul::aggregate_16blocks_le_bytes(acc, h16, data.as_ptr().add(offset));
        offset = offset.strict_add(256);
      }
    }
    while offset.strict_add(64) <= data.len() {
      acc = vpclmul::aggregate_4blocks_le_bytes(acc, h_powers_rev, data.as_ptr().add(offset));
      offset = offset.strict_add(64);
    }

    let (blocks, tail) = data[offset..].as_chunks::<16>();
    for block in blocks {
      acc = pclmul::clmul128_reduce(acc ^ u128::from_le_bytes(*block), h);
    }
    if !tail.is_empty() {
      let mut block = [0u8; 16];
      block[..tail.len()].copy_from_slice(tail);
      acc = pclmul::clmul128_reduce(acc ^ u128::from_le_bytes(block), h);
    }
    acc
  }
}

/// The RFC 8452 section 5 tag input before its encryption: POLYVAL of the padded AAD, the padded
/// message, and the length block, XORed with the nonce, with the top bit cleared. Clears the
/// authentication key and the H powers it derives.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ + PCLMULQDQ +
/// SSE2.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
#[inline]
pub(super) unsafe fn x86_gcmsiv_tag_input(
  auth_key: &mut [u8; 16],
  nonce: &[u8; 12],
  aad: &[u8],
  message: &[u8],
) -> [u8; 16] {
  let mut h = [u128::from_le_bytes(*auth_key)];
  crate::traits::ct::zeroize(auth_key);

  // The window width depends only on the public lengths. Each branch derives and clears only
  // the H powers its windows use; inputs below 64 bytes need none.
  let longest = aad.len().max(message.len());

  let total_blocks = aad
    .len()
    .div_ceil(16)
    .strict_add(message.len().div_ceil(16))
    .strict_add(1);
  if total_blocks <= 4 {
    // SAFETY: the target features above cover the power and window helpers.
    return unsafe { x86_gcmsiv_tag_input_short(&mut h, nonce, aad, message, total_blocks) };
  }

  // SAFETY: GCM-SIV POLYVAL because:
  // 1. This function's target features are exactly those of the power, window, and multiply
  //    helpers.
  // 2. Each branch supplies H^4..H^1 whenever an input reaches 64 bytes, and H^16..H^1 when it
  //    requests 16-block windows.
  let acc = unsafe {
    if longest >= X86_GCMSIV_WIDE_POLYVAL_BYTES {
      let mut powers = [0u128; 16];
      vpclmul::precompute_powers(h[0], &mut powers);
      let mut rev_16: [u128; 16] = core::array::from_fn(|i| powers[15usize.strict_sub(i)]);
      let mut rev_4 = [powers[3], powers[2], powers[1], powers[0]];
      let acc = x86_absorb_padded(0, h[0], &rev_4, Some(&rev_16), aad);
      let acc = x86_absorb_padded(acc, h[0], &rev_4, Some(&rev_16), message);
      crate::traits::ct::zeroize_words(&mut powers);
      crate::traits::ct::zeroize_words(&mut rev_16);
      crate::traits::ct::zeroize_words(&mut rev_4);
      acc
    } else if longest >= 64 {
      let mut powers = [0u128; 4];
      vpclmul::precompute_powers(h[0], &mut powers);
      let mut rev_4 = [powers[3], powers[2], powers[1], powers[0]];
      let acc = x86_absorb_padded(0, h[0], &rev_4, None, aad);
      let acc = x86_absorb_padded(acc, h[0], &rev_4, None, message);
      crate::traits::ct::zeroize_words(&mut powers);
      crate::traits::ct::zeroize_words(&mut rev_4);
      acc
    } else {
      let acc = x86_absorb_padded(0, h[0], &[0; 4], None, aad);
      x86_absorb_padded(acc, h[0], &[0; 4], None, message)
    }
  };
  let lengths = super::AeadByteLengths::from_usize(aad.len(), message.len()).to_le_bits_block();
  // SAFETY: PCLMULQDQ and SSE2 are among this function's target features.
  let mut acc = [unsafe { pclmul::clmul128_reduce(acc ^ u128::from_le_bytes(lengths), h[0]) }];

  let mut input = acc[0].to_le_bytes();
  for (byte, nonce_byte) in input.iter_mut().zip(nonce) {
    *byte ^= nonce_byte;
  }
  input[15] &= 0x7f;

  crate::traits::ct::zeroize_words(&mut h);
  crate::traits::ct::zeroize_words(&mut acc);
  input
}

/// [`x86_gcmsiv_tag_input`] for transcripts of at most four blocks: the padded AAD, the padded
/// message, and the length block, right-aligned behind zero blocks and absorbed in one 4-block
/// window. The powers H^2..H^4 depend only on H, so they are computed off the message's critical
/// path; leading zero blocks add nothing because the accumulator starts at zero. Clears `h`, the
/// powers, and the transcript copy.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ + PCLMULQDQ +
/// SSE2, and `total_blocks` must be the transcript's block count, at most four.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
#[inline]
unsafe fn x86_gcmsiv_tag_input_short(
  h: &mut [u128; 1],
  nonce: &[u8; 12],
  aad: &[u8],
  message: &[u8],
  total_blocks: usize,
) -> [u8; 16] {
  debug_assert!(total_blocks <= 4);
  let mut transcript = [0u8; 64];
  let mut offset = 4usize.strict_sub(total_blocks).strict_mul(16);
  for part in [aad, message] {
    transcript[offset..offset.strict_add(part.len())].copy_from_slice(part);
    offset = offset.strict_add(part.len().div_ceil(16).strict_mul(16));
  }
  let lengths = super::AeadByteLengths::from_usize(aad.len(), message.len()).to_le_bits_block();
  transcript[48..].copy_from_slice(&lengths);

  let mut powers = [0u128; 4];
  // SAFETY: GCM-SIV POLYVAL because:
  // 1. This function's target features are exactly those of the power and window helpers.
  // 2. `transcript` holds 64 initialized bytes, and `powers` holds H^1..H^4 before the window.
  let mut acc = unsafe {
    vpclmul::precompute_powers(h[0], &mut powers);
    let mut rev_4 = [powers[3], powers[2], powers[1], powers[0]];
    let acc = [vpclmul::aggregate_4blocks_le_bytes(0, &rev_4, transcript.as_ptr())];
    crate::traits::ct::zeroize_words(&mut rev_4);
    acc
  };

  let mut input = acc[0].to_le_bytes();
  for (byte, nonce_byte) in input.iter_mut().zip(nonce) {
    *byte ^= nonce_byte;
  }
  input[15] &= 0x7f;

  crate::traits::ct::zeroize_words(h);
  crate::traits::ct::zeroize_words(&mut acc);
  crate::traits::ct::zeroize_words(&mut powers);
  crate::traits::ct::zeroize(&mut transcript);
  input
}

/// POLYVAL accumulator state.
///
/// The hash key H is stored as-is (no domain conversion). The "dot"
/// product uses a 2-pass fold-from-bottom reduction that is structurally
/// a Montgomery reduction, but for POLYVAL's polynomial and LE
/// representation this directly produces the correct field product.
#[cfg(feature = "aes-gcm-siv")]
pub(crate) struct Polyval {
  /// Hash key H (raw field element, no conversion).
  h: u128,
  /// Running accumulator.
  acc: u128,
}

#[cfg(feature = "aes-gcm-siv")]
impl Polyval {
  /// Create a new POLYVAL instance with the given 128-bit key.
  #[inline]
  pub(crate) fn new(key: &[u8; KEY_SIZE]) -> Self {
    Self {
      h: u128::from_le_bytes(*key),
      acc: 0,
    }
  }

  /// Feed a single 16-byte block into the accumulator.
  ///
  /// Computes: acc = dot(acc XOR block, H)
  ///
  /// The "dot" product is the POLYVAL field multiplication, which is
  /// carryless polynomial multiplication followed by the fold-from-bottom
  /// Montgomery reduction. This naturally computes the correct GF(2^128)
  /// multiplication for POLYVAL's polynomial and LE bit representation.
  #[inline]
  pub(crate) fn update_block(&mut self, block: &[u8; BLOCK_SIZE]) {
    self.acc ^= u128::from_le_bytes(*block);
    self.acc = clmul128_reduce(self.acc, self.h);
  }

  /// Feed arbitrary-length data, padding the last block with zeros.
  pub(crate) fn update_padded(&mut self, data: &[u8]) {
    let (blocks, remainder) = data.as_chunks::<BLOCK_SIZE>();
    for block in blocks {
      self.update_block(block);
    }

    if !remainder.is_empty() {
      let mut block = [0u8; BLOCK_SIZE];
      block[..remainder.len()].copy_from_slice(remainder);
      self.update_block(&block);
    }
  }

  /// Finalize and return the 16-byte POLYVAL digest.
  #[inline]
  pub(crate) fn finalize(self) -> [u8; BLOCK_SIZE] {
    self.acc.to_le_bytes()
  }
}

#[cfg(feature = "aes-gcm-siv")]
impl Drop for Polyval {
  fn drop(&mut self) {
    // SAFETY: the raw pointers address initialized, aligned `u128` fields owned
    // exclusively by `self` for the duration of `drop`.
    unsafe {
      core::ptr::write_volatile(&raw mut self.acc, 0);
      core::ptr::write_volatile(&raw mut self.h, 0);
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

// Pornin's bmul64: fixed-schedule 64×64 → low-64 carryless multiplication.

/// Carryless multiply of two 64-bit values, returning the LOW 64 bits.
///
/// Uses bit-strided decomposition: each operand is split into 4 interleaved
/// streams (every 4th bit), each with 16 data bits separated by 3 zero-bit
/// "holes." Regular integer multiplication on these strides is equivalent to
/// carryless multiplication because the holes absorb the carry spillover
/// (max accumulation per group is 16, which fits in 4+1 bits, and the carry
/// only reaches position 64 at the boundary, where it wraps and is discarded).
///
/// The 4 strides are recombined via cyclic convolution, giving the correct
/// carryless product at each bit position.
///
/// Cost: 16 integer multiplies + 20 bitwise ops.
/// The Rust source has no branches, table lookups, or data-dependent memory
/// access. Integer-multiply latency and generated code remain target-specific
/// evidence questions.
#[inline]
fn bmul64(x: u64, y: u64) -> u64 {
  bmul64_strided(x, &bmul64_strides(y))
}

/// The four interleaved bit strides of a `bmul64` operand, every 4th bit from
/// bit 0, 1, 2, and 3.
#[inline(always)]
fn bmul64_strides(y: u64) -> [u64; 4] {
  [
    y & 0x1111_1111_1111_1111,
    y & 0x2222_2222_2222_2222,
    y & 0x4444_4444_4444_4444,
    y & 0x8888_8888_8888_8888,
  ]
}

/// [`bmul64`] with the second operand already split by [`bmul64_strides`].
#[inline(always)]
fn bmul64_strided(x: u64, &[y0, y1, y2, y3]: &[u64; 4]) -> u64 {
  let [x0, x1, x2, x3] = bmul64_strides(x);

  // Cyclic convolution mod x^4 + 1 in GF(2).
  let mut z0 = (x0.wrapping_mul(y0)) ^ (x1.wrapping_mul(y3)) ^ (x2.wrapping_mul(y2)) ^ (x3.wrapping_mul(y1));
  let mut z1 = (x0.wrapping_mul(y1)) ^ (x1.wrapping_mul(y0)) ^ (x2.wrapping_mul(y3)) ^ (x3.wrapping_mul(y2));
  let mut z2 = (x0.wrapping_mul(y2)) ^ (x1.wrapping_mul(y1)) ^ (x2.wrapping_mul(y0)) ^ (x3.wrapping_mul(y3));
  let mut z3 = (x0.wrapping_mul(y3)) ^ (x1.wrapping_mul(y2)) ^ (x2.wrapping_mul(y1)) ^ (x3.wrapping_mul(y0));

  // Mask to keep only the data bits (discard carry residue in holes).
  z0 &= 0x1111_1111_1111_1111;
  z1 &= 0x2222_2222_2222_2222;
  z2 &= 0x4444_4444_4444_4444;
  z3 &= 0x8888_8888_8888_8888;

  z0 | z1 | z2 | z3
}

// 128×128 → 256-bit carryless multiplication (Karatsuba)

/// Multiply two 128-bit field elements, producing a 256-bit result
/// as four u64 words [v0, v1, v2, v3] (v0 = lowest).
///
/// Uses Karatsuba decomposition: 3 sub-products × 2 (normal + bit-reversed
/// for the high halves) = 6 bmul64 calls = 96 integer multiplies.
pub(super) fn clmul128(a: u128, b: u128) -> [u64; 4] {
  let (a0, a1) = split_u128_le(a);
  let (b0, b1) = split_u128_le(b);

  // Karatsuba middle term operands.
  let a2 = a0 ^ a1;
  let b2 = b0 ^ b1;

  // Bit-reversed operands (for computing the high 64 bits of each sub-product).
  let a0r = a0.reverse_bits();
  let a1r = a1.reverse_bits();
  let a2r = a2.reverse_bits();
  let b0r = b0.reverse_bits();
  let b1r = b1.reverse_bits();
  let b2r = b2.reverse_bits();

  // Low halves of sub-products.
  let z0 = bmul64(a0, b0);
  let z1 = bmul64(a1, b1);
  let mut z2 = bmul64(a2, b2);

  // High halves via bit-reversal identity:
  // high_64(A*B) = bmul64(rev(A), rev(B)).reverse_bits() >> 1
  let mut z0h = bmul64(a0r, b0r).reverse_bits() >> 1;
  let z1h = bmul64(a1r, b1r).reverse_bits() >> 1;
  let mut z2h = bmul64(a2r, b2r).reverse_bits() >> 1;

  // Karatsuba recombination: middle = z2 ^ z0 ^ z1.
  z2 ^= z0 ^ z1;
  z2h ^= z0h ^ z1h;

  // Assemble into [v0, v1, v2, v3].
  // v0 = z0_lo
  // v1 = z0_hi ^ z2_lo   (cross of low-product high and middle-product low)
  // v2 = z1_lo ^ z2_hi   (cross of high-product low and middle-product high)
  // v3 = z1_hi
  z0h ^= z2;

  [z0, z0h, z1 ^ z2h, z1h]
}

// Montgomery reduction for POLYVAL

/// Reduce a 256-bit product to 128 bits using Montgomery reduction.
///
/// Computes: [v3:v2:v1:v0] * x^{-128} mod p(x)
///
/// Two-pass fold from the bottom:
/// 1. Fold v0 into v1/v2 using the polynomial taps (121, 126, 127, 128).
/// 2. Fold v1 into v2/v3 using the same taps.
/// 3. Result is [v2:v3] (the upper 128 bits after folding).
///
/// This works because POLYVAL's polynomial x^128 + x^127 + x^126 + x^121 + 1
/// has its non-trivial taps near x^128. Folding from the bottom, each 64-bit
/// word's contribution stays within the adjacent 2 words — no cascading
/// overflow. Exactly 2 passes suffice.
#[inline]
pub(super) fn mont_reduce(v: [u64; 4]) -> u128 {
  let (v0, mut v1, mut v2, mut v3) = (v[0], v[1], v[2], v[3]);

  // Phase 1: fold v0 into v1, v2.
  // For each bit k in v0: add v0[k] * p(x) * x^k at positions 121+k..128+k.
  // The shifts 63/62/57 correspond to 64−1/64−2/64−7 (polynomial taps 127/126/121
  // relative to x^128, offset into the next 64-bit word).
  v2 ^= v0 ^ (v0 >> 1) ^ (v0 >> 2) ^ (v0 >> 7);
  v1 ^= (v0 << 63) ^ (v0 << 62) ^ (v0 << 57);

  // Phase 2: fold v1 into v2, v3 (identical structure).
  v3 ^= v1 ^ (v1 >> 1) ^ (v1 >> 2) ^ (v1 >> 7);
  v2 ^= (v1 << 63) ^ (v1 << 62) ^ (v1 << 57);

  // Result: [v2 : v3]
  (v2 as u128) | ((v3 as u128) << 64)
}

// Portable four-block aggregation

/// `bmul64` operands of one hash-key power: the strides of its low half, its
/// high half, and their XOR (the Karatsuba middle operand), then of the bit
/// reversals of those three.
#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
type PortablePowerOperands = [[u64; 4]; 6];

/// Hash-key powers `[H^4, H^3, H^2, H]` split for the portable multiply.
///
/// [`Self::absorb`] multiplies up to four blocks by these powers and reduces
/// their sum once. Carryless products are linear, so it also sums the
/// bit-reversed high-half products before it reverses them. Each block then
/// costs two operand reversals instead of the nine of
/// [`clmul128_reduce_portable`]. The owner clears its operands on drop.
#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
pub(super) struct PortablePowers([PortablePowerOperands; 4]);

#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
impl PortablePowers {
  /// Splits the last `count` powers of `h_powers_rev` (`[H^4, H^3, H^2, H]`).
  /// [`Self::absorb`] accepts at most `count` blocks per call.
  #[inline]
  pub(super) fn new(h_powers_rev: &[u128; 4], count: usize) -> Self {
    let first = 4usize.strict_sub(count.min(4));
    let mut operands = [[[0u64; 4]; 6]; 4];
    for (slot, &power) in operands[first..].iter_mut().zip(&h_powers_rev[first..]) {
      let (b0, b1) = split_u128_le(power);
      let b0r = b0.reverse_bits();
      let b1r = b1.reverse_bits();
      *slot = [b0, b1, b0 ^ b1, b0r, b1r, b0r ^ b1r].map(bmul64_strides);
    }
    Self(operands)
  }

  /// Returns `(acc ^ blocks[0]) * H^N ^ blocks[1] * H^(N-1) ^ ... ^ blocks[N-1] * H`,
  /// the value of `N` sequential [`clmul128_reduce_portable`] updates.
  #[inline]
  pub(super) fn absorb<const N: usize>(&self, acc: u128, blocks: &[u128; N]) -> u128 {
    const { assert!(N >= 1 && N <= 4) };
    let mut sums = [0u64; 6];
    for (index, (&block, power)) in blocks.iter().zip(&self.0[4usize.strict_sub(N)..]).enumerate() {
      let x = if index == 0 { acc ^ block } else { block };
      let (a0, a1) = split_u128_le(x);
      let a0r = a0.reverse_bits();
      let a1r = a1.reverse_bits();
      let operands = [a0, a1, a0 ^ a1, a0r, a1r, a0r ^ a1r];
      for ((sum, operand), strides) in sums.iter_mut().zip(operands).zip(power) {
        *sum ^= bmul64_strided(operand, strides);
      }
    }

    // The Karatsuba recombination of `clmul128`, once for the whole sum.
    let [z0, z1, mut z2, r0, r1, r2] = sums;
    let mut z0h = r0.reverse_bits() >> 1;
    let z1h = r1.reverse_bits() >> 1;
    let mut z2h = r2.reverse_bits() >> 1;
    z2 ^= z0 ^ z1;
    z2h ^= z0h ^ z1h;
    z0h ^= z2;
    mont_reduce([z0, z0h, z1 ^ z2h, z1h])
  }
}

#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
impl Drop for PortablePowers {
  fn drop(&mut self) {
    crate::traits::ct::zeroize_words(self.0.as_flattened_mut().as_flattened_mut());
  }
}

/// The portable hash of the padded `first`, the padded `second`, and
/// `length_block` from a zero accumulator, with `h_powers_rev` holding
/// `[H^4, H^3, H^2, H]`. `BIG_ENDIAN` selects the block load: big-endian for
/// GHASH, little-endian for POLYVAL.
///
/// It equals one [`clmul128_reduce_portable`] update per block. Every four
/// blocks of the transcript share one reduction.
#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
pub(super) fn portable_transcript<const BIG_ENDIAN: bool>(
  h_powers_rev: &[u128; 4],
  first: &[u8],
  second: &[u8],
  length_block: u128,
) -> u128 {
  let blocks = first
    .len()
    .div_ceil(BLOCK)
    .strict_add(second.len().div_ceil(BLOCK))
    .strict_add(1);
  let powers = PortablePowers::new(h_powers_rev, blocks);
  let mut transcript = PortableTranscript::<BIG_ENDIAN> {
    powers: &powers,
    acc: 0,
    pending: [0; 4],
    count: 0,
  };
  transcript.absorb_padded(first);
  transcript.absorb_padded(second);
  transcript.push(length_block);
  transcript.finish()
}

#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
const BLOCK: usize = 16;

/// Up to three transcript blocks wait in `pending` until four can share one
/// reduction. AES-GCM-SIV hashes its plaintext, so the pending blocks and the
/// accumulator are cleared on drop.
#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
struct PortableTranscript<'a, const BIG_ENDIAN: bool> {
  powers: &'a PortablePowers,
  acc: u128,
  pending: [u128; 4],
  count: usize,
}

#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
impl<const BIG_ENDIAN: bool> PortableTranscript<'_, BIG_ENDIAN> {
  #[inline(always)]
  fn load(block: [u8; BLOCK]) -> u128 {
    if BIG_ENDIAN {
      u128::from_be_bytes(block)
    } else {
      u128::from_le_bytes(block)
    }
  }

  #[inline]
  fn push(&mut self, block: u128) {
    self.pending[self.count] = block;
    self.count = self.count.strict_add(1);
    if self.count == 4 {
      self.acc = self.powers.absorb(self.acc, &self.pending);
      self.count = 0;
    }
  }

  #[inline]
  fn absorb_padded(&mut self, data: &[u8]) {
    let (mut blocks, remainder) = data.as_chunks::<BLOCK>();
    while self.count != 0
      && let Some((first, rest)) = blocks.split_first()
    {
      self.push(Self::load(*first));
      blocks = rest;
    }

    let (chunks, tail) = blocks.as_chunks::<4>();
    for chunk in chunks {
      self.acc = self.powers.absorb(self.acc, &chunk.map(Self::load));
    }
    for block in tail {
      self.push(Self::load(*block));
    }

    if !remainder.is_empty() {
      let mut block = [0u8; BLOCK];
      block[..remainder.len()].copy_from_slice(remainder);
      self.push(Self::load(block));
      crate::traits::ct::zeroize(&mut block);
    }
  }

  #[inline]
  fn finish(mut self) -> u128 {
    let [b0, b1, b2, _] = self.pending;
    let acc = core::mem::take(&mut self.acc);
    match self.count {
      0 => acc,
      1 => self.powers.absorb(acc, &[b0]),
      2 => self.powers.absorb(acc, &[b0, b1]),
      _ => self.powers.absorb(acc, &[b0, b1, b2]),
    }
  }
}

#[cfg(any(
  all(test, feature = "aes-gcm"),
  all(
    target_arch = "riscv64",
    any(feature = "aes-gcm", all(feature = "aes-gcm-siv", not(feature = "portable-only")))
  )
))]
impl<const BIG_ENDIAN: bool> Drop for PortableTranscript<'_, BIG_ENDIAN> {
  fn drop(&mut self) {
    crate::traits::ct::zeroize_words_no_fence(core::slice::from_mut(&mut self.acc));
    crate::traits::ct::zeroize_words(&mut self.pending);
  }
}

/// POLYVAL under `h` of the padded `aad`, the padded `message`, and their
/// length block, four blocks per reduction.
///
/// Returns `None` below 16 transcript blocks, where computing H^2 to H^4 for
/// this per-message key costs more than the shared reductions save.
#[cfg(all(
  feature = "aes-gcm-siv",
  any(
    all(test, feature = "aes-gcm"),
    all(target_arch = "riscv64", not(feature = "portable-only"))
  )
))]
pub(super) fn polyval_portable_wide(h: u128, aad: &[u8], message: &[u8]) -> Option<u128> {
  const MIN_BLOCKS: usize = 16;

  let blocks = aad
    .len()
    .div_ceil(BLOCK)
    .strict_add(message.len().div_ceil(BLOCK))
    .strict_add(1);
  if blocks < MIN_BLOCKS {
    return None;
  }
  let h2 = clmul128_reduce_portable(h, h);
  let h3 = clmul128_reduce_portable(h2, h);
  let mut powers = [clmul128_reduce_portable(h3, h), h3, h2, h];
  let length_block = super::AeadByteLengths::from_usize(aad.len(), message.len()).to_le_bits_block();
  let acc = portable_transcript::<false>(&powers, aad, message, u128::from_le_bytes(length_block));
  crate::traits::ct::zeroize_words(&mut powers);
  Some(acc)
}

// Tests

#[cfg(test)]
mod tests {
  use super::*;

  const RFC_H: [u8; 16] = 0x2562_9347_5892_4276_1d31_f826_ba4b_757bu128.to_be_bytes();
  const RFC_X1: [u8; 16] = 0x4f4f_9566_8c83_dfb6_4017_62bb_2d01_a262u128.to_be_bytes();
  const RFC_X2: [u8; 16] = 0xd1a2_4ddd_2721_d006_bbe4_5f20_d3c9_f362u128.to_be_bytes();
  #[cfg(feature = "aes-gcm-siv")]
  const RFC_EXPECTED: [u8; 16] = 0xf7a3_b47b_8461_19fa_e5b7_866c_f5e5_b77eu128.to_be_bytes();
  const AGGREGATE_X3: [u8; 16] = 0x0100_0000_0000_0000_0000_0000_0000_000fu128.to_be_bytes();
  const AGGREGATE_X4: [u8; 16] = 0xabcd_ef01_2345_6789_abcd_ef01_2345_6789u128.to_be_bytes();

  /// RFC 8452 Appendix A: POLYVAL test vector.
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn polyval_rfc8452_appendix_a() {
    let mut pv = Polyval::new(&RFC_H);
    pv.update_block(&RFC_X1);
    pv.update_block(&RFC_X2);
    let result = pv.finalize();

    assert_eq!(result, RFC_EXPECTED, "POLYVAL mismatch");
  }

  /// POLYVAL with empty input should return zero.
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn polyval_empty() {
    let h = [0x42u8; 16];
    let pv = Polyval::new(&h);
    assert_eq!(pv.finalize(), [0u8; 16]);
  }

  /// POLYVAL with zero key should always return zero.
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn polyval_zero_key() {
    let h = [0u8; 16];
    let x = [0xffu8; 16];
    let mut pv = Polyval::new(&h);
    pv.update_block(&x);
    assert_eq!(pv.finalize(), [0u8; 16]);
  }

  /// Verify that update_padded matches manual block-by-block.
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn polyval_padded_matches_manual() {
    let data = b"Hello, World! This is test data for POLYVAL padding.";

    // Manual: split into 16-byte blocks, pad last one.
    let mut manual = Polyval::new(&RFC_H);
    let (chunks, remainder) = data.as_chunks::<BLOCK_SIZE>();
    for block in chunks {
      manual.update_block(block);
    }
    if !remainder.is_empty() {
      let mut block = [0u8; BLOCK_SIZE];
      block[..remainder.len()].copy_from_slice(remainder);
      manual.update_block(&block);
    }
    let manual_result = manual.finalize();

    // Padded API.
    let mut padded = Polyval::new(&RFC_H);
    padded.update_padded(data);
    let padded_result = padded.finalize();

    assert_eq!(manual_result, padded_result);
  }

  /// Each `PortablePowers` window must equal that many sequential portable
  /// updates, also when only the last powers are prepared. A swapped power
  /// order, a dropped accumulator, or a skipped high-half reversal fails.
  #[cfg(feature = "aes-gcm")]
  #[test]
  fn portable_powers_absorb_matches_sequential_updates() {
    let values = [
      0u128,
      1,
      u128::MAX,
      1 << 127,
      u128::from_le_bytes(RFC_X1),
      u128::from_le_bytes(RFC_X2),
      u128::from_le_bytes(AGGREGATE_X3),
      u128::from_le_bytes(AGGREGATE_X4),
    ];
    for h in [u128::from_le_bytes(RFC_H), u128::MAX, 1 << 127, 3] {
      let h2 = clmul128_reduce_portable(h, h);
      let h3 = clmul128_reduce_portable(h2, h);
      let h4 = clmul128_reduce_portable(h3, h);
      let reversed = [h4, h3, h2, h];
      for (index, &acc) in values.iter().enumerate() {
        let blocks: [u128; 4] =
          core::array::from_fn(|lane| values[index.strict_add(lane).strict_add(1).strict_rem(values.len())]);
        let sequential = |count: usize| {
          blocks[..count]
            .iter()
            .fold(acc, |a, &block| clmul128_reduce_portable(a ^ block, h))
        };
        let [b0, b1, b2, _] = blocks;
        for prepared in 1..=4 {
          let powers = PortablePowers::new(&reversed, prepared);
          assert_eq!(powers.absorb(acc, &[b0]), sequential(1));
          if prepared >= 2 {
            assert_eq!(powers.absorb(acc, &[b0, b1]), sequential(2));
          }
          if prepared >= 3 {
            assert_eq!(powers.absorb(acc, &[b0, b1, b2]), sequential(3));
          }
          if prepared == 4 {
            assert_eq!(powers.absorb(acc, &blocks), sequential(4));
          }
        }
      }
    }
  }

  /// `polyval_portable_wide` must equal streaming POLYVAL of the padded AAD,
  /// the padded message, and the length block, and must decline transcripts
  /// below its 16-block threshold.
  #[cfg(all(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[test]
  fn polyval_portable_wide_matches_streaming() {
    let input: [u8; 400] = core::array::from_fn(|i| i.to_le_bytes()[0].wrapping_mul(13).wrapping_add(7));
    let h = u128::from_le_bytes(RFC_H);
    for aad_len in [0usize, 1, 14, 16, 33, 64] {
      for message_len in [0usize, 1, 200, 223, 224, 225, 240, 255, 256, 257, 300] {
        let aad = &input[..aad_len];
        let message = &input[aad_len..aad_len.strict_add(message_len)];
        let mut streaming = Polyval::new(&RFC_H);
        streaming.update_padded(aad);
        streaming.update_padded(message);
        streaming.update_block(&super::super::AeadByteLengths::from_usize(aad_len, message_len).to_le_bits_block());
        let expected = u128::from_le_bytes(streaming.finalize());
        let blocks = aad_len.div_ceil(16).strict_add(message_len.div_ceil(16)).strict_add(1);
        let actual = polyval_portable_wide(h, aad, message);
        if blocks < 16 {
          assert_eq!(actual, None, "aad={aad_len} message={message_len}");
        } else {
          assert_eq!(actual, Some(expected), "aad={aad_len} message={message_len}");
        }
      }
    }
  }

  /// bmul64 spot checks.
  #[test]
  fn bmul64_basic() {
    // 1 * x = x
    assert_eq!(bmul64(1, 0x42), 0x42);
    assert_eq!(bmul64(0x42, 1), 0x42);
    // 0 * x = 0
    assert_eq!(bmul64(0, 0xDEAD_BEEF), 0);
    // (x^7+...+1)^2 low bits: x^14+x^12+...+x^2+1 = 0x5555
    assert_eq!(bmul64(0xFF, 0xFF), 0x5555);
    // Commutativity
    assert_eq!(bmul64(0x1234, 0x5678), bmul64(0x5678, 0x1234));
  }

  /// Verify clmul128 produces correct 256-bit product for simple inputs.
  #[test]
  fn clmul128_identity() {
    // 1 * 1 = 1
    let v = clmul128(1, 1);
    assert_eq!(v, [1, 0, 0, 0]);

    // x * x = x^2 (= 4 in LE bit representation)
    let v = clmul128(2, 2);
    assert_eq!(v, [4, 0, 0, 0]);

    // (x^64) * (x^64) = x^128 → hi word
    let x64 = 1u128 << 64;
    let v = clmul128(x64, x64);
    assert_eq!(v, [0, 0, 1, 0]); // bit 128 = v2[0]
  }

  /// clmul128(1, x) should produce [x_lo, x_hi, 0, 0].
  #[test]
  fn clmul128_by_one() {
    let val: u128 = 0x7b75_4bba_26f8_311d_7642_9258_4793_6225;
    let v = clmul128(1, val);
    let (val_lo, val_hi) = split_u128_le(val);
    assert_eq!(v[0], val_lo, "v0 should be val_lo");
    assert_eq!(v[1], val_hi, "v1 should be val_hi");
    assert_eq!(v[2], 0, "v2 should be 0");
    assert_eq!(v[3], 0, "v3 should be 0");
  }

  /// mont_reduce of POLY (= x^128 mod p) treated as a 256-bit value
  /// in the low half gives x^128 * x^{-128} = 1.
  #[test]
  fn mont_reduce_of_poly() {
    /// POLYVAL reduction polynomial without x^128: x^127 + x^126 + x^121 + 1.
    const POLY: u128 = (1u128 << 127) | (1u128 << 126) | (1u128 << 121) | 1;
    let (poly_lo, poly_hi) = split_u128_le(POLY);
    let v = [poly_lo, poly_hi, 0u64, 0u64];
    let result = mont_reduce(v);
    assert_eq!(result, 1, "mont_reduce(POLY) should be 1");
  }

  /// Verify precompute_powers produces correct powers of H.
  #[test]
  fn precompute_powers_correct() {
    let h = u128::from_le_bytes(RFC_H);
    let powers = precompute_powers(h);
    assert_eq!(powers[0], h, "powers[0] should be H");
    assert_eq!(powers[1], clmul128_reduce(h, h), "powers[1] should be H^2");
    assert_eq!(powers[2], clmul128_reduce(powers[1], h), "powers[2] should be H^3");
    assert_eq!(powers[3], clmul128_reduce(powers[2], h), "powers[3] should be H^4");
  }

  /// Each reversed power table equals a serial power chain built with the portable multiply:
  /// the eight-chain recurrence at each table length, and the AArch64 balanced chain at eight.
  #[cfg(all(feature = "aes-gcm", not(all(target_arch = "x86_64", target_feature = "sse2"))))]
  #[test]
  fn precompute_powers_rev_matches_portable_serial_chain() {
    use core::mem::MaybeUninit;

    for h in [
      0,
      u128::from_le_bytes(RFC_H),
      1,
      u128::MAX,
      0x8000_0000_0000_0000_0000_0000_0000_0001,
      0x1287_3d5b_fedc_ba09_7654_3210_f0e1_d2c3,
    ] {
      let mut expected = [0u128; 128];
      let mut power = h;
      for slot in expected.iter_mut().rev() {
        *slot = power;
        power = clmul128_reduce_portable(power, h);
      }
      assert_eq!(
        precompute_powers_rev(h, &mut [MaybeUninit::uninit(); 128])[..],
        expected[..],
        "H = {h:#x}"
      );
      assert_eq!(
        precompute_powers_rev(h, &mut [MaybeUninit::uninit(); 16])[..],
        expected[112..],
        "H = {h:#x}"
      );
      assert_eq!(
        precompute_powers_rev(h, &mut [MaybeUninit::uninit(); 8])[..],
        expected[120..],
        "H = {h:#x}"
      );
    }
  }

  /// `[H^128, ..., H]` from a serial power chain built with the portable multiply.
  #[cfg(all(
    feature = "aes-gcm",
    any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
    )
  ))]
  fn portable_powers_rev(h: u128) -> [u128; 128] {
    let mut powers = [0u128; 128];
    let mut power = h;
    for slot in powers.iter_mut().rev() {
      *slot = power;
      power = clmul128_reduce_portable(power, h);
    }
    powers
  }

  /// Whether a new key's table can compute batch windows: always on AArch64, and on x86-64
  /// with VPCLMULQDQ.
  #[cfg(all(
    feature = "aes-gcm",
    any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
    )
  ))]
  fn power_table_extends() -> bool {
    cfg_select! {
      target_arch = "x86_64" => current_caps().has(crate::platform::caps::x86::VPCLMUL_READY),
      _ => true,
    }
  }

  /// Each window of a key's power table equals the portable serial chain: the windows from
  /// construction, a batch window that is the table's first extension, and one that follows a
  /// narrower window. A window taken before an extension does not change.
  #[cfg(all(
    feature = "aes-gcm",
    any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
    )
  ))]
  #[test]
  fn power_table_windows_match_portable_serial_chain() {
    #[cfg(target_arch = "x86_64")]
    let extends = power_table_extends();
    for h in [
      0,
      1,
      u128::MAX,
      u128::from_le_bytes(RFC_H),
      0x1287_3d5b_fedc_ba09_7654_3210_f0e1_d2c3,
    ] {
      let expected = portable_powers_rev(h);
      let mut slot = core::mem::MaybeUninit::uninit();
      let table = &*GcmPowers::init(&mut slot, h);
      let short = table.window::<4>();
      assert_eq!(short[..], expected[124..], "H = {h:#x}");
      #[cfg(target_arch = "x86_64")]
      if extends {
        assert_eq!(table.window::<16>()[..], expected[112..], "H = {h:#x}");
      }
      #[cfg(target_arch = "aarch64")]
      {
        assert_eq!(table.window::<8>()[..], expected[120..], "H = {h:#x}");
        assert_eq!(
          table.batch_window::<16>().map(|window| &window[..]),
          Some(&expected[112..])
        );
      }
      #[cfg(all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows")))]
      {
        let first = table.batch_window::<32>();
        assert_eq!(first.map(|window| &window[..]), extends.then_some(&expected[96..]));
        assert_eq!(
          table.batch_window::<64>().map(|window| &window[..]),
          extends.then_some(&expected[64..])
        );
        assert_eq!(
          table.batch_window::<128>().map(|window| &window[..]),
          extends.then_some(&expected[..])
        );
        assert_eq!(
          table.batch_window::<32>().map(|window| &window[..]),
          extends.then_some(&expected[96..])
        );
        assert_eq!(first.map(|window| &window[..]), extends.then_some(&expected[96..]));
        let mut slot = core::mem::MaybeUninit::uninit();
        assert_eq!(
          GcmPowers::init(&mut slot, h)
            .batch_window::<128>()
            .map(|window| &window[..]),
          extends.then_some(&expected[..])
        );
      }
      assert_eq!(short[..], expected[124..]);
    }
  }

  /// Threads that take batch windows of one new table at the same time get the portable serial
  /// chain or no window, and the table then gives its widest window.
  #[cfg(all(
    feature = "std",
    feature = "aes-gcm",
    any(
      all(
        target_arch = "x86_64",
        target_feature = "sse2",
        any(target_os = "linux", target_os = "windows")
      ),
      all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
    )
  ))]
  #[test]
  fn power_table_extends_under_contention() {
    use core::sync::atomic::{AtomicBool, Ordering};

    if !power_table_extends() {
      return;
    }
    let h = u128::from_le_bytes(RFC_H);
    let expected = portable_powers_rev(h);
    for _ in 0..if cfg!(miri) { 4 } else { 512 } {
      let mut slot = core::mem::MaybeUninit::uninit();
      let table = &*GcmPowers::init(&mut slot, h);
      let start = AtomicBool::new(false);
      std::thread::scope(|scope| {
        for thread in 0..4usize {
          let (start, expected) = (&start, &expected);
          scope.spawn(move || {
            while !start.load(Ordering::Acquire) {
              core::hint::spin_loop();
            }
            let window = cfg_select! {
              target_arch = "x86_64" => match thread {
                0 => table.batch_window::<32>().map(|window| &window[..]),
                1 => table.batch_window::<64>().map(|window| &window[..]),
                _ => table.batch_window::<128>().map(|window| &window[..]),
              },
              _ => {{
                let _ = thread;
                table.batch_window::<16>().map(|window| &window[..])
              }}
            };
            if let Some(window) = window {
              assert_eq!(window, &expected[128usize.strict_sub(window.len())..]);
            }
          });
        }
        start.store(true, Ordering::Release);
      });
      assert_eq!(
        table.batch_window::<{ GCM_POWERS }>().map(|window| &window[..]),
        Some(&expected[128usize.strict_sub(GCM_POWERS)..])
      );
    }
  }

  /// `clear` zeroes each power that construction and an extension wrote, and the AArch64
  /// pair-packed table.
  #[cfg(all(
    feature = "aes-gcm",
    any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
    )
  ))]
  #[test]
  fn power_table_clear_zeroes_every_written_power() {
    for extend in [false, true] {
      let mut slot = core::mem::MaybeUninit::uninit();
      let table = GcmPowers::init(&mut slot, u128::from_le_bytes(RFC_H));
      #[cfg(not(all(target_arch = "x86_64", not(any(target_os = "linux", target_os = "windows")))))]
      let extended = extend && table.batch_window::<{ GCM_POWERS }>().is_some();
      #[cfg(all(target_arch = "x86_64", not(any(target_os = "linux", target_os = "windows"))))]
      let extended = false;
      let written = if extended {
        GCM_POWERS
      } else if cfg!(target_arch = "aarch64") {
        8
      } else if power_table_extends() {
        16
      } else {
        4
      };
      assert_eq!(*table.ready.get_mut(), written, "extend = {extend}");
      table.clear();
      // SAFETY: construction and the extension initialized the last `written` powers, and
      // `clear` wrote zero to each of them.
      let powers = unsafe { core::slice::from_raw_parts(table.end().sub(written), written) };
      assert!(powers.iter().all(|&power| power == 0), "extend = {extend}");
      #[cfg(target_arch = "aarch64")]
      if extended {
        // SAFETY: the extension initialized the pair-packed table, and `clear` wrote zero to it.
        let pair = unsafe { &*table.pair.get().cast::<[u128; 24]>() };
        assert_eq!(pair, &[0; 24]);
      }
    }
  }

  /// The AES-GCM-SIV four-lane power kernel equals the portable serial chain.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
  #[test]
  fn x86_gcmsiv_power_kernel_matches_portable_serial_chain() {
    if !current_caps().has(crate::platform::caps::x86::VPCLMUL_READY) {
      return;
    }
    for h in [
      0,
      1,
      u128::MAX,
      u128::from_le_bytes(RFC_H),
      0x1287_3d5b_fedc_ba09_7654_3210_f0e1_d2c3,
    ] {
      let mut expected = [0u128; 16];
      expected[0] = h;
      for i in 1..16 {
        expected[i] = clmul128_reduce_portable(expected[i - 1], h);
      }
      let mut wide = [0u128; 16];
      let mut short = [0u128; 4];
      // SAFETY: the capability check establishes every feature of the four-lane kernel.
      unsafe {
        vpclmul::precompute_powers(h, &mut wide);
        vpclmul::precompute_powers(h, &mut short);
      }
      assert_eq!(wide, expected, "four-lane kernel for H = {h:#x}");
      assert_eq!(short[..], expected[..4]);
    }
  }

  /// Verify accumulate_4blocks matches sequential block-by-block processing.
  #[test]
  fn accumulate_4blocks_matches_sequential() {
    let h = u128::from_le_bytes(RFC_H);
    let powers = precompute_powers(h);
    let h_powers_rev = [powers[3], powers[2], powers[1], powers[0]];

    let blocks = [
      u128::from_le_bytes(RFC_X1),
      u128::from_le_bytes(RFC_X2),
      u128::from_le_bytes(AGGREGATE_X3),
      u128::from_le_bytes(AGGREGATE_X4),
    ];
    let acc = 0x42u128;

    // Sequential: 4 individual updates.
    let mut seq = acc ^ blocks[0];
    seq = clmul128_reduce(seq, h);
    seq ^= blocks[1];
    seq = clmul128_reduce(seq, h);
    seq ^= blocks[2];
    seq = clmul128_reduce(seq, h);
    seq ^= blocks[3];
    seq = clmul128_reduce(seq, h);

    // Wide: one accumulate_4blocks call.
    let wide = accumulate_4blocks(acc, h, &h_powers_rev, &blocks);

    assert_eq!(wide, seq, "4-block aggregate must match sequential processing");
  }

  /// Verify the x86 GCM-SIV absorb matches serial POLYVAL over window and tail boundaries,
  /// with and without 16-block windows.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
  #[test]
  fn x86_absorb_padded_matches_sequential_boundaries() {
    if !crate::platform::caps().has(crate::platform::caps::x86::VPCLMUL_READY) {
      return;
    }
    let h = u128::from_le_bytes(RFC_H);
    let mut powers = [h; 16];
    for i in 1..16 {
      powers[i] = clmul128_reduce(powers[i - 1], h);
    }
    let h_powers_rev = [powers[3], powers[2], powers[1], powers[0]];
    let h_powers_rev_16 = core::array::from_fn(|i| powers[15usize.strict_sub(i)]);
    let acc = 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00u128;
    let lengths = [
      0usize, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 319, 320, 321,
    ];

    for len in lengths {
      let mut data = [0u8; 321];
      let mut i = 0usize;
      while i < len {
        data[i] = i.to_le_bytes()[0].wrapping_mul(37).wrapping_add(19);
        i = i.strict_add(1);
      }

      let mut expected = acc;
      let mut offset = 0usize;
      while offset.strict_add(16) <= len {
        let mut block = [0u8; 16];
        block.copy_from_slice(&data[offset..offset.strict_add(16)]);
        expected ^= u128::from_le_bytes(block);
        expected = clmul128_reduce(expected, h);
        offset = offset.strict_add(16);
      }
      if offset < len {
        let mut block = [0u8; 16];
        block[..len.strict_sub(offset)].copy_from_slice(&data[offset..len]);
        expected ^= u128::from_le_bytes(block);
        expected = clmul128_reduce(expected, h);
      }

      for window_16 in [Some(&h_powers_rev_16), None] {
        // SAFETY: the capability check above established AVX-512 and VPCLMULQDQ, and both power
        // tables are supplied.
        let wide = unsafe { x86_absorb_padded(acc, h, &h_powers_rev, window_16, &data[..len]) };
        assert_eq!(
          wide,
          expected,
          "x86 absorb mismatch at len {len}, 16-block windows {}",
          window_16.is_some()
        );
      }
    }
  }

  /// accumulate_4blocks with zero accumulator and zero blocks must produce zero.
  #[test]
  fn accumulate_4blocks_zeros() {
    let h = 0x42u128;
    let powers = precompute_powers(h);
    let h_powers_rev = [powers[3], powers[2], powers[1], powers[0]];
    let blocks = [0u128; 4];
    let result = accumulate_4blocks(0, h, &h_powers_rev, &blocks);
    assert_eq!(result, 0);
  }
}

#[cfg(all(test, not(miri), feature = "portable-only", feature = "aes-gcm-siv"))]
mod binsec {
  use super::*;
  use crate::binsec::*;

  fn polyval_reduce_portable(a: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
    clmul128_reduce_portable(u128::from_le_bytes(*a), u128::from_le_bytes(*b)).to_le_bytes()
  }

  #[unsafe(no_mangle)]
  #[inline(never)]
  pub(super) extern "C" fn ct_binsec_polyval_reduce_portable() -> ! {
    // SAFETY: These pointers reference fixed harness globals with static storage.
    let a = unsafe { array_from_global(&raw const CT_BINSEC_KEY_16) };
    // SAFETY: These pointers reference fixed harness globals with static storage.
    let b = unsafe { array_from_global(&raw const CT_BINSEC_TAG_16) };
    let out = polyval_reduce_portable(&a, &b);
    let mut acc = 0u8;
    for byte in out {
      acc ^= byte;
    }
    ct_binsec_done(acc)
  }
}
