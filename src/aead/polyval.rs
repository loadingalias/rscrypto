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

/// The middle terms `x^127 + x^126 + x^121` of POLYVAL's polynomial, divided by `x^64`.
#[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "sse2")))]
const TAPS: u64 = 0xc200_0000_0000_0000;

// x86_64 PCLMULQDQ backend

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod pclmul {
  use core::arch::x86_64::*;

  use crate::backend::{from_m128, m128};

  /// Add the product of `a` and `b` to the sum `low + middle·x^64 + high·x^128`.
  ///
  /// # Safety
  /// The CPU must support PCLMULQDQ.
  #[target_feature(enable = "pclmulqdq,sse2")]
  #[inline]
  fn add_product([low, middle, high]: [__m128i; 3], a: __m128i, b: __m128i) -> [__m128i; 3] {
    let cross = _mm_xor_si128(_mm_clmulepi64_si128::<0x10>(a, b), _mm_clmulepi64_si128::<0x01>(a, b));
    [
      _mm_xor_si128(low, _mm_clmulepi64_si128::<0x00>(a, b)),
      _mm_xor_si128(middle, cross),
      _mm_xor_si128(high, _mm_clmulepi64_si128::<0x11>(a, b)),
    ]
  }

  /// The Montgomery reduction of `low + middle·x^64 + high·x^128`: its quotient by `x^128` modulo
  /// POLYVAL's polynomial `P = x^128 + x^127 + x^126 + x^121 + 1`.
  ///
  /// Each `fold` divides by `x^64`. Its input plus `P` times the low word of the input has a zero
  /// low word. So the quotient is the input with its words exchanged, plus the low word times
  /// [`TAPS`](super::TAPS).
  ///
  /// # Safety
  /// The CPU must support PCLMULQDQ.
  #[target_feature(enable = "pclmulqdq,sse2")]
  #[inline]
  fn reduce([low, middle, high]: [__m128i; 3]) -> __m128i {
    let taps = _mm_cvtsi64_si128(super::TAPS.cast_signed());
    let fold = |x| _mm_xor_si128(_mm_shuffle_epi32::<0x4e>(x), _mm_clmulepi64_si128::<0x00>(x, taps));
    _mm_xor_si128(high, fold(_mm_xor_si128(middle, fold(low))))
  }

  /// The POLYVAL field product of `a` and `b`.
  ///
  /// # Safety
  /// The CPU must support PCLMULQDQ.
  #[target_feature(enable = "pclmulqdq,sse2")]
  #[inline]
  pub(super) fn mul(a: __m128i, b: __m128i) -> __m128i {
    reduce(add_product([_mm_setzero_si128(); 3], a, b))
  }

  /// [`mul`] on integers.
  ///
  /// # Safety
  /// The CPU must support PCLMULQDQ.
  #[target_feature(enable = "pclmulqdq,sse2")]
  #[inline]
  pub(in crate::aead) fn clmul128_reduce(a: u128, b: u128) -> u128 {
    from_m128(mul(m128(a), m128(b)))
  }

  /// Write `[H^4, H^3, H^2, H]` to the four powers before `end`.
  ///
  /// # Safety
  /// The four powers before `end` must be writable.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "pclmulqdq,sse2")]
  #[expect(improper_ctypes_definitions, reason = "no foreign caller; see `backend::stack`")]
  pub(super) unsafe extern "sysv64" fn powers_rev_4(h: __m128i, end: *mut u128) {
    let h2 = mul(h, h);
    // SAFETY: the caller's contract covers the four powers, and `u128` has the alignment of `__m128i`.
    unsafe {
      end
        .sub(4)
        .cast::<[__m128i; 4]>()
        .write([mul(h2, h2), mul(h2, h), h2, h])
    };
  }

  /// The block with its bytes in reverse order.
  ///
  /// # Safety
  /// The CPU must support SSSE3.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "ssse3")]
  #[inline]
  pub(in crate::aead) fn reverse_bytes(block: __m128i) -> __m128i {
    _mm_shuffle_epi8(
      block,
      _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    )
  }

  /// The field element of a block in memory byte order.
  ///
  /// # Safety
  /// The CPU must support SSSE3.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "ssse3")]
  #[inline]
  fn element<const BIG_ENDIAN: bool>(block: __m128i) -> __m128i {
    if BIG_ENDIAN { reverse_bytes(block) } else { block }
  }

  /// The product of the halves of `a` and `power` that `HALVES` selects, as in
  /// `_mm_clmulepi64_si128`.
  ///
  /// Assembly leaves the power in its table. The compiler would hold it in a register, and could copy
  /// it from there to its stack frame, where nothing clears it.
  ///
  /// # Safety
  /// The CPU must support PCLMULQDQ.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "pclmulqdq,sse2")]
  #[inline]
  fn mul_power<const HALVES: i32>(mut a: __m128i, power: &u128) -> __m128i {
    // SAFETY: this function enables the instruction. It reads only `power`, which has the alignment
    // of 16 bytes that a `u128` has on x86-64.
    unsafe {
      core::arch::asm!(
        "pclmulqdq {a}, xmmword ptr [{power}], {halves}",
        a = inout(xmm_reg) a,
        power = in(reg) core::ptr::from_ref(power),
        halves = const HALVES,
        options(pure, readonly, nostack, preserves_flags),
      );
    }
    a
  }

  /// POLYVAL over a number of blocks that is known at the start. Counted from the last block, each
  /// four blocks share one reduction.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  pub(in crate::aead) struct Polyval<'a> {
    /// `[H^4, H^3, H^2, H]`.
    powers: &'a [u128; 4],
    /// The position of the next block in its group of four.
    at: usize,
    /// The value after the last reduction, until the next block takes it.
    acc: __m128i,
    /// The products since the last reduction.
    sum: [__m128i; 3],
  }

  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  impl<'a> Polyval<'a> {
    /// The state before the first of `blocks` blocks, after the value `acc`.
    ///
    /// # Safety
    /// SSE2 is the x86-64 baseline.
    #[target_feature(enable = "sse2")]
    #[inline]
    pub(in crate::aead) fn new(powers: &'a [u128; 4], acc: __m128i, blocks: usize) -> Self {
      Self {
        powers,
        at: blocks.wrapping_neg() % 4,
        acc,
        sum: [_mm_setzero_si128(); 3],
      }
    }

    /// Absorb the next block, a field element.
    ///
    /// # Safety
    /// The CPU must support PCLMULQDQ.
    #[target_feature(enable = "pclmulqdq,sse2")]
    #[inline]
    pub(in crate::aead) fn absorb(&mut self, block: __m128i) {
      let (block, power) = (_mm_xor_si128(block, self.acc), &self.powers[self.at]);
      let cross = _mm_xor_si128(mul_power::<0x10>(block, power), mul_power::<0x01>(block, power));
      let [low, middle, high] = self.sum;
      self.sum = [
        _mm_xor_si128(low, mul_power::<0x00>(block, power)),
        _mm_xor_si128(middle, cross),
        _mm_xor_si128(high, mul_power::<0x11>(block, power)),
      ];
      self.acc = _mm_setzero_si128();
      self.at = self.at.strict_add(1) % 4;
      if self.at == 0 {
        self.acc = reduce(self.sum);
        self.sum = [_mm_setzero_si128(); 3];
      }
    }

    /// Absorb the four blocks of `group`. For GHASH, they are big-endian field elements.
    ///
    /// # Safety
    /// The CPU must support PCLMULQDQ and SSSE3.
    #[target_feature(enable = "pclmulqdq,sse2,ssse3")]
    #[inline]
    pub(in crate::aead) fn absorb_group<const BIG_ENDIAN: bool>(&mut self, group: &[u8; 64]) {
      for block in group.as_chunks::<16>().0 {
        self.absorb(element::<BIG_ENDIAN>(m128(u128::from_ne_bytes(*block))));
      }
    }

    /// The value after the last block.
    #[inline]
    pub(in crate::aead) fn finish(self) -> __m128i {
      assert!(self.at == 0, "POLYVAL absorbs every counted block");
      self.acc
    }
  }

  /// POLYVAL after `acc` over `data` with its zero padding, and then over the block `last`. For GHASH,
  /// `data` holds big-endian field elements. `powers` is `[H^4, H^3, H^2, H]`.
  ///
  /// # Safety
  /// The CPU must support PCLMULQDQ and SSSE3.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[target_feature(enable = "pclmulqdq,sse2,ssse3")]
  #[inline]
  #[expect(improper_ctypes_definitions, reason = "no foreign caller; see `backend::stack`")]
  pub(in crate::aead) extern "sysv64" fn absorb<const BIG_ENDIAN: bool>(
    acc: __m128i,
    powers: &[u128; 4],
    data: &[u8],
    last: Option<__m128i>,
  ) -> __m128i {
    let (groups, rest) = data.as_chunks::<64>();
    let mut polyval = Polyval::new(powers, acc, 0);
    for group in groups {
      polyval.absorb_group::<BIG_ENDIAN>(group);
    }
    let blocks = rest.len().div_ceil(16).strict_add(usize::from(last.is_some()));
    let mut polyval = Polyval::new(powers, polyval.finish(), blocks);
    let (blocks, tail) = rest.as_chunks::<16>();
    for block in blocks {
      polyval.absorb(element::<BIG_ENDIAN>(m128(u128::from_ne_bytes(*block))));
    }
    if !tail.is_empty() {
      polyval.absorb(element::<BIG_ENDIAN>(m128(
        super::super::padded_block(tail).swap_bytes(),
      )));
    }
    if let Some(last) = last {
      polyval.absorb(last);
    }
    polyval.finish()
  }
}

// aarch64 PMULL backend: the operations of `pclmul`

#[cfg(target_arch = "aarch64")]
mod pmull {
  use core::arch::{aarch64::*, asm};

  // The intrinsics of these two instructions take integers. The compiler then loads the halves of a
  // power into general registers, which needs four more instructions for each block.

  /// The product of the low halves of `a` and `b`.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[target_feature(enable = "aes,neon")]
  #[inline]
  fn mul_low(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let product;
    // SAFETY: this function enables the instruction, which only reads `a` and `b` and writes `product`.
    unsafe {
      asm!(
        "pmull {product:v}.1q, {a:v}.1d, {b:v}.1d",
        product = lateout(vreg) product,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
      );
    }
    product
  }

  /// The product of the high halves of `a` and `b`.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[target_feature(enable = "aes,neon")]
  #[inline]
  fn mul_high(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let product;
    // SAFETY: this function enables the instruction, which only reads `a` and `b` and writes `product`.
    unsafe {
      asm!(
        "pmull2 {product:v}.1q, {a:v}.2d, {b:v}.2d",
        product = lateout(vreg) product,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
      );
    }
    product
  }

  /// Add the product of `a` and `b` to the sum `low + middle·x^64 + high·x^128`.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[target_feature(enable = "aes,neon")]
  #[inline]
  fn add_product([low, middle, high]: [uint64x2_t; 3], a: uint64x2_t, b: uint64x2_t) -> [uint64x2_t; 3] {
    // `b` often comes from a table. If this exchanges `b`, the compiler loads its halves one by one.
    let exchanged = vextq_u64::<1>(a, a);
    let cross = veorq_u64(mul_low(exchanged, b), mul_high(exchanged, b));
    [
      veorq_u64(low, mul_low(a, b)),
      veorq_u64(middle, cross),
      veorq_u64(high, mul_high(a, b)),
    ]
  }

  /// `pclmul::reduce`: the quotient of `low + middle·x^64 + high·x^128` by `x^128`, with two
  /// carryless products.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[target_feature(enable = "aes,neon")]
  #[inline]
  fn reduce([low, middle, high]: [uint64x2_t; 3]) -> uint64x2_t {
    let taps = vdupq_n_u64(super::TAPS);
    let fold = |x| veorq_u64(vextq_u64::<1>(x, x), mul_low(x, taps));
    veorq_u64(high, fold(veorq_u64(middle, fold(low))))
  }

  /// The POLYVAL field product of `a` and `b`.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[target_feature(enable = "aes,neon")]
  #[inline]
  fn mul(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    reduce(add_product([vdupq_n_u64(0); 3], a, b))
  }

  /// [`mul`] on integers.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[target_feature(enable = "aes,neon")]
  #[inline]
  pub(in crate::aead) fn clmul128_reduce(a: u128, b: u128) -> u128 {
    vreinterpretq_p128_u64(mul(vreinterpretq_u64_p128(a), vreinterpretq_u64_p128(b)))
  }

  /// The square of `a`. Its two cross products are equal, so their sum is zero.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "aes,neon")]
  #[inline]
  fn square(a: uint64x2_t) -> uint64x2_t {
    reduce([mul_low(a, a), vdupq_n_u64(0), mul_high(a, a)])
  }

  /// Write `[H^8, ..., H^2, H]` to `table`, with a dependency depth of three.
  ///
  /// Montgomery products compose (`M(H^a, H^b) = H^(a + b)`), so every power equals the serial chain
  /// exactly.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "aes,neon")]
  pub(super) fn powers_rev_8(h: u128, table: &mut [core::mem::MaybeUninit<u128>; 8]) {
    let h = vreinterpretq_u64_p128(h);
    let h2 = square(h);
    let (h3, h4) = (mul(h2, h), square(h2));
    let powers = [square(h4), mul(h4, h3), square(h3), mul(h3, h2), h4, h3, h2, h];
    for (slot, power) in table.iter_mut().zip(powers) {
      slot.write(vreinterpretq_p128_u64(power));
    }
  }

  /// Write `[H^16, ..., H^9]` to `table` from `[H^8, ..., H]`: `H^(8 + e) = H^e * H^8`.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[cfg(all(feature = "aes-gcm", any(target_os = "macos", target_os = "linux")))]
  #[target_feature(enable = "aes,neon")]
  pub(super) fn extend_powers_rev_8(h_powers_rev: &[u128; 8], table: &mut [core::mem::MaybeUninit<u128>; 8]) {
    let h8 = vreinterpretq_u64_p128(h_powers_rev[0]);
    for (slot, power) in table.iter_mut().zip(h_powers_rev) {
      slot.write(vreinterpretq_p128_u64(mul(vreinterpretq_u64_p128(*power), h8)));
    }
  }

  /// POLYVAL after `acc` over `blocks`, with one reduction:
  /// `(acc ^ b0) * H^4 ^ b1 * H^3 ^ b2 * H^2 ^ b3 * H`.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[cfg(feature = "aes-gcm-siv")]
  #[target_feature(enable = "aes,neon")]
  #[inline]
  pub(in crate::aead) fn aggregate_4blocks(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u128; 4]) -> u128 {
    let mut acc = vreinterpretq_u64_p128(acc);
    let mut sum = [vdupq_n_u64(0); 3];
    for (block, power) in blocks.iter().zip(h_powers_rev) {
      let block = veorq_u64(vreinterpretq_u64_p128(*block), acc);
      sum = add_product(sum, block, vreinterpretq_u64_p128(*power));
      acc = vdupq_n_u64(0);
    }
    vreinterpretq_p128_u64(reduce(sum))
  }

  /// GHASH of a number of blocks that is known at the start. Counted from the last block, each eight
  /// blocks share one reduction.
  #[cfg(feature = "aes-gcm")]
  pub(in crate::aead) struct Ghash<'a> {
    h_powers_rev: &'a [u128; 8],
    /// The position of the next block in its group of eight.
    at: usize,
    /// The value after the last reduction.
    acc: uint64x2_t,
    /// The part of `acc` that the next block still has to take, with the high half first.
    carry: uint64x2_t,
    /// The products since the last reduction.
    sum: [uint64x2_t; 3],
  }

  #[cfg(feature = "aes-gcm")]
  impl<'a> Ghash<'a> {
    /// The state before the first of `blocks` blocks, after the GHASH value `acc`.
    ///
    /// # Safety
    /// The CPU must support AES and PMULL.
    #[target_feature(enable = "aes,neon")]
    #[inline]
    pub(in crate::aead) fn new(h_powers_rev: &'a [u128; 8], acc: u128, blocks: usize) -> Self {
      Self {
        h_powers_rev,
        at: blocks.wrapping_neg() % 8,
        acc: vreinterpretq_u64_p128(acc),
        carry: vreinterpretq_u64_p128(acc.rotate_left(64)),
        sum: [vdupq_n_u64(0); 3],
      }
    }

    /// Absorb the next block, in memory byte order.
    ///
    /// # Safety
    /// The CPU must support AES and PMULL.
    #[target_feature(enable = "aes,neon")]
    #[inline]
    pub(in crate::aead) fn absorb(&mut self, block: uint8x16_t) {
      // The reversal of the bytes puts the high half first.
      let block = veorq_u64(vreinterpretq_u64_u8(vrev64q_u8(block)), self.carry);
      let power = vreinterpretq_u64_p128(self.h_powers_rev[self.at]);
      self.sum = add_product(self.sum, vextq_u64::<1>(block, block), power);
      self.carry = vdupq_n_u64(0);
      self.at = self.at.strict_add(1) % 8;
      if self.at == 0 {
        self.acc = reduce(self.sum);
        self.carry = vextq_u64::<1>(self.acc, self.acc);
        self.sum = [vdupq_n_u64(0); 3];
      }
    }

    /// The GHASH value after the last block, plus `mask`, a block in memory byte order.
    ///
    /// # Safety
    /// The CPU must support AES and PMULL.
    #[target_feature(enable = "aes,neon")]
    #[inline]
    pub(in crate::aead) fn finish(self, mask: uint8x16_t) -> u128 {
      assert!(self.at == 0, "GHASH absorbs every counted block");
      let mask = vreinterpretq_u64_u8(vrev64q_u8(mask));
      vreinterpretq_p128_u64(veorq_u64(self.acc, vextq_u64::<1>(mask, mask)))
    }
  }
}

// s390x VGFM backend (Galois field multiply)

#[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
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
  /// VESLG and VESRLG shift each lane, and VSLDB shifts bytes across the lanes.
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

#[cfg(all(target_arch = "powerpc64", feature = "nightly", not(feature = "portable-only")))]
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

#[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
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

// x86_64 VPCLMULQDQ backend: the operations of `pclmul` on four lanes

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod vpclmul {
  use core::arch::x86_64::*;

  use super::pclmul;
  #[cfg(feature = "aes-gcm")]
  use crate::backend::{from_m128, m128};

  /// Add the products of the lanes of `a` and `b` to the sums `low + middle·x^64 + high·x^128`.
  ///
  /// # Safety
  /// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  fn add_products([low, middle, high]: [__m512i; 3], a: __m512i, b: __m512i) -> [__m512i; 3] {
    let cross = _mm512_xor_si512(
      _mm512_clmulepi64_epi128::<0x10>(a, b),
      _mm512_clmulepi64_epi128::<0x01>(a, b),
    );
    [
      _mm512_xor_si512(low, _mm512_clmulepi64_epi128::<0x00>(a, b)),
      _mm512_xor_si512(middle, cross),
      _mm512_xor_si512(high, _mm512_clmulepi64_epi128::<0x11>(a, b)),
    ]
  }

  /// `pclmul::reduce` on each lane.
  ///
  /// # Safety
  /// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  fn reduce4([low, middle, high]: [__m512i; 3]) -> __m512i {
    let taps = _mm512_set1_epi64(super::TAPS.cast_signed());
    let fold = |x| {
      _mm512_xor_si512(
        _mm512_shuffle_epi32::<0x4e>(x),
        _mm512_clmulepi64_epi128::<0x00>(x, taps),
      )
    };
    _mm512_xor_si512(high, fold(_mm512_xor_si512(middle, fold(low))))
  }

  /// `pclmul::mul` on each lane.
  ///
  /// # Safety
  /// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  fn mul4(a: __m512i, b: __m512i) -> __m512i {
    reduce4(add_products([_mm512_setzero_si512(); 3], a, b))
  }

  /// The sum of the four lanes.
  ///
  /// # Safety
  /// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  fn sum_lanes(lanes: __m512i) -> __m128i {
    let pairs = _mm256_xor_si256(_mm512_castsi512_si256(lanes), _mm512_extracti64x4_epi64::<1>(lanes));
    _mm_xor_si128(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256::<1>(pairs))
  }

  /// `[H^4, H^3, H^2, H]`.
  ///
  /// Montgomery products compose (`M(H^a, H^b) = H^(a + b)`), so every power here and in
  /// [`powers_rev_16`] equals the serial chain exactly.
  ///
  /// # Safety
  /// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  pub(super) fn powers_rev_4(h: __m128i) -> __m512i {
    let h2 = pclmul::mul(h, h);
    let pair = _mm256_set_m128i(h, h2);
    let squares = mul4(_mm512_zextsi256_si512(pair), _mm512_broadcast_i32x4(h2));
    _mm512_inserti64x4::<1>(squares, pair)
  }

  /// Write `[H^16, ..., H^2, H]` to the 16 powers before `end`.
  ///
  /// Six lane-wise products in registers, with a dependency depth of four.
  ///
  /// # Safety
  /// The 16 powers before `end` must be writable.
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[expect(improper_ctypes_definitions, reason = "no foreign caller; see `backend::stack`")]
  pub(super) unsafe extern "sysv64" fn powers_rev_16(h: __m128i, end: *mut u128) {
    let low = powers_rev_4(h);
    let mid = mul4(low, _mm512_broadcast_i32x4(_mm512_castsi512_si128(low)));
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

  /// Convert four big-endian GHASH lanes into POLYVAL-domain lanes, and XOR `acc` into the first.
  ///
  /// # Safety
  /// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  fn be_lanes_with_acc(acc: u128, raw: __m512i) -> __m512i {
    let reverse_bytes = _mm512_broadcast_i32x4(_mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    _mm512_xor_si512(
      _mm512_shuffle_epi8(raw, reverse_bytes),
      _mm512_zextsi128_si512(m128(acc)),
    )
  }

  /// Process four big-endian GHASH blocks with one reduction.
  ///
  /// # Safety
  /// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
  #[cfg(feature = "aes-gcm")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  pub(in crate::aead) fn aggregate_4blocks_be_bytes(acc: u128, h_powers_rev: &[u128; 4], blocks: &[u8; 64]) -> u128 {
    // SAFETY: each unaligned load covers 64 initialized bytes.
    let (blocks, powers) = unsafe {
      (
        _mm512_loadu_si512(blocks.as_ptr().cast()),
        _mm512_loadu_si512(h_powers_rev.as_ptr().cast()),
      )
    };
    from_m128(sum_lanes(mul4(be_lanes_with_acc(acc, blocks), powers)))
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
  pub(in crate::aead) unsafe fn aggregate_prefix_be_lanes(
    mut acc: u128,
    h_powers_rev: &[u128; 16],
    raw: &[__m512i; 4],
    count: usize,
  ) -> u128 {
    debug_assert!((1..=16).contains(&count));
    // SAFETY: this helper inlines into a caller that establishes its target features. With `left`
    // blocks from a group on, its powers start at `H^left`, `left` before the end of the table.
    // The mask selects at most `left` of them, so no load leaves the table.
    unsafe {
      let mut sums = [_mm512_setzero_si512(); 3];
      for (group, &lanes) in raw.iter().enumerate().take(count.div_ceil(4)) {
        let left = count.strict_sub(group.strict_mul(4));
        let powers = _mm512_maskz_loadu_epi64(
          u8::MAX >> 8usize.strict_sub(left.min(4).strict_mul(2)),
          h_powers_rev.as_ptr().add(16usize.strict_sub(left)).cast(),
        );
        sums = add_products(sums, be_lanes_with_acc(acc, lanes), powers);
        acc = 0;
      }
      from_m128(sum_lanes(reduce4(sums)))
    }
  }

  /// POLYVAL after `acc` over the lanes of `blocks`, with one reduction. Each lane of `powers`
  /// holds the power of its block, and zero for no block.
  ///
  /// # Safety
  /// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
  #[cfg(feature = "aes-gcm-siv")]
  #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
  #[inline]
  fn aggregate(acc: __m128i, powers: __m512i, blocks: __m512i) -> __m128i {
    sum_lanes(mul4(_mm512_xor_si512(blocks, _mm512_zextsi128_si512(acc)), powers))
  }

  /// POLYVAL after `acc` over `data` with its zero padding, and then over the block `last`.
  ///
  /// Each group of at most four blocks takes one reduction with `powers`, which is
  /// `[H^4, H^3, H^2, H]`. Each 16 blocks take one when `wide` holds `[H^16, ..., H]`.
  ///
  /// # Safety
  /// Caller must ensure AVX-512F + AVX-512VL + AVX-512BW + AVX-512DQ + VPCLMULQDQ + PCLMULQDQ +
  /// SSE2.
  #[cfg(feature = "aes-gcm-siv")]
  #[inline(always)]
  pub(super) unsafe fn absorb(
    mut acc: __m128i,
    powers: __m512i,
    wide: Option<&[u128; 16]>,
    mut data: &[u8],
    last: Option<__m128i>,
  ) -> __m128i {
    // SAFETY: this helper inlines into a caller that establishes its target features. Each whole
    // load covers a 64-byte array, and the masked load accesses only the bytes of `rest`.
    unsafe {
      if let Some(wide) = wide {
        let (windows, rest) = data.as_chunks::<256>();
        for window in windows {
          let mut sums = [_mm512_setzero_si512(); 3];
          for (blocks, powers) in window.as_chunks::<64>().0.iter().zip(wide.as_chunks::<4>().0) {
            let blocks = _mm512_xor_si512(_mm512_loadu_si512(blocks.as_ptr().cast()), _mm512_zextsi128_si512(acc));
            sums = add_products(sums, blocks, _mm512_loadu_si512(powers.as_ptr().cast()));
            acc = _mm_setzero_si128();
          }
          acc = sum_lanes(reduce4(sums));
        }
        data = rest;
      }
      let (groups, rest) = data.as_chunks::<64>();
      for blocks in groups {
        acc = aggregate(acc, powers, _mm512_loadu_si512(blocks.as_ptr().cast()));
      }
      let mut blocks = _mm512_setzero_si512();
      let mut count = rest.len().div_ceil(16);
      // An empty rest can have a dangling address. A masked load of no byte there is very slow on
      // some CPUs.
      if !rest.is_empty() {
        blocks = _mm512_maskz_loadu_epi8(u64::MAX >> 64usize.strict_sub(rest.len()), rest.as_ptr().cast());
      }
      if let Some(last) = last {
        if count == 4 {
          acc = aggregate(acc, powers, blocks);
          (blocks, count) = (_mm512_setzero_si512(), 0);
        }
        blocks = _mm512_mask_broadcast_i32x4(blocks, 0xf << count.strict_mul(4), last);
        count = count.strict_add(1);
      }
      if count > 0 {
        // `[H^count, ..., H]`, then zeros for the lanes without a block.
        let powers = _mm512_maskz_compress_epi64(u8::MAX << 8usize.strict_sub(count.strict_mul(2)), powers);
        acc = aggregate(acc, powers, blocks);
      }
      acc
    }
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
pub(super) use self::{
  pclmul::{
    Polyval as X86Polyval, absorb as x86_absorb, clmul128_reduce as x86_clmul128_reduce_inline,
    reverse_bytes as x86_reverse_bytes,
  },
  vpclmul::{
    aggregate_4blocks_be_bytes as x86_aggregate_4blocks_be_bytes_inline,
    aggregate_prefix_be_lanes as x86_aggregate_prefix_be_lanes_inline,
  },
};

#[cfg(all(target_arch = "aarch64", feature = "aes-gcm"))]
pub(super) use self::pmull::Ghash as Aarch64Ghash;
#[cfg(all(target_arch = "aarch64", feature = "aes-gcm-siv"))]
pub(super) use self::pmull::{
  aggregate_4blocks as aarch64_aggregate_4blocks_inline, clmul128_reduce as aarch64_clmul128_reduce_inline,
};

/// POWER VPMSUMD multiply + reduce helper.
///
/// # Safety
/// Caller must ensure POWER8 crypto is available.
#[cfg(all(
  target_arch = "powerpc64",
  feature = "nightly",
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
  feature = "nightly",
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
#[cfg(all(
  target_arch = "s390x",
  feature = "nightly",
  not(feature = "portable-only"),
  feature = "aes-gcm-siv"
))]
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
  feature = "nightly",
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

/// The carryless multiply that this CPU selects.
///
/// A message selects it once, before the workers that hold a key run, so no worker reads the
/// capabilities. Only [`Self::select`] makes a value, so a value proves the features of its kernel.
#[derive(Clone, Copy)]
pub(super) struct Clmul(ClmulKernel);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClmulKernel {
  /// The portable Pornin bmul64 + Karatsuba path.
  Portable,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  Pclmulqdq,
  /// PCLMULQDQ for one product, and the AVX-512 kernels for a table of 16 powers.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
  Vpclmulqdq,
  #[cfg(target_arch = "aarch64")]
  Pmull,
  #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
  Vgfm,
  #[cfg(all(target_arch = "powerpc64", feature = "nightly", not(feature = "portable-only")))]
  Vpmsum,
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  Zvbc,
  /// Zbc or Zbkc.
  #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
  Zbc,
}

impl Clmul {
  /// Select the first kernel that the capabilities prove.
  #[inline]
  pub(super) fn select() -> Self {
    let _caps = current_caps();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
    if _caps.has(crate::platform::caps::x86::VPCLMUL_READY) {
      return Self(ClmulKernel::Vpclmulqdq);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _caps.has(crate::platform::caps::x86::PCLMULQDQ) {
      return Self(ClmulKernel::Pclmulqdq);
    }
    #[cfg(target_arch = "aarch64")]
    if _caps.has(crate::platform::caps::aarch64::PMULL) {
      return Self(ClmulKernel::Pmull);
    }
    #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
    if _caps.has(crate::platform::caps::s390x::VECTOR) {
      return Self(ClmulKernel::Vgfm);
    }
    #[cfg(all(target_arch = "powerpc64", feature = "nightly", not(feature = "portable-only")))]
    if _caps.has(crate::platform::caps::power::POWER8_CRYPTO) {
      return Self(ClmulKernel::Vpmsum);
    }
    #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
    {
      use crate::platform::caps::riscv;

      #[cfg(feature = "nightly")]
      if _caps.has(riscv::ZVBC) {
        return Self(ClmulKernel::Zvbc);
      }
      if _caps.has(riscv::ZBC) || _caps.has(riscv::ZBKC) {
        return Self(ClmulKernel::Zbc);
      }
    }
    Self(ClmulKernel::Portable)
  }

  /// Whether [`Self::reduce`] is the portable multiply.
  #[cfg(target_arch = "riscv64")]
  #[inline]
  pub(super) fn is_portable(self) -> bool {
    self.0 == ClmulKernel::Portable
  }

  /// Whether the z/Vector facility serves [`Self::reduce`].
  #[cfg(all(
    target_arch = "s390x",
    feature = "nightly",
    not(feature = "portable-only"),
    feature = "aes-gcm"
  ))]
  #[inline]
  pub(super) fn is_vgfm(self) -> bool {
    self.0 == ClmulKernel::Vgfm
  }

  /// Combined 128×128 carryless multiply + Montgomery reduce.
  #[inline]
  pub(super) fn reduce(self, a: u128, b: u128) -> u128 {
    /// Out of line. Inline, it would make each call store registers of the caller, which can hold the
    /// key, before the kernel is known.
    #[inline(never)]
    fn portable(a: u128, b: u128) -> u128 {
      clmul128_reduce_portable(a, b)
    }

    match self.0 {
      ClmulKernel::Portable => portable(a, b),
      // SAFETY: the kernel is selected only with PCLMULQDQ; SSE2 is this target's baseline.
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      ClmulKernel::Pclmulqdq => unsafe { pclmul::clmul128_reduce(a, b) },
      // SAFETY: `VPCLMUL_READY` includes PCLMULQDQ; SSE2 is this target's baseline.
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
      ClmulKernel::Vpclmulqdq => unsafe { pclmul::clmul128_reduce(a, b) },
      // SAFETY: the kernel is selected only with PMULL.
      #[cfg(target_arch = "aarch64")]
      ClmulKernel::Pmull => unsafe { pmull::clmul128_reduce(a, b) },
      // SAFETY: the kernel is selected only with the z/Vector facility.
      #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
      ClmulKernel::Vgfm => unsafe { s390x_vgfm::clmul128_reduce(a, b) },
      // SAFETY: the kernel is selected only with POWER8 crypto.
      #[cfg(all(target_arch = "powerpc64", feature = "nightly", not(feature = "portable-only")))]
      ClmulKernel::Vpmsum => unsafe { ppc_vpmsum::clmul128_reduce(a, b) },
      // SAFETY: the kernel is selected only with Zvbc.
      #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
      ClmulKernel::Zvbc => unsafe { rv_clmul::clmul128_reduce(a, b) },
      // SAFETY: the kernel is selected only with Zbc or Zbkc.
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      ClmulKernel::Zbc => unsafe { rv_scalar_clmul::clmul128_reduce(a, b) },
    }
  }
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
  pub(super) fn init(slot: &mut core::mem::MaybeUninit<Self>, clmul: Clmul, h: u128) -> &mut Self {
    let this = slot.as_mut_ptr();
    // SAFETY: in-place initialization because:
    // 1. `this` is the exclusively borrowed slot. `ready` is written whole, and every power that
    //    it counts is written before the slot is read as initialized. The other powers and the
    //    pair table are `MaybeUninit`.
    // 2. `end` is one past the table of at least 16 powers, so each branch writes inside it.
    // 3. `clmul` proves the features of its kernel.
    unsafe {
      let end = (&raw mut (*this).table).cast::<u128>().add(GCM_POWERS);
      let ready = cfg_select! {
        target_arch = "x86_64" => match clmul.0 {
          ClmulKernel::Vpclmulqdq => {
            vpclmul::powers_rev_16(crate::backend::m128(h), end);
            16
          }
          ClmulKernel::Pclmulqdq => {
            pclmul::powers_rev_4(crate::backend::m128(h), end);
            4
          }
          ClmulKernel::Portable => {
            let h2 = clmul.reduce(h, h);
            end
              .sub(4)
              .cast::<[u128; 4]>()
              .write([clmul.reduce(h2, h2), clmul.reduce(h2, h), h2, h]);
            4
          }
        },
        _ => {{
          precompute_powers_rev::<8>(clmul, h, &mut *end.sub(8).cast());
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
  /// them. Returns `None` while another thread computes powers, and on a CPU without VPCLMULQDQ
  /// (x86-64) or PMULL (AArch64); the caller then takes a narrower window.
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
    // Only a vector kernel grows the table. On x86-64, a smaller count shows that the CPU has none.
    let kernel = cfg_select! {
      target_arch = "x86_64" => ready >= 16,
      _ => current_caps().has(crate::platform::caps::aarch64::PMULL),
    };
    if !kernel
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
    // 3. The test above establishes the kernel's features. On x86-64, a count of 16 or more shows
    //    that construction established them.
    unsafe {
      let end = self.end();
      cfg_select! {
        target_arch = "x86_64" => {
          vpclmul::extend_powers_rev(end, ready, want);
        }
        _ => {
          pmull::extend_powers_rev_8(&*end.sub(8).cast(), &mut *end.sub(16).cast());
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
#[inline]
pub(super) fn precompute_powers_rev<const N: usize>(
  clmul: Clmul,
  h: u128,
  table: &mut [core::mem::MaybeUninit<u128>; N],
) -> &mut [u128; N] {
  #[cfg(target_arch = "aarch64")]
  if N == 8 && clmul.0 == ClmulKernel::Pmull {
    let table = core::ptr::from_mut(table);
    // SAFETY: the kernel is selected only with PMULL, and NEON is the AArch64 baseline. The table has
    // eight powers, and the function writes all of them.
    return unsafe {
      pmull::powers_rev_8(h, &mut *table.cast());
      &mut *table.cast()
    };
  }
  // The exponent `e` is at index `N - e`.
  for exponent in 1..=N {
    // SAFETY: each operand has a lower exponent, which an earlier iteration wrote.
    let power = unsafe {
      match exponent {
        1 => h,
        2..=8 => clmul.reduce(table[N.strict_sub(exponent).strict_add(1)].assume_init(), h),
        _ => clmul.reduce(
          table[N.strict_sub(exponent).strict_add(8)].assume_init(),
          table[N.strict_sub(8)].assume_init(),
        ),
      }
    };
    table[N.strict_sub(exponent)].write(power);
  }
  // SAFETY: the loop wrote every power, and `MaybeUninit<u128>` has the layout of `u128`.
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

/// Messages whose AAD or plaintext reaches this many bytes use 16-block POLYVAL windows. Shorter
/// ones use only 4-block windows, which need no table of powers.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
const X86_GCMSIV_WIDE_POLYVAL_BYTES: usize = 1024;

/// POLYVAL with the message authentication key `h` over the padded AAD, the padded message, and the
/// length block `lengths` (RFC 8452 section 4).
///
/// `h` and its powers stay in registers. Only the table of the 16-block windows is in memory, and it
/// is cleared.
///
/// # Safety
/// The CPU must support AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and VPCLMULQDQ.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
#[inline]
#[expect(improper_ctypes_definitions, reason = "no foreign caller; see `backend::stack`")]
pub(super) extern "sysv64" fn x86_gcmsiv_digest(
  h: core::arch::x86_64::__m128i,
  aad: &[u8],
  message: &[u8],
  lengths: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
  let powers = vpclmul::powers_rev_4(h);
  let mut wide = None;
  // The window width depends only on the public lengths.
  if aad.len().max(message.len()) >= X86_GCMSIV_WIDE_POLYVAL_BYTES {
    // SAFETY: the table holds the 16 powers before its end.
    unsafe { vpclmul::powers_rev_16(h, wide.insert([0u128; 16]).as_mut_ptr_range().end) };
  }
  // SAFETY: this function enables every target feature that `absorb` requires.
  let acc = unsafe {
    let acc = vpclmul::absorb(
      core::arch::x86_64::_mm_setzero_si128(),
      powers,
      wide.as_ref(),
      aad,
      None,
    );
    vpclmul::absorb(acc, powers, wide.as_ref(), message, Some(lengths))
  };
  if let Some(table) = &mut wide {
    crate::traits::ct::zeroize_words(table);
  }
  acc
}

/// [`x86_gcmsiv_digest`] with PCLMULQDQ alone. The powers of `h` are in memory, and are cleared.
///
/// # Safety
/// The CPU must support PCLMULQDQ and SSSE3.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
#[target_feature(enable = "pclmulqdq,sse2,ssse3")]
#[inline]
#[expect(improper_ctypes_definitions, reason = "no foreign caller; see `backend::stack`")]
pub(super) extern "sysv64" fn x86_gcmsiv_digest_pclmul(
  h: core::arch::x86_64::__m128i,
  aad: &[u8],
  message: &[u8],
  lengths: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
  let mut table = [0u128; 4];
  // SAFETY: the table holds the four powers before its end.
  unsafe { pclmul::powers_rev_4(h, table.as_mut_ptr_range().end) };
  let acc = pclmul::absorb::<false>(core::arch::x86_64::_mm_setzero_si128(), &table, aad, None);
  let acc = pclmul::absorb::<false>(acc, &table, message, Some(lengths));
  crate::traits::ct::zeroize_words(&mut table);
  acc
}

/// POLYVAL under `key` of the padded `aad`, the padded `message`, and their length block (RFC 8452
/// section 4, step 4).
#[cfg(feature = "aes-gcm-siv")]
#[inline]
pub(super) fn digest(clmul: Clmul, key: &[u8; KEY_SIZE], aad: &[u8], message: &[u8]) -> u128 {
  #[cfg(target_arch = "riscv64")]
  if clmul.is_portable()
    && let Some(digest) = polyval_portable_wide(u128::from_le_bytes(*key), aad, message)
  {
    return digest;
  }
  let mut state = Polyval::new(clmul, key);
  state.update_padded(aad);
  state.update_padded(message);
  state.update_block(&super::AeadByteLengths::from_usize(aad.len(), message.len()).to_le_bits_block());
  u128::from_le_bytes(state.finalize())
}

/// POLYVAL accumulator state.
///
/// The hash key H is stored as-is (no domain conversion). The "dot"
/// product uses a 2-pass fold-from-bottom reduction that is structurally
/// a Montgomery reduction, but for POLYVAL's polynomial and LE
/// representation this directly produces the correct field product.
#[cfg(feature = "aes-gcm-siv")]
pub(crate) struct Polyval {
  clmul: Clmul,
  /// Hash key H (raw field element, no conversion).
  h: u128,
  /// Running accumulator.
  acc: u128,
}

#[cfg(feature = "aes-gcm-siv")]
impl Polyval {
  /// Create a new POLYVAL instance with the given 128-bit key.
  #[inline]
  pub(super) fn new(clmul: Clmul, key: &[u8; KEY_SIZE]) -> Self {
    Self {
      clmul,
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
    self.acc = self.clmul.reduce(self.acc, self.h);
  }

  /// Feed arbitrary-length data, padding the last block with zeros.
  pub(crate) fn update_padded(&mut self, data: &[u8]) {
    let (blocks, remainder) = data.as_chunks::<BLOCK_SIZE>();
    for block in blocks {
      self.update_block(block);
    }

    if !remainder.is_empty() {
      self.acc = self
        .clmul
        .reduce(self.acc ^ super::padded_block(remainder).swap_bytes(), self.h);
    }
  }

  /// Return the 16-byte POLYVAL digest.
  ///
  /// It borrows, because a move would leave a copy of the key that no drop clears.
  #[inline]
  pub(crate) fn finalize(&self) -> [u8; BLOCK_SIZE] {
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
#[cfg(any(test, target_arch = "riscv64"))]
type PortablePowerOperands = [[u64; 4]; 6];

/// Hash-key powers `[H^4, H^3, H^2, H]` split for the portable multiply.
///
/// [`Self::absorb`] multiplies up to four blocks by these powers and reduces
/// their sum once. Carryless products are linear, so it also sums the
/// bit-reversed high-half products before it reverses them. Each block then
/// costs two operand reversals instead of the nine of
/// [`clmul128_reduce_portable`]. The owner clears its operands on drop.
#[cfg(any(test, target_arch = "riscv64"))]
pub(super) struct PortablePowers([PortablePowerOperands; 4]);

#[cfg(any(test, target_arch = "riscv64"))]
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

#[cfg(any(test, target_arch = "riscv64"))]
impl Drop for PortablePowers {
  fn drop(&mut self) {
    crate::traits::ct::zeroize_words(self.0.as_flattened_mut().as_flattened_mut());
  }
}

/// The portable hash after `acc` of the padded `first`, the padded `second`, and
/// `length_block`, with `h_powers_rev` holding `[H^4, H^3, H^2, H]`. `BIG_ENDIAN`
/// selects the block load: big-endian for GHASH, little-endian for POLYVAL.
///
/// It equals one [`clmul128_reduce_portable`] update per block. Every four
/// blocks of the transcript share one reduction.
#[cfg(any(test, target_arch = "riscv64"))]
pub(super) fn portable_transcript<const BIG_ENDIAN: bool>(
  h_powers_rev: &[u128; 4],
  acc: u128,
  first: &[u8],
  second: &[u8],
  length_block: Option<u128>,
) -> u128 {
  let blocks = first
    .len()
    .div_ceil(BLOCK)
    .strict_add(second.len().div_ceil(BLOCK))
    .strict_add(usize::from(length_block.is_some()));
  let powers = PortablePowers::new(h_powers_rev, blocks);
  let mut transcript = PortableTranscript::<BIG_ENDIAN> {
    powers: &powers,
    acc,
    pending: [0; 4],
    count: 0,
  };
  transcript.absorb_padded(first);
  transcript.absorb_padded(second);
  if let Some(block) = length_block {
    transcript.push(block);
  }
  transcript.finish()
}

#[cfg(any(test, target_arch = "riscv64"))]
const BLOCK: usize = 16;

/// Up to three transcript blocks wait in `pending` until four can share one
/// reduction. AES-GCM-SIV hashes its plaintext, so the pending blocks and the
/// accumulator are cleared on drop.
#[cfg(any(test, target_arch = "riscv64"))]
struct PortableTranscript<'a, const BIG_ENDIAN: bool> {
  powers: &'a PortablePowers,
  acc: u128,
  pending: [u128; 4],
  count: usize,
}

#[cfg(any(test, target_arch = "riscv64"))]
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
      let block = super::padded_block(remainder);
      self.push(if BIG_ENDIAN { block } else { block.swap_bytes() });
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

#[cfg(any(test, target_arch = "riscv64"))]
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
#[cfg(all(feature = "aes-gcm-siv", any(test, target_arch = "riscv64")))]
fn polyval_portable_wide(h: u128, aad: &[u8], message: &[u8]) -> Option<u128> {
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
  let acc = portable_transcript::<false>(&powers, 0, aad, message, Some(u128::from_le_bytes(length_block)));
  crate::traits::ct::zeroize_words(&mut powers);
  Some(acc)
}

// Tests

#[cfg(test)]
pub(super) mod tests {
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
    let mut pv = Polyval::new(Clmul::select(), &RFC_H);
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
    let pv = Polyval::new(Clmul::select(), &h);
    assert_eq!(pv.finalize(), [0u8; 16]);
  }

  /// POLYVAL with zero key should always return zero.
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn polyval_zero_key() {
    let h = [0u8; 16];
    let x = [0xffu8; 16];
    let mut pv = Polyval::new(Clmul::select(), &h);
    pv.update_block(&x);
    assert_eq!(pv.finalize(), [0u8; 16]);
  }

  /// Verify that update_padded matches manual block-by-block.
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn polyval_padded_matches_manual() {
    let data = b"Hello, World! This is test data for POLYVAL padding.";

    // Manual: split into 16-byte blocks, pad last one.
    let mut manual = Polyval::new(Clmul::select(), &RFC_H);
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
    let mut padded = Polyval::new(Clmul::select(), &RFC_H);
    padded.update_padded(data);
    let padded_result = padded.finalize();

    assert_eq!(manual_result, padded_result);
  }

  /// Each `PortablePowers` window must equal that many sequential portable
  /// updates, also when only the last powers are prepared. A swapped power
  /// order, a dropped accumulator, or a skipped high-half reversal fails.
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
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn polyval_portable_wide_matches_streaming() {
    let input: [u8; 400] = core::array::from_fn(|i| i.to_le_bytes()[0].wrapping_mul(13).wrapping_add(7));
    let h = u128::from_le_bytes(RFC_H);
    for aad_len in [0usize, 1, 14, 16, 33, 64] {
      for message_len in [0usize, 1, 200, 223, 224, 225, 240, 255, 256, 257, 300] {
        let aad = &input[..aad_len];
        let message = &input[aad_len..aad_len.strict_add(message_len)];
        let mut streaming = Polyval::new(Clmul::select(), &RFC_H);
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
      let expected = portable_powers_rev::<128>(h);
      assert_eq!(
        precompute_powers_rev(Clmul::select(), h, &mut [MaybeUninit::uninit(); 128])[..],
        expected[..],
        "H = {h:#x}"
      );
      assert_eq!(
        precompute_powers_rev(Clmul::select(), h, &mut [MaybeUninit::uninit(); 16])[..],
        expected[112..],
        "H = {h:#x}"
      );
      assert_eq!(
        precompute_powers_rev(Clmul::select(), h, &mut [MaybeUninit::uninit(); 8])[..],
        expected[120..],
        "H = {h:#x}"
      );
    }
  }

  /// `[H^N, ..., H]` from a serial power chain built with the portable multiply.
  #[cfg(feature = "aes-gcm")]
  pub(in crate::aead) fn portable_powers_rev<const N: usize>(h: u128) -> [u128; N] {
    let mut powers = [0u128; N];
    let mut power = h;
    for slot in powers.iter_mut().rev() {
      *slot = power;
      power = clmul128_reduce_portable(power, h);
    }
    powers
  }

  /// Whether a new key's table can compute batch windows: on AArch64 with PMULL, and on x86-64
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
      _ => current_caps().has(crate::platform::caps::aarch64::PMULL),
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
    let extends = power_table_extends();
    for h in [
      0,
      1,
      u128::MAX,
      u128::from_le_bytes(RFC_H),
      0x1287_3d5b_fedc_ba09_7654_3210_f0e1_d2c3,
    ] {
      let expected = portable_powers_rev::<128>(h);
      let mut slot = core::mem::MaybeUninit::uninit();
      let table = &*GcmPowers::init(&mut slot, Clmul::select(), h);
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
          extends.then_some(&expected[112..])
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
          GcmPowers::init(&mut slot, Clmul::select(), h)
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
    let expected = portable_powers_rev::<128>(h);
    for _ in 0..if cfg!(miri) { 4 } else { 512 } {
      let mut slot = core::mem::MaybeUninit::uninit();
      let table = &*GcmPowers::init(&mut slot, Clmul::select(), h);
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
      let table = GcmPowers::init(&mut slot, Clmul::select(), u128::from_le_bytes(RFC_H));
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

  /// The x86 absorptions equal the portable serial POLYVAL at each window and tail boundary, with and
  /// without a final block: PCLMULQDQ, and VPCLMULQDQ with and without 16-block windows.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
  #[test]
  fn x86_absorb_matches_portable_serial_updates() {
    use crate::{
      backend::{from_m128, m128},
      platform::caps::x86,
    };

    /// # Safety
    /// The CPU must support PCLMULQDQ and SSSE3.
    #[target_feature(enable = "pclmulqdq,sse2,ssse3")]
    fn narrow(acc: u128, h: u128, data: &[u8], last: Option<u128>) -> u128 {
      let mut table = [0u128; 4];
      // SAFETY: the table holds the four powers before its end.
      unsafe { pclmul::powers_rev_4(m128(h), table.as_mut_ptr_range().end) };
      from_m128(pclmul::absorb::<false>(m128(acc), &table, data, last.map(m128)))
    }

    /// # Safety
    /// The CPU must support AVX-512 F, VL, BW, and DQ, and VPCLMULQDQ.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,vpclmulqdq,pclmulqdq,sse2")]
    fn wide(acc: u128, h: u128, windows: bool, data: &[u8], last: Option<u128>) -> u128 {
      let mut table = [0u128; 16];
      // SAFETY: the table holds the 16 powers before its end, and this function enables every
      // target feature of the kernels.
      let acc = unsafe {
        vpclmul::powers_rev_16(m128(h), table.as_mut_ptr_range().end);
        vpclmul::absorb(
          m128(acc),
          vpclmul::powers_rev_4(m128(h)),
          windows.then_some(&table),
          data,
          last.map(m128),
        )
      };
      from_m128(acc)
    }

    let caps = current_caps();
    let h = u128::from_le_bytes(RFC_H);
    let acc = 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00u128;
    let data: [u8; 577] = core::array::from_fn(|i| i.to_le_bytes()[0].wrapping_mul(37).wrapping_add(19));
    for len in [
      0usize, 1, 15, 16, 17, 32, 48, 49, 63, 64, 65, 112, 127, 128, 129, 255, 256, 257, 319, 320, 321, 511, 512, 577,
    ] {
      let mut expected = acc;
      for chunk in data[..len].chunks(16) {
        let mut block = [0u8; 16];
        block[..chunk.len()].copy_from_slice(chunk);
        expected = clmul128_reduce_portable(expected ^ u128::from_le_bytes(block), h);
      }
      for last in [None, Some(0x0123_4567_89ab_cdef_0f1e_2d3c_4b5a_6978u128)] {
        let expected = last.map_or(expected, |last| clmul128_reduce_portable(expected ^ last, h));
        if caps.has(x86::PCLMUL_READY) {
          // SAFETY: the capability check establishes every feature of the function.
          let actual = unsafe { narrow(acc, h, &data[..len], last) };
          assert_eq!(actual, expected, "PCLMULQDQ, len {len}, last {last:?}");
        }
        if caps.has(x86::VPCLMUL_READY) {
          for windows in [false, true] {
            // SAFETY: the capability check establishes every feature of the function.
            let actual = unsafe { wide(acc, h, windows, &data[..len], last) };
            assert_eq!(actual, expected, "windows {windows}, len {len}, last {last:?}");
          }
        }
      }
    }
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
