//! POWER VSX BlaMka compression kernel for Argon2.
//!
//! Uses `core::simd::u64x2` row pairs and `simd_swizzle!` for cross-pair
//! lane exchange. The portable-simd expression keeps the source independent
//! of VSX intrinsic endianness conventions. Exact compiler lowering remains
//! target- and toolchain-specific generated-code evidence.
//!
//! # Vectorisation topology
//!
//! Per RFC 9106 §3.6 a P-round operates on 16 u64 words laid out as:
//!
//! ```text
//! v = [ a0 a1 a2 a3 | b0 b1 b2 b3 | c0 c1 c2 c3 | d0 d1 d2 d3 ]
//! ```
//!
//! Column step: `GB(a_i, b_i, c_i, d_i)` for `i ∈ 0..4` runs at 4-way
//! parallelism with each `u64x2` pair holding two of the four lanes
//! (a/b/c/d × {lo, hi}).
//!
//! # BlaMka multiply
//!
//! POWER8 has no doubleword vector multiply. `vmulouw` multiplies the odd
//! word of each doubleword, which is its low half in either byte order,
//! into that doubleword's 64-bit product. So one instruction gives
//! `lsb(a) · lsb(b)` for both lanes, and the lanes stay in vector registers.
//!
//! # Rotations
//!
//! Lane-wise u64 rotation uses `rotate_right`. Whether the compiler selects a
//! native vector rotate instruction is a generated-code property, not a source
//! contract.

#![cfg(target_arch = "powerpc64")]

use core::simd::u64x2;

use super::BLOCK_WORDS;

type Pair = [u64x2; 2];

/// POWER VSX BlaMka compression kernel.
///
/// # Safety
///
/// - `target_arch = "powerpc64"` enforced at compile time (module gate).
/// - The current CPU must support VSX and the POWER8 vector instructions.
///   Dispatch requires both capabilities.
/// - The three `[u64; BLOCK_WORDS]` buffers are fixed-size arrays.
#[target_feature(enable = "vsx,power8-vector")]
pub(super) unsafe fn compress_vsx(
  dst: &mut [u64; BLOCK_WORDS],
  x: &[u64; BLOCK_WORDS],
  y: &[u64; BLOCK_WORDS],
  xor_into: bool,
) {
  let mut r = [0u64; BLOCK_WORDS];
  let mut q = [0u64; BLOCK_WORDS];
  let mut i = 0usize;
  while i < BLOCK_WORDS {
    let next = i.strict_add(1);
    let xv = u64x2::from_array([x[i], x[next]]);
    let yv = u64x2::from_array([y[i], y[next]]);
    let rv = (xv ^ yv).to_array();
    r[i] = rv[0];
    r[next] = rv[1];
    q[i] = rv[0];
    q[next] = rv[1];
    i = i.strict_add(2);
  }

  // Row pass.
  let mut row = 0usize;
  while row < 8 {
    let base = row.strict_mul(16);
    let mut a: Pair = [load_pair(&q, base), load_pair(&q, base.strict_add(2))];
    let mut b: Pair = [load_pair(&q, base.strict_add(4)), load_pair(&q, base.strict_add(6))];
    let mut c: Pair = [load_pair(&q, base.strict_add(8)), load_pair(&q, base.strict_add(10))];
    let mut d: Pair = [load_pair(&q, base.strict_add(12)), load_pair(&q, base.strict_add(14))];

    p_round(&mut a, &mut b, &mut c, &mut d);

    store_pair(&mut q, base, a[0]);
    store_pair(&mut q, base.strict_add(2), a[1]);
    store_pair(&mut q, base.strict_add(4), b[0]);
    store_pair(&mut q, base.strict_add(6), b[1]);
    store_pair(&mut q, base.strict_add(8), c[0]);
    store_pair(&mut q, base.strict_add(10), c[1]);
    store_pair(&mut q, base.strict_add(12), d[0]);
    store_pair(&mut q, base.strict_add(14), d[1]);
    row = row.strict_add(1);
  }

  // Column pass.
  let mut col = 0usize;
  while col < 8 {
    let base = col.strict_mul(2);
    let mut a: Pair = [load_pair(&q, base), load_pair(&q, base.strict_add(16))];
    let mut b: Pair = [load_pair(&q, base.strict_add(32)), load_pair(&q, base.strict_add(48))];
    let mut c: Pair = [load_pair(&q, base.strict_add(64)), load_pair(&q, base.strict_add(80))];
    let mut d: Pair = [load_pair(&q, base.strict_add(96)), load_pair(&q, base.strict_add(112))];

    p_round(&mut a, &mut b, &mut c, &mut d);

    store_pair(&mut q, base, a[0]);
    store_pair(&mut q, base.strict_add(16), a[1]);
    store_pair(&mut q, base.strict_add(32), b[0]);
    store_pair(&mut q, base.strict_add(48), b[1]);
    store_pair(&mut q, base.strict_add(64), c[0]);
    store_pair(&mut q, base.strict_add(80), c[1]);
    store_pair(&mut q, base.strict_add(96), d[0]);
    store_pair(&mut q, base.strict_add(112), d[1]);
    col = col.strict_add(1);
  }

  // Final XOR with R, fused with dst store/xor.
  let mut i = 0usize;
  while i < BLOCK_WORDS {
    let next = i.strict_add(1);
    let qv = load_pair(&q, i);
    let rv = load_pair(&r, i);
    let f = (qv ^ rv).to_array();
    if xor_into {
      dst[i] ^= f[0];
      dst[next] ^= f[1];
    } else {
      dst[i] = f[0];
      dst[next] = f[1];
    }
    i = i.strict_add(2);
  }
}

#[inline(always)]
fn load_pair(buf: &[u64; BLOCK_WORDS], idx: usize) -> u64x2 {
  u64x2::from_array([buf[idx], buf[idx.strict_add(1)]])
}

#[inline(always)]
fn store_pair(buf: &mut [u64; BLOCK_WORDS], idx: usize, v: u64x2) {
  let a = v.to_array();
  buf[idx] = a[0];
  buf[idx.strict_add(1)] = a[1];
}

// ─── 4-way P-round ─────────────────────────────────────────────────────────

/// One BlaMka round: the column step, then the diagonal step.
///
/// # Safety
/// Calling outside a VSX and POWER8 vector function requires both features.
#[inline]
#[target_feature(enable = "vsx,power8-vector")]
fn p_round(a: &mut Pair, b: &mut Pair, c: &mut Pair, d: &mut Pair) {
  // Column step.
  gb(a, b, c, d);

  // Diagonalise: rotate b by 1, c by 2, d by 3 across the 4-lane row.
  let tb0 = b[0];
  let tb1 = b[1];
  b[0] = pair_a1_b0(tb0, tb1);
  b[1] = pair_b1_a0(tb0, tb1);

  c.swap(0, 1);

  let td0 = d[0];
  let td1 = d[1];
  d[0] = pair_b1_a0(td0, td1);
  d[1] = pair_a1_b0(td0, td1);

  // Diagonal step.
  gb(a, b, c, d);

  // Undo diagonalisation.
  let tb0 = b[0];
  let tb1 = b[1];
  b[0] = pair_b1_a0(tb0, tb1);
  b[1] = pair_a1_b0(tb0, tb1);

  c.swap(0, 1);

  let td0 = d[0];
  let td1 = d[1];
  d[0] = pair_a1_b0(td0, td1);
  d[1] = pair_b1_a0(td0, td1);
}

/// `simd_swizzle!(a, b, [1, 2])` = `[a[1], b[0]]` — the cross-pair
/// "low half of next lane" used by the b-rotation in diagonalise.
#[inline(always)]
fn pair_a1_b0(a: u64x2, b: u64x2) -> u64x2 {
  core::simd::simd_swizzle!(a, b, [1, 2])
}

/// `simd_swizzle!(a, b, [3, 0])` = `[b[1], a[0]]` — the cross-pair
/// "high half of previous lane" used by the b-rotation in diagonalise.
#[inline(always)]
fn pair_b1_a0(a: u64x2, b: u64x2) -> u64x2 {
  core::simd::simd_swizzle!(a, b, [3, 0])
}

// ─── 4-way BlaMka G ────────────────────────────────────────────────────────

/// The BlaMka G function on four columns at once.
///
/// # Safety
/// Calling outside a VSX and POWER8 vector function requires both features.
#[inline]
#[target_feature(enable = "vsx,power8-vector")]
fn gb(a: &mut Pair, b: &mut Pair, c: &mut Pair, d: &mut Pair) {
  // Step 1: a = a + b + 2·lsb(a)·lsb(b)
  let p0 = bla_mul(a[0], b[0]);
  let p1 = bla_mul(a[1], b[1]);
  a[0] = bla_add(a[0], b[0], p0);
  a[1] = bla_add(a[1], b[1], p1);
  d[0] = ror::<32>(d[0] ^ a[0]);
  d[1] = ror::<32>(d[1] ^ a[1]);

  // Step 2: c = c + d + 2·lsb(c)·lsb(d)
  let p0 = bla_mul(c[0], d[0]);
  let p1 = bla_mul(c[1], d[1]);
  c[0] = bla_add(c[0], d[0], p0);
  c[1] = bla_add(c[1], d[1], p1);
  b[0] = ror::<24>(b[0] ^ c[0]);
  b[1] = ror::<24>(b[1] ^ c[1]);

  // Step 3: a = a + b + 2·lsb(a)·lsb(b)
  let p0 = bla_mul(a[0], b[0]);
  let p1 = bla_mul(a[1], b[1]);
  a[0] = bla_add(a[0], b[0], p0);
  a[1] = bla_add(a[1], b[1], p1);
  d[0] = ror::<16>(d[0] ^ a[0]);
  d[1] = ror::<16>(d[1] ^ a[1]);

  // Step 4: c = c + d + 2·lsb(c)·lsb(d)
  let p0 = bla_mul(c[0], d[0]);
  let p1 = bla_mul(c[1], d[1]);
  c[0] = bla_add(c[0], d[0], p0);
  c[1] = bla_add(c[1], d[1], p1);
  b[0] = ror::<63>(b[0] ^ c[0]);
  b[1] = ror::<63>(b[1] ^ c[1]);
}

// ─── Micro-ops ─────────────────────────────────────────────────────────────

/// Lane-wise u64 right-rotate with a compile-time shift count.
#[inline(always)]
fn ror<const N: u32>(v: u64x2) -> u64x2 {
  const { assert!(N > 0 && N < 64) }
  let right = core::ops::Shr::shr(v, u64x2::splat(u64::from(N)));
  let left = core::ops::Shl::shl(v, u64x2::splat(u64::from(64u32.strict_sub(N))));
  core::ops::BitOr::bitor(right, left)
}

#[inline(always)]
fn bla_add(a: u64x2, b: u64x2, product: u64x2) -> u64x2 {
  simd_wrapping_add(simd_wrapping_add(a, b), product)
}

/// `2 · lsb(a) · lsb(b)` lane-wise: `vmulouw` gives each doubleword's
/// low-half product, and a doubleword add doubles it.
///
/// # Safety
/// Calling outside a VSX and POWER8 vector function requires both features.
#[inline]
#[target_feature(enable = "vsx,power8-vector")]
fn bla_mul(a: u64x2, b: u64x2) -> u64x2 {
  let product: u64x2;
  // SAFETY: `vmulouw` reads two vector registers and writes one. It touches no memory, stack,
  // or condition register. The function's target features include the POWER8 vector
  // instructions.
  unsafe {
    core::arch::asm!(
      "vmulouw {product}, {a}, {b}",
      a = in(vreg) a,
      b = in(vreg) b,
      product = lateout(vreg) product,
      options(nomem, nostack, pure, preserves_flags),
    );
  }
  simd_wrapping_add(product, product)
}

#[inline(always)]
fn simd_wrapping_add(a: u64x2, b: u64x2) -> u64x2 {
  core::ops::Add::add(a, b)
}
