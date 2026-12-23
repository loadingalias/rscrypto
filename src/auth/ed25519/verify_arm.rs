//! Strict Ed25519 verification on AArch64. All inputs are public.
//!
//! Multiply the equation by an odd v below L. This preserves equality even for mixed-order points.
//! Replace vh by ±u modulo 8L. Only the basepoint scalar uses reduction modulo L.
//! Scan the two halves of vs together with u and v. Split the digits after recoding to retain carries.

use core::arch::asm;

use super::{
  field::FieldElement,
  point::{EDWARDS_D2, ExtendedPoint},
  scalar,
};

#[path = "basepoint_odd.rs"]
#[rustfmt::skip]
mod table;


/// Four little-endian words in [0, 2p), where p = 2^255 - 19.
/// Both 0 and p encode zero. No operation needs a canonical representative.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Fe([u64; 4]);

// Fold r4..r7 into r0..r3 with 2^256 = 38 modulo p. The result is below 39 times 2^256.
// The last fold adds at most 77 times 19 to the low 255 bits. The result stays below 2p.
macro_rules! reduce {
  () => {
    "
    mov {k}, #38
    umulh {t0}, {r4}, {k}
    mul {r4}, {r4}, {k}
    umulh {t1}, {r5}, {k}
    mul {r5}, {r5}, {k}
    umulh {t2}, {r6}, {k}
    mul {r6}, {r6}, {k}
    umulh {t3}, {r7}, {k}
    mul {r7}, {r7}, {k}
    adds {r0}, {r0}, {r4}
    adcs {r1}, {r1}, {r5}
    adcs {r2}, {r2}, {r6}
    adcs {r3}, {r3}, {r7}
    adc {t3}, {t3}, xzr
    adds {r1}, {r1}, {t0}
    adcs {r2}, {r2}, {t1}
    adcs {r3}, {r3}, {t2}
    adc {t3}, {t3}, xzr
    extr {t0}, {t3}, {r3}, #63
    mov {k}, #19
    and {r3}, {r3}, #0x7fffffffffffffff
    mul {t0}, {t0}, {k}
    adds {r0}, {r0}, {t0}
    adcs {r1}, {r1}, xzr
    adcs {r2}, {r2}, xzr
    adc {r3}, {r3}, xzr
  "
  };
}

impl Fe {
  const ZERO: Self = Self([0; 4]);
  const ONE: Self = Self([1, 0, 0, 0]);

  fn from_field(a: &FieldElement) -> Self {
    let [a, b, c, d, e] = *a.normalize().limbs();
    Self([
      a | (b << 51),
      (b >> 13) | (c << 38),
      (c >> 26) | (d << 25),
      (d >> 39) | (e << 12),
    ])
  }

  #[inline(always)]
  fn mul(self, b: Self) -> Self {
    let [a0, a1, a2, a3] = self.0;
    let [b0, b1, b2, b3] = b.0;
    let (r0, r1, r2, r3);
    // SAFETY: Base AArch64 integer instructions use only registers and flags. Every scratch
    // register is an early output. Each row adds the low halves, then the high halves.
    // The product after row i fits in 5+i words, including the last carry.
    unsafe {
      asm!("
        mul {r0}, {a0}, {b0}
        umulh {r1}, {a0}, {b0}
        mul {t0}, {a1}, {b0}
        umulh {r2}, {a1}, {b0}
        mul {t1}, {a2}, {b0}
        umulh {r3}, {a2}, {b0}
        mul {t2}, {a3}, {b0}
        umulh {r4}, {a3}, {b0}
        adds {r1}, {r1}, {t0}
        adcs {r2}, {r2}, {t1}
        adcs {r3}, {r3}, {t2}
        adc {r4}, {r4}, xzr
        mul {t0}, {a0}, {b1}
        mul {t1}, {a1}, {b1}
        mul {t2}, {a2}, {b1}
        mul {t3}, {a3}, {b1}
        adds {r1}, {r1}, {t0}
        adcs {r2}, {r2}, {t1}
        adcs {r3}, {r3}, {t2}
        adcs {r4}, {r4}, {t3}
        cset {r5}, cs
        umulh {t0}, {a0}, {b1}
        umulh {t1}, {a1}, {b1}
        umulh {t2}, {a2}, {b1}
        umulh {t3}, {a3}, {b1}
        adds {r2}, {r2}, {t0}
        adcs {r3}, {r3}, {t1}
        adcs {r4}, {r4}, {t2}
        adc {r5}, {r5}, {t3}
        mul {t0}, {a0}, {b2}
        mul {t1}, {a1}, {b2}
        mul {t2}, {a2}, {b2}
        mul {t3}, {a3}, {b2}
        adds {r2}, {r2}, {t0}
        adcs {r3}, {r3}, {t1}
        adcs {r4}, {r4}, {t2}
        adcs {r5}, {r5}, {t3}
        cset {r6}, cs
        umulh {t0}, {a0}, {b2}
        umulh {t1}, {a1}, {b2}
        umulh {t2}, {a2}, {b2}
        umulh {t3}, {a3}, {b2}
        adds {r3}, {r3}, {t0}
        adcs {r4}, {r4}, {t1}
        adcs {r5}, {r5}, {t2}
        adc {r6}, {r6}, {t3}
        mul {t0}, {a0}, {b3}
        mul {t1}, {a1}, {b3}
        mul {t2}, {a2}, {b3}
        mul {t3}, {a3}, {b3}
        adds {r3}, {r3}, {t0}
        adcs {r4}, {r4}, {t1}
        adcs {r5}, {r5}, {t2}
        adcs {r6}, {r6}, {t3}
        cset {r7}, cs
        umulh {t0}, {a0}, {b3}
        umulh {t1}, {a1}, {b3}
        umulh {t2}, {a2}, {b3}
        umulh {t3}, {a3}, {b3}
        adds {r4}, {r4}, {t0}
        adcs {r5}, {r5}, {t1}
        adcs {r6}, {r6}, {t2}
        adc {r7}, {r7}, {t3}
        ", reduce!(),
        a0 = in(reg) a0, a1 = in(reg) a1, a2 = in(reg) a2, a3 = in(reg) a3,
        b0 = in(reg) b0, b1 = in(reg) b1, b2 = in(reg) b2, b3 = in(reg) b3,
        r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2, r3 = out(reg) r3,
        r4 = out(reg) _, r5 = out(reg) _, r6 = out(reg) _, r7 = out(reg) _,
        t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _, k = out(reg) _,
        options(nomem, nostack, pure),
      );
    }
    Self([r0, r1, r2, r3])
  }

  #[inline(always)]
  fn square(self) -> Self {
    let [a, b, c, d] = self.0;
    let (r0, r1, r2, r3);
    // SAFETY: Base AArch64 integer instructions use only registers and flags. All scratch
    // registers are early outputs. The six cross products fit in r1..r6 before doubling.
    // The shifted sum and the four diagonal squares give the full eight-word square.
    unsafe {
      asm!("
        mul {r1}, {a}, {b}
        umulh {r2}, {a}, {b}
        mul {t0}, {a}, {c}
        umulh {r3}, {a}, {c}
        mul {t1}, {a}, {d}
        umulh {r4}, {a}, {d}
        mul {t2}, {b}, {c}
        umulh {t3}, {b}, {c}
        mul {r5}, {c}, {d}
        umulh {r6}, {c}, {d}
        adds {r2}, {r2}, {t0}
        adcs {r3}, {r3}, {t1}
        adc {r4}, {r4}, xzr
        mul {t0}, {b}, {d}
        umulh {t1}, {b}, {d}
        adds {r3}, {r3}, {t2}
        adcs {r4}, {r4}, {t3}
        adcs {r5}, {r5}, xzr
        adc {r6}, {r6}, xzr
        adds {r4}, {r4}, {t0}
        adcs {r5}, {r5}, {t1}
        adc {r6}, {r6}, xzr
        mul {r0}, {a}, {a}
        umulh {t0}, {a}, {a}
        mul {t1}, {b}, {b}
        umulh {t2}, {b}, {b}
        mul {t3}, {c}, {c}
        umulh {k}, {c}, {c}
        mul {v}, {d}, {d}
        umulh {r7}, {d}, {d}
        lsr {w}, {r6}, #63
        extr {r6}, {r6}, {r5}, #63
        extr {r5}, {r5}, {r4}, #63
        extr {r4}, {r4}, {r3}, #63
        extr {r3}, {r3}, {r2}, #63
        extr {r2}, {r2}, {r1}, #63
        adds {r1}, {t0}, {r1}, lsl #1
        adcs {r2}, {r2}, {t1}
        adcs {r3}, {r3}, {t2}
        adcs {r4}, {r4}, {t3}
        adcs {r5}, {r5}, {k}
        adcs {r6}, {r6}, {v}
        adc {r7}, {r7}, {w}
        ", reduce!(),
        a = in(reg) a, b = in(reg) b, c = in(reg) c, d = in(reg) d,
        r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2, r3 = out(reg) r3,
        r4 = out(reg) _, r5 = out(reg) _, r6 = out(reg) _, r7 = out(reg) _,
        t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _, k = out(reg) _, v = out(reg) _, w = out(reg) _,
        options(nomem, nostack, pure),
      );
    }
    Self([r0, r1, r2, r3])
  }

  #[inline(always)]
  fn add(self, rhs: Self) -> Self {
    let [a, b, c, d] = self.0;
    let (a, k) = a.overflowing_add(rhs.0[0]);
    let (b, k) = b.carrying_add(rhs.0[1], k);
    let (c, k) = c.carrying_add(rhs.0[2], k);
    let (d, k) = d.carrying_add(rhs.0[3], k);
    // Fold bits 255 and 256. The correction is at most 57.
    let high = (u64::from(k) << 1) | (d >> 63);
    let d = d & (u64::MAX >> 1);
    let (a, k) = a.overflowing_add(high.wrapping_mul(19));
    let (b, k) = b.overflowing_add(u64::from(k));
    let (c, k) = c.overflowing_add(u64::from(k));
    Self([a, b, c, d.wrapping_add(u64::from(k))])
  }

  #[inline(always)]
  fn sub(self, rhs: Self) -> Self {
    let [a, b, c, d] = self.0;
    let (a, k) = a.overflowing_sub(rhs.0[0]);
    let (b, k) = b.borrowing_sub(rhs.0[1], k);
    let (c, k) = c.borrowing_sub(rhs.0[2], k);
    let (d, k) = d.borrowing_sub(rhs.0[3], k);
    // A borrow added 2^256. Remove 38 to leave exactly 2p plus the difference.
    let (a, k) = a.overflowing_sub(if k { 38 } else { 0 });
    let (b, k) = b.overflowing_sub(u64::from(k));
    let (c, k) = c.overflowing_sub(u64::from(k));
    Self([a, b, c, d.wrapping_sub(u64::from(k))])
  }

  fn is_zero(self) -> bool {
    self == Self::ZERO || self.0 == [u64::MAX - 18, u64::MAX, u64::MAX, u64::MAX >> 1]
  }
}

/// Completed Edwards coordinates. Defer the products until the next operation.
/// Doubling needs only X = EF, Y = GH and Z = FG. Addition also needs T = EH.
struct Point {
  e: Fe,
  f: Fe,
  g: Fe,
  h: Fe,
}

impl Point {
  const IDENTITY: Self = Self {
    e: Fe::ZERO,
    f: Fe::ONE,
    g: Fe::ONE,
    h: Fe::ONE,
  };

  // dbl-2008-hwcd with all four factors negated. Their pairwise products stay the same.
  fn double(&self) -> Self {
    let x = self.e.mul(self.f);
    let y = self.g.mul(self.h);
    let z = self.f.mul(self.g);
    let a = x.square();
    let b = y.square();
    let zz = z.square();
    let h = a.add(b);
    let e = h.sub(x.add(y).square());
    let g = a.sub(b);
    let f = g.add(zz.add(zz));
    Self { e, f, g, h }
  }

  #[inline(always)]
  fn extended(&self) -> [Fe; 4] {
    [
      self.e.mul(self.f),
      self.g.mul(self.h),
      self.f.mul(self.g),
      self.e.mul(self.h),
    ]
  }

  fn add(&self, p: &[Fe; 3], z2: Option<&Fe>, neg: bool) -> Self {
    Self::add_extended(&self.extended(), p, z2, neg)
  }

  fn add_extended([x, y, z, xy]: &[Fe; 4], [minus, plus, t]: &[Fe; 3], z2: Option<&Fe>, neg: bool) -> Self {
    // Negating the addend swaps Y-X with Y+X and changes the sign of 2dT.
    // Swap F and G below to account for that sign.
    let (minus, plus) = if neg { (plus, minus) } else { (minus, plus) };
    let a = y.sub(*x).mul(*minus);
    let b = y.add(*x).mul(*plus);
    let c = xy.mul(*t);
    let d = z2.map_or_else(|| z.add(*z), |z2| z.mul(*z2));
    let e = b.sub(a);
    let f = d.sub(c);
    let g = d.add(c);
    let h = b.add(a);
    let (f, g) = if neg { (g, f) } else { (f, g) };
    Self { e, f, g, h }
  }

  // For Z != 0, Y = Z exactly when H = F.
  fn is_identity(&self) -> bool {
    self.e.mul(self.f).is_zero() && self.h.sub(self.f).is_zero() && !self.f.mul(self.g).is_zero()
  }
}

/// Cache Y-X, Y+X, 2dT and 2Z for the odd multiples from P through 15P.
fn odd(point: &ExtendedPoint) -> [([Fe; 3], Fe); 8] {
  let (x, y, z, t) = point.components();
  let mut acc = [x, y, z, t].map(Fe::from_field);
  let d2 = Fe::from_field(&EDWARDS_D2);
  let cache = |[x, y, z, t]: [Fe; 4]| ([y.sub(x), y.add(x), t.mul(d2)], z.add(z));
  let (first, z) = cache(acc);
  let (p2, z2) = cache(Point::add_extended(&acc, &first, Some(&z), false).extended());
  core::array::from_fn(|i| {
    if i == 0 {
      return (first, z);
    }
    acc = Point::add_extended(&acc, &p2, Some(&z2), false).extended();
    cache(acc)
  })
}

pub(super) fn verify(s: &scalar::Scalar, h: &scalar::Scalar, a: &ExtendedPoint, r: &ExtendedPoint) -> Option<bool> {
  let (u, v, negative) = scalar::short_challenge(h)?;
  let s = scalar::non_adjacent_form(&scalar::to_bytes(&scalar::mul_mod(s, &v)), 8);
  let u = scalar::non_adjacent_form(&scalar::to_bytes(&u), 5);
  let v = scalar::non_adjacent_form(&scalar::to_bytes(&v), 5);
  let a_table = odd(a);
  let r_table = odd(r);
  let mut acc = Point::IDENTITY;
  let top = u[128..=192].iter().rposition(|&d| d != 0).unwrap_or(0).strict_add(128);
  let index = |d: i8| usize::from(d.unsigned_abs() >> 1);
  for i in (0..=top).rev() {
    let (low, high) = if i < 128 { (s[i], s[i.strict_add(128)]) } else { (0, 0) };
    acc = acc.double();
    if low != 0 {
      acc = acc.add(&table::LOW[index(low)], None, low < 0);
    }
    if high != 0 {
      acc = acc.add(&table::HIGH[index(high)], None, high < 0);
    }
    if u[i] != 0 {
      let (p, z) = &a_table[index(u[i])];
      acc = acc.add(p, Some(z), (u[i] > 0) ^ negative);
    }
    if v[i] != 0 {
      let (p, z) = &r_table[index(v[i])];
      acc = acc.add(p, Some(z), v[i] > 0);
    }
  }
  Some(acc.is_identity())
}

#[cfg(test)]
mod tests {
  use num_bigint::BigUint;

  use super::{EDWARDS_D2, ExtendedPoint, Fe, scalar, table, verify};
  use crate::Sha512;

  #[test]
  fn field_carries_match_integer_arithmetic() {
    let p = (BigUint::from(1u8) << 255usize) - 19u8;
    let twice = &p << 1usize;
    let integer = |x: Fe| BigUint::from_bytes_le(&scalar::to_bytes(&x.0));
    let check = |result: Fe, expected: BigUint| {
      let n = integer(result);
      assert!(n < twice);
      assert_eq!(result.is_zero(), expected == BigUint::ZERO);
      assert_eq!(n % &p, expected);
    };
    let max = u64::MAX;
    let inputs = [
      Fe::ZERO,
      Fe::ONE,
      Fe([max, max, max, 0]),
      Fe([0, 0, 0, 1]),
      Fe([max - 19, max, max, max >> 1]),
      Fe([max - 18, max, max, max >> 1]),
      Fe([0, 0, 0, 1 << 63]),
      Fe([max - 38, max, max, max]),
    ];
    for a in inputs {
      let x = integer(a);
      check(a.square(), (&x * &x) % &p);
      for b in inputs {
        let y = integer(b);
        check(a.mul(b), (&x * &y) % &p);
        check(a.add(b), (&x + &y) % &p);
        check(a.sub(b), (&x + &twice - &y) % &p);
      }
    }
  }

  #[test]
  fn both_basepoint_windows_match_portable_multiplication() {
    for (offset, rows) in [(0, &table::LOW), (16, &table::HIGH)] {
      for (digit, row) in (1u8..).step_by(2).zip(rows) {
        let mut s = [0u8; 32];
        s[offset] = digit;
        let (x, y) = ExtendedPoint::scalar_mul_basepoint(&s)
          .to_affine()
          .expect("basepoint multiple");
        for (coordinate, expected) in row.iter().zip([y.sub(&x), y.add(&x), x.mul(&y).mul(&EDWARDS_D2)]) {
          assert_eq!(
            scalar::to_bytes(&coordinate.0),
            expected.to_bytes(),
            "offset {offset}, digit {digit}"
          );
        }
      }
    }
  }

  #[test]
  fn short_equation_preserves_the_torsion_component() {
    let torsion = ExtendedPoint::from_bytes(&super::super::SMALL_ORDER_ENCODINGS[1]).expect("order eight");
    let a = ExtendedPoint::basepoint().add(&torsion);
    let s = [u64::MAX, u64::MAX, u64::MAX, (1u64 << 60) - 1];
    let sb = ExtendedPoint::scalar_mul_basepoint(&scalar::to_bytes(&s));
    for i in 0..64u8 {
      let h = scalar::reduce_bytes_mod_order(&Sha512::digest(&[i]));
      let r = sb.add(&a.scalar_mul(&scalar::to_bytes(&h)).neg());
      assert_eq!(verify(&s, &h, &a, &r), Some(true));
      assert_eq!(verify(&s, &h, &a, &r.add(&torsion)), Some(false));
    }
  }
}
