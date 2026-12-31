//! AEAD framing, dispatch, and accelerated Poly1305 backends.
//!
//! Block arithmetic on the key and the accumulator wraps: the limb bounds exclude overflow,
//! and a checked operation would branch on the secret values.

use crate::{
  aead::targets::{AeadPrimitive, select_backend},
  platform::{Arch, Caps},
  traits::ct,
};

use crate::backend::poly1305::State;
#[cfg(any(
  all(target_arch = "x86_64", target_feature = "sse2"),
  target_arch = "aarch64",
  all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ),
  all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")),
  all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")),
  all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::backend::poly1305::{FULL_BLOCK_HIBIT, LIMB_MASK, load_u32_le};
#[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
const RISCV64_PAR4_MIN: u64 = 4096;

#[cfg(any(
  target_arch = "aarch64",
  all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ),
  all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")),
  all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")),
  all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn low_u32(value: u64) -> u32 {
  let [b0, b1, b2, b3, _, _, _, _] = value.to_le_bytes();
  u32::from_le_bytes([b0, b1, b2, b3])
}

#[cfg(any(
  all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ),
  all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")),
  all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")),
  all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn add_limb_product(accumulator: u64, left: u32, right: u32) -> u64 {
  accumulator.wrapping_add(u64::from(left).wrapping_mul(u64::from(right)))
}

#[cfg(all(
  any(
    all(target_arch = "powerpc64", target_endian = "little"),
    target_arch = "riscv64",
    target_arch = "s390x"
  ),
  feature = "nightly",
  not(feature = "portable-only")
))]
#[inline]
fn compute_block_scalar_reduction(
  state: &mut State,
  block: &[u8; 16],
  partial: bool,
  mut sum4_mul: impl FnMut([u32; 4], [u32; 4]) -> u64,
) {
  let hibit = if partial { 0 } else { FULL_BLOCK_HIBIT };

  let r0 = state.r[0];
  let r1 = state.r[1];
  let r2 = state.r[2];
  let r3 = state.r[3];
  let r4 = state.r[4];

  let s1 = r1.wrapping_mul(5);
  let s2 = r2.wrapping_mul(5);
  let s3 = r3.wrapping_mul(5);
  let s4 = r4.wrapping_mul(5);

  let mut h0 = state.h[0];
  let mut h1 = state.h[1];
  let mut h2 = state.h[2];
  let mut h3 = state.h[3];
  let mut h4 = state.h[4];

  h0 = h0.wrapping_add(load_u32_le(&block[0..4]) & LIMB_MASK);
  h1 = h1.wrapping_add((load_u32_le(&block[3..7]) >> 2) & LIMB_MASK);
  h2 = h2.wrapping_add((load_u32_le(&block[6..10]) >> 4) & LIMB_MASK);
  h3 = h3.wrapping_add((load_u32_le(&block[9..13]) >> 6) & LIMB_MASK);
  h4 = h4.wrapping_add((load_u32_le(&block[12..16]) >> 8) | hibit);

  let d0 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r0, s4, s3, s2]), h4, s1);
  let mut d1 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r1, r0, s4, s3]), h4, s2);
  let mut d2 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r2, r1, r0, s4]), h4, s3);
  let mut d3 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r3, r2, r1, r0]), h4, s4);
  let mut d4 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r4, r3, r2, r1]), h4, r0);

  let mut c = low_u32(d0 >> 26);
  h0 = low_u32(d0) & LIMB_MASK;
  d1 = d1.wrapping_add(u64::from(c));

  c = low_u32(d1 >> 26);
  h1 = low_u32(d1) & LIMB_MASK;
  d2 = d2.wrapping_add(u64::from(c));

  c = low_u32(d2 >> 26);
  h2 = low_u32(d2) & LIMB_MASK;
  d3 = d3.wrapping_add(u64::from(c));

  c = low_u32(d3 >> 26);
  h3 = low_u32(d3) & LIMB_MASK;
  d4 = d4.wrapping_add(u64::from(c));

  c = low_u32(d4 >> 26);
  h4 = low_u32(d4) & LIMB_MASK;
  h0 = h0.wrapping_add(c.wrapping_mul(5));

  c = h0 >> 26;
  h0 &= LIMB_MASK;
  h1 = h1.wrapping_add(c);

  state.h = [h0, h1, h2, h3, h4];
}

#[inline]
fn current_caps() -> Caps {
  cfg_select! {
    feature = "std" => crate::platform::caps(),
    _ => crate::platform::caps_static(),
  }
}

/// The one-block kernel of the backend that `select_backend` chooses.
#[derive(Clone, Copy)]
enum BlockKernel {
  Portable,
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  WasmSimd128,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx512,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx2,
  #[cfg(target_arch = "aarch64")]
  Aarch64Neon,
  #[cfg(all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ))]
  PowerVector,
  #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
  S390xVector,
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  Riscv64Vector,
}

impl BlockKernel {
  #[inline]
  fn select(primitive: AeadPrimitive) -> Self {
    match select_backend(primitive, Arch::current(), current_caps()) {
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      crate::aead::targets::AeadBackend::WasmSimd128 => Self::WasmSimd128,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      crate::aead::targets::AeadBackend::X86Avx512 => Self::X86Avx512,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      crate::aead::targets::AeadBackend::X86Avx2 => Self::X86Avx2,
      #[cfg(target_arch = "aarch64")]
      crate::aead::targets::AeadBackend::Aarch64Neon => Self::Aarch64Neon,
      #[cfg(all(
        target_arch = "powerpc64",
        feature = "nightly",
        not(feature = "portable-only"),
        target_endian = "little"
      ))]
      crate::aead::targets::AeadBackend::PowerVector => Self::PowerVector,
      #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
      crate::aead::targets::AeadBackend::S390xVector => Self::S390xVector,
      #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
      crate::aead::targets::AeadBackend::Riscv64Vector => Self::Riscv64Vector,
      _ => Self::Portable,
    }
  }

  /// Absorb `segment` into `state` and zero-pad its final partial block. Each
  /// arm passes its block function as a type, so every block calls it directly.
  #[inline]
  fn update(self, state: &mut State, segment: &[u8]) {
    match self {
      Self::Portable => state.update_padded_segment(segment, State::compute_block_portable),
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Self::WasmSimd128 => state.update_padded_segment(segment, wasm_simd128::compute_block),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512 => state.update_padded_segment(segment, x86_avx512::compute_block),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => state.update_padded_segment(segment, x86_avx2::compute_block),
      #[cfg(target_arch = "aarch64")]
      Self::Aarch64Neon => state.update_padded_segment(segment, aarch64_neon::compute_block),
      #[cfg(all(
        target_arch = "powerpc64",
        feature = "nightly",
        not(feature = "portable-only"),
        target_endian = "little"
      ))]
      Self::PowerVector => state.update_padded_segment(segment, power_vsx::compute_block),
      #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
      Self::S390xVector => state.update_padded_segment(segment, s390x_vector::compute_block),
      #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
      Self::Riscv64Vector => state.update_padded_segment(segment, riscv64_vector::compute_block),
    }
  }
}

/// The Poly1305 state of one AEAD message under one kernel. It absorbs the
/// zero-padded AAD, then the zero-padded text in ordered ranges, then the
/// length block. Every range but the last of the AAD or the text holds whole
/// 16-byte blocks.
pub(crate) trait AeadKernel {
  /// Absorb the next range and zero-pad its final partial block.
  fn update(&mut self, range: &[u8]);

  /// Absorb the length block and return the tag. The state is then spent, and
  /// its owner clears it on drop.
  fn finish(&mut self, lengths: super::AeadByteLengths) -> [u8; 16];
}

/// RFC 8439 Poly1305 over one AEAD message, after its AAD.
///
/// It borrows the kernel state from the frame that selected the kernel. So
/// the state exists once, in that frame, and no call moves or copies it.
pub(crate) struct AeadMac<'a, K> {
  kernel: &'a mut K,
  lengths: super::AeadByteLengths,
}

impl<K: AeadKernel> AeadMac<'_, K> {
  /// Absorb the next text range and zero-pad its final partial block.
  #[inline]
  pub(crate) fn update(&mut self, text: &[u8]) {
    self.kernel.update(text);
  }

  /// Absorb the length block and return the tag.
  #[inline]
  pub(crate) fn finish(self) -> [u8; 16] {
    self.kernel.finish(self.lengths)
  }
}

/// Work over the Poly1305 state of one AEAD message, for every kernel.
pub(crate) trait WithAeadMac {
  type Output;

  fn run<K: AeadKernel>(self, mac: AeadMac<'_, K>) -> Self::Output;
}

/// Work that absorbs one whole text and returns its tag.
pub(crate) struct OneShot<'a>(pub(crate) &'a [u8]);

impl WithAeadMac for OneShot<'_> {
  type Output = [u8; 16];

  #[inline]
  fn run<K: AeadKernel>(self, mut mac: AeadMac<'_, K>) -> [u8; 16] {
    mac.update(self.0);
    mac.finish()
  }
}

/// Build a kernel state with `new` in this frame, absorb `aad`, and run `work` over it.
///
/// Out of line on purpose: each kernel's state then has its own frame, and the
/// selecting frame holds none. Inlined, LLVM kept every kernel's state in one
/// frame: 880 bytes for the RISC-V tag, against 1,024 bytes for the whole seal.
#[inline(never)]
fn run<K: AeadKernel, W: WithAeadMac>(
  new: impl FnOnce() -> K,
  aad: &[u8],
  lengths: super::AeadByteLengths,
  work: W,
) -> W::Output {
  let mut kernel = new();
  kernel.update(aad);
  work.run(AeadMac {
    kernel: &mut kernel,
    lengths,
  })
}

/// Run `work` over the Poly1305 state of a message of `aad` and `text_len`
/// text bytes under the one-time `key`, after its AAD.
///
/// The kernel is chosen once, for the lengths of the whole message, so a
/// message fed in ranges takes the kernel of the same message fed at once.
#[inline]
pub(crate) fn with_aead_mac<W: WithAeadMac>(
  primitive: AeadPrimitive,
  key: &[u8; 32],
  aad: &[u8],
  text_len: usize,
  work: W,
) -> W::Output {
  let lengths = super::AeadByteLengths::from_usize(aad.len(), text_len);
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  {
    use crate::platform::caps::x86;
    // The eight-lane IFMA kernel takes text of at least `AVX512_IFMA_MIN_TEXT` bytes, two
    // 128-byte groups; shorter text keeps the four-lane kernel, whose setup is cheaper.
    if text_len >= AVX512_IFMA_MIN_TEXT && current_caps().has(x86::AVX512F.union(x86::AVX512IFMA)) {
      return run(|| avx512_ifma::Aead::new(key), aad, lengths, work);
    }
    if lengths.total_at_least(64) && current_caps().has(x86::AVX2) {
      // SAFETY: this branch verifies AVX2 before it builds the x86-64 parallel kernel.
      return run(|| unsafe { avx2_par4::Aead::new(key) }, aad, lengths, work);
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    use crate::platform::caps::aarch64;
    if lengths.total_at_least(64) && current_caps().has(aarch64::NEON) {
      return run(|| aarch64_neon::AeadPar4::new(key), aad, lengths, work);
    }
  }
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  {
    use crate::platform::caps::riscv;
    if lengths.total_at_least(RISCV64_PAR4_MIN) && current_caps().has(riscv::V) {
      return run(|| riscv64_vector::Aead::new(key), aad, lengths, work);
    }
  }
  let kernel = BlockKernel::select(primitive);
  run(
    || Blocks {
      state: State::new(key),
      kernel,
    },
    aad,
    lengths,
    work,
  )
}

/// [`with_aead_mac`] on the scalar 64-bit chains.
#[cfg(all(
  feature = "chacha20poly1305",
  target_arch = "x86_64",
  target_feature = "sse2",
  not(feature = "portable-only")
))]
#[inline]
pub(crate) fn with_scalar_aead_mac<W: WithAeadMac>(key: &[u8; 32], aad: &[u8], text_len: usize, work: W) -> W::Output {
  run(
    || crate::backend::poly1305::Scalar64::new(key),
    aad,
    super::AeadByteLengths::from_usize(aad.len(), text_len),
    work,
  )
}

/// The portable state with the one-block kernel that `select_backend` chooses.
struct Blocks {
  state: State,
  kernel: BlockKernel,
}

impl AeadKernel for Blocks {
  #[inline]
  fn update(&mut self, range: &[u8]) {
    self.kernel.update(&mut self.state, range);
  }

  #[inline]
  fn finish(&mut self, lengths: super::AeadByteLengths) -> [u8; 16] {
    let mut length_block = lengths.to_le_bytes_block();
    self.kernel.update(&mut self.state, &length_block);
    ct::zeroize(&mut length_block);
    self.state.tag()
  }
}

#[cfg(all(
  feature = "chacha20poly1305",
  target_arch = "x86_64",
  target_feature = "sse2",
  not(feature = "portable-only")
))]
impl AeadKernel for crate::backend::poly1305::Scalar64 {
  #[inline]
  fn update(&mut self, range: &[u8]) {
    self.update_padded::<true>(range);
  }

  #[inline]
  fn finish(&mut self, lengths: super::AeadByteLengths) -> [u8; 16] {
    self.absorb_blocks(&[lengths.to_le_bytes_block()]);
    self.tag()
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl AeadKernel for avx512_ifma::Aead {
  #[inline]
  fn update(&mut self, range: &[u8]) {
    // SAFETY: `with_aead_mac` builds this kernel only after it verifies AVX-512F and AVX-512 IFMA.
    unsafe { avx512_ifma::Aead::update(self, range) }
  }

  #[inline]
  fn finish(&mut self, lengths: super::AeadByteLengths) -> [u8; 16] {
    avx512_ifma::Aead::finish(self, lengths)
  }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl AeadKernel for avx2_par4::Aead {
  #[inline]
  fn update(&mut self, range: &[u8]) {
    // SAFETY: the constructor of this kernel requires AVX2, so the kernel exists only where AVX2 runs.
    unsafe { self.update_padded(range) }
  }

  #[inline]
  fn finish(&mut self, lengths: super::AeadByteLengths) -> [u8; 16] {
    // SAFETY: as in `update`.
    unsafe { avx2_par4::Aead::finish(self, lengths) }
  }
}

#[cfg(target_arch = "aarch64")]
impl AeadKernel for aarch64_neon::AeadPar4 {
  #[inline]
  fn update(&mut self, range: &[u8]) {
    self.update_padded_segment(range);
  }

  #[inline]
  fn finish(&mut self, lengths: super::AeadByteLengths) -> [u8; 16] {
    self.finalize(lengths)
  }
}

#[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
impl AeadKernel for riscv64_vector::Aead {
  #[inline]
  fn update(&mut self, range: &[u8]) {
    self.update_padded(range);
  }

  #[inline]
  fn finish(&mut self, lengths: super::AeadByteLengths) -> [u8; 16] {
    riscv64_vector::Aead::finish(self, lengths)
  }
}

#[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "sse2")))]
#[inline(always)]
fn fivefold_limb(limb: u32) -> u32 {
  const MAX_UNSCALED: u32 = 858_993_459;
  debug_assert!(limb <= MAX_UNSCALED);

  let product = u64::from(limb).wrapping_mul(5);
  let [b0, b1, b2, b3, _, _, _, _] = product.to_le_bytes();
  u32::from_le_bytes([b0, b1, b2, b3])
}

#[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "sse2")))]
#[inline(always)]
fn narrow_limb(value: u64) -> u32 {
  debug_assert_eq!(value >> u32::BITS, 0);
  let [b0, b1, b2, b3, _, _, _, _] = value.to_le_bytes();
  u32::from_le_bytes([b0, b1, b2, b3])
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
/// Absorbs one Poly1305 block with the x86-64 AVX2 multiplier.
///
/// # Safety
///
/// The current CPU must support AVX2. `state` must satisfy the internal clamped-key and reduced-accumulator limb
/// bounds established by `State::new` and the Poly1305 block kernels.
unsafe fn compute_block_x86_avx2(state: &mut State, block: &[u8; 16], partial: bool) {
  use core::arch::x86_64::{__m256i, _mm256_mul_epu32, _mm256_setr_epi32, _mm256_storeu_si256};
  use core::ptr::NonNull;

  #[inline(always)]
  fn sum4_mul(lhs: [u32; 4], rhs: [u32; 4]) -> u64 {
    let mut lanes = [0u64; 4];
    let destination = NonNull::from(&mut lanes).cast::<__m256i>().as_ptr();

    // SAFETY: this helper is called only from the enclosing AVX2 kernel. `destination` retains the provenance of
    // the writable 32-byte `lanes` array, and `_mm256_storeu_si256` permits its 8-byte alignment.
    unsafe {
      let a = _mm256_setr_epi32(
        lhs[0].cast_signed(),
        0,
        lhs[1].cast_signed(),
        0,
        lhs[2].cast_signed(),
        0,
        lhs[3].cast_signed(),
        0,
      );
      let b = _mm256_setr_epi32(
        rhs[0].cast_signed(),
        0,
        rhs[1].cast_signed(),
        0,
        rhs[2].cast_signed(),
        0,
        rhs[3].cast_signed(),
        0,
      );
      let products = _mm256_mul_epu32(a, b);
      _mm256_storeu_si256(destination, products);
    }

    let sum = u128::from(lanes[0])
      .wrapping_add(u128::from(lanes[1]))
      .wrapping_add(u128::from(lanes[2]))
      .wrapping_add(u128::from(lanes[3]));
    debug_assert!(sum <= u128::from(u64::MAX));
    let [b0, b1, b2, b3, b4, b5, b6, b7, _, _, _, _, _, _, _, _] = sum.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
  }

  #[inline(always)]
  fn sum5_mul(lhs: [u32; 5], rhs: [u32; 5]) -> u64 {
    let [l0, l1, l2, l3, l4] = lhs;
    let [r0, r1, r2, r3, r4] = rhs;
    let sum = u128::from(sum4_mul([l0, l1, l2, l3], [r0, r1, r2, r3]))
      .wrapping_add(u128::from(l4).wrapping_mul(u128::from(r4)));
    debug_assert!(sum <= u128::from(u64::MAX));

    let [b0, b1, b2, b3, b4, b5, b6, b7, _, _, _, _, _, _, _, _] = sum.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
  }

  let hibit = if partial { 0 } else { FULL_BLOCK_HIBIT };

  let r0 = state.r[0];
  let r1 = state.r[1];
  let r2 = state.r[2];
  let r3 = state.r[3];
  let r4 = state.r[4];

  let s1 = fivefold_limb(r1);
  let s2 = fivefold_limb(r2);
  let s3 = fivefold_limb(r3);
  let s4 = fivefold_limb(r4);

  let mut h0 = state.h[0];
  let mut h1 = state.h[1];
  let mut h2 = state.h[2];
  let mut h3 = state.h[3];
  let mut h4 = state.h[4];

  h0 = h0.wrapping_add(load_u32_le(&block[0..4]) & LIMB_MASK);
  h1 = h1.wrapping_add((load_u32_le(&block[3..7]) >> 2) & LIMB_MASK);
  h2 = h2.wrapping_add((load_u32_le(&block[6..10]) >> 4) & LIMB_MASK);
  h3 = h3.wrapping_add((load_u32_le(&block[9..13]) >> 6) & LIMB_MASK);
  h4 = h4.wrapping_add((load_u32_le(&block[12..16]) >> 8) | hibit);

  let d0 = sum5_mul([h0, h1, h2, h3, h4], [r0, s4, s3, s2, s1]);
  let mut d1 = sum5_mul([h0, h1, h2, h3, h4], [r1, r0, s4, s3, s2]);
  let mut d2 = sum5_mul([h0, h1, h2, h3, h4], [r2, r1, r0, s4, s3]);
  let mut d3 = sum5_mul([h0, h1, h2, h3, h4], [r3, r2, r1, r0, s4]);
  let mut d4 = sum5_mul([h0, h1, h2, h3, h4], [r4, r3, r2, r1, r0]);

  let mut c = d0 >> 26;
  h0 = narrow_limb(d0 & u64::from(LIMB_MASK));
  d1 = d1.wrapping_add(c);

  c = d1 >> 26;
  h1 = narrow_limb(d1 & u64::from(LIMB_MASK));
  d2 = d2.wrapping_add(c);

  c = d2 >> 26;
  h2 = narrow_limb(d2 & u64::from(LIMB_MASK));
  d3 = d3.wrapping_add(c);

  c = d3 >> 26;
  h3 = narrow_limb(d3 & u64::from(LIMB_MASK));
  d4 = d4.wrapping_add(c);

  c = d4 >> 26;
  h4 = narrow_limb(d4 & u64::from(LIMB_MASK));
  h0 = h0.wrapping_add(fivefold_limb(narrow_limb(c)));

  let c = h0 >> 26;
  h0 &= LIMB_MASK;
  h1 = h1.wrapping_add(c);

  state.h = [h0, h1, h2, h3, h4];
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq")]
/// Absorbs one Poly1305 block with the x86-64 AVX-512 multiplier.
///
/// # Safety
///
/// The current CPU must support AVX-512F, AVX-512VL, AVX-512BW, and AVX-512DQ. `state` must satisfy the internal
/// clamped-key and reduced-accumulator limb bounds established by `State::new` and the Poly1305 block kernels.
unsafe fn compute_block_x86_avx512(state: &mut State, block: &[u8; 16], partial: bool) {
  use core::arch::x86_64::{__m512i, _mm512_mul_epu32, _mm512_setr_epi32, _mm512_storeu_si512};
  use core::ptr::NonNull;

  #[inline(always)]
  fn narrow_sum(value: u128) -> u64 {
    debug_assert!(value <= u128::from(u64::MAX));
    let [b0, b1, b2, b3, b4, b5, b6, b7, _, _, _, _, _, _, _, _] = value.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
  }

  #[inline(always)]
  fn pair_sum4_mul(lhs: [u32; 4], rhs_lo: [u32; 4], rhs_hi: [u32; 4]) -> (u64, u64) {
    let mut lanes = [0u64; 8];
    let destination = NonNull::from(&mut lanes).cast::<__m512i>().as_ptr();

    // SAFETY: this helper is called only from the enclosing AVX-512 kernel. `destination` retains the provenance of
    // the writable 64-byte `lanes` array, and `_mm512_storeu_si512` permits its 8-byte alignment.
    unsafe {
      let a = _mm512_setr_epi32(
        lhs[0].cast_signed(),
        0,
        lhs[1].cast_signed(),
        0,
        lhs[2].cast_signed(),
        0,
        lhs[3].cast_signed(),
        0,
        lhs[0].cast_signed(),
        0,
        lhs[1].cast_signed(),
        0,
        lhs[2].cast_signed(),
        0,
        lhs[3].cast_signed(),
        0,
      );
      let b = _mm512_setr_epi32(
        rhs_lo[0].cast_signed(),
        0,
        rhs_lo[1].cast_signed(),
        0,
        rhs_lo[2].cast_signed(),
        0,
        rhs_lo[3].cast_signed(),
        0,
        rhs_hi[0].cast_signed(),
        0,
        rhs_hi[1].cast_signed(),
        0,
        rhs_hi[2].cast_signed(),
        0,
        rhs_hi[3].cast_signed(),
        0,
      );
      let products = _mm512_mul_epu32(a, b);
      _mm512_storeu_si512(destination, products);
    }

    let low = u128::from(lanes[0])
      .wrapping_add(u128::from(lanes[1]))
      .wrapping_add(u128::from(lanes[2]))
      .wrapping_add(u128::from(lanes[3]));
    let high = u128::from(lanes[4])
      .wrapping_add(u128::from(lanes[5]))
      .wrapping_add(u128::from(lanes[6]))
      .wrapping_add(u128::from(lanes[7]));
    (narrow_sum(low), narrow_sum(high))
  }

  #[inline(always)]
  fn single_sum4_mul(lhs: [u32; 4], rhs: [u32; 4]) -> u64 {
    pair_sum4_mul(lhs, rhs, [0; 4]).0
  }

  #[inline(always)]
  fn add_product(base: u64, lhs: u32, rhs: u32) -> u64 {
    let sum = u128::from(base).wrapping_add(u128::from(lhs).wrapping_mul(u128::from(rhs)));
    narrow_sum(sum)
  }

  let hibit = if partial { 0 } else { FULL_BLOCK_HIBIT };

  let r0 = state.r[0];
  let r1 = state.r[1];
  let r2 = state.r[2];
  let r3 = state.r[3];
  let r4 = state.r[4];

  let s1 = fivefold_limb(r1);
  let s2 = fivefold_limb(r2);
  let s3 = fivefold_limb(r3);
  let s4 = fivefold_limb(r4);

  let mut h0 = state.h[0];
  let mut h1 = state.h[1];
  let mut h2 = state.h[2];
  let mut h3 = state.h[3];
  let mut h4 = state.h[4];

  h0 = h0.wrapping_add(load_u32_le(&block[0..4]) & LIMB_MASK);
  h1 = h1.wrapping_add((load_u32_le(&block[3..7]) >> 2) & LIMB_MASK);
  h2 = h2.wrapping_add((load_u32_le(&block[6..10]) >> 4) & LIMB_MASK);
  h3 = h3.wrapping_add((load_u32_le(&block[9..13]) >> 6) & LIMB_MASK);
  h4 = h4.wrapping_add((load_u32_le(&block[12..16]) >> 8) | hibit);

  let (d0_base, d1_base) = pair_sum4_mul([h0, h1, h2, h3], [r0, s4, s3, s2], [r1, r0, s4, s3]);
  let (d2_base, d3_base) = pair_sum4_mul([h0, h1, h2, h3], [r2, r1, r0, s4], [r3, r2, r1, r0]);
  let d4_base = single_sum4_mul([h0, h1, h2, h3], [r4, r3, r2, r1]);

  let d0 = add_product(d0_base, h4, s1);
  let mut d1 = add_product(d1_base, h4, s2);
  let mut d2 = add_product(d2_base, h4, s3);
  let mut d3 = add_product(d3_base, h4, s4);
  let mut d4 = add_product(d4_base, h4, r0);

  let mut c = d0 >> 26;
  h0 = narrow_limb(d0 & u64::from(LIMB_MASK));
  d1 = d1.wrapping_add(c);

  c = d1 >> 26;
  h1 = narrow_limb(d1 & u64::from(LIMB_MASK));
  d2 = d2.wrapping_add(c);

  c = d2 >> 26;
  h2 = narrow_limb(d2 & u64::from(LIMB_MASK));
  d3 = d3.wrapping_add(c);

  c = d3 >> 26;
  h3 = narrow_limb(d3 & u64::from(LIMB_MASK));
  d4 = d4.wrapping_add(c);

  c = d4 >> 26;
  h4 = narrow_limb(d4 & u64::from(LIMB_MASK));
  h0 = h0.wrapping_add(fivefold_limb(narrow_limb(c)));

  let c = h0 >> 26;
  h0 &= LIMB_MASK;
  h1 = h1.wrapping_add(c);

  state.h = [h0, h1, h2, h3, h4];
}

/// Absorbs one full Poly1305 block with the AArch64 NEON multiplier.
///
/// # Safety
///
/// The current CPU must support AArch64 NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn compute_block_aarch64_neon(state: &mut State, block: &[u8; 16], partial: bool) {
  use core::arch::aarch64::{vaddq_u64, vaddvq_u64, vcreate_u32, vmull_u32};

  #[inline(always)]
  fn sum4_mul(lhs: [u32; 4], rhs: [u32; 4]) -> u64 {
    // SAFETY: the enclosing kernel enables NEON and the destination arrays hold exactly one
    // `uint64x2_t` each for unaligned stores.
    unsafe {
      let lo = vmull_u32(
        vcreate_u32((u64::from(lhs[1]) << 32) | u64::from(lhs[0])),
        vcreate_u32((u64::from(rhs[1]) << 32) | u64::from(rhs[0])),
      );
      let hi = vmull_u32(
        vcreate_u32((u64::from(lhs[3]) << 32) | u64::from(lhs[2])),
        vcreate_u32((u64::from(rhs[3]) << 32) | u64::from(rhs[2])),
      );
      vaddvq_u64(vaddq_u64(lo, hi))
    }
  }

  #[inline(always)]
  fn sum5_mul(lhs: [u32; 5], rhs: [u32; 5]) -> u64 {
    let [l0, l1, l2, l3, l4] = lhs;
    let [r0, r1, r2, r3, r4] = rhs;
    let sum = u128::from(sum4_mul([l0, l1, l2, l3], [r0, r1, r2, r3]))
      .wrapping_add(u128::from(l4).wrapping_mul(u128::from(r4)));
    debug_assert!(sum <= u128::from(u64::MAX));

    let [b0, b1, b2, b3, b4, b5, b6, b7, _, _, _, _, _, _, _, _] = sum.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
  }

  let hibit = if partial { 0 } else { FULL_BLOCK_HIBIT };

  let r0 = state.r[0];
  let r1 = state.r[1];
  let r2 = state.r[2];
  let r3 = state.r[3];
  let r4 = state.r[4];

  let s1 = fivefold_limb(r1);
  let s2 = fivefold_limb(r2);
  let s3 = fivefold_limb(r3);
  let s4 = fivefold_limb(r4);

  let mut h0 = state.h[0];
  let mut h1 = state.h[1];
  let mut h2 = state.h[2];
  let mut h3 = state.h[3];
  let mut h4 = state.h[4];

  h0 = h0.wrapping_add(load_u32_le(&block[0..4]) & LIMB_MASK);
  h1 = h1.wrapping_add((load_u32_le(&block[3..7]) >> 2) & LIMB_MASK);
  h2 = h2.wrapping_add((load_u32_le(&block[6..10]) >> 4) & LIMB_MASK);
  h3 = h3.wrapping_add((load_u32_le(&block[9..13]) >> 6) & LIMB_MASK);
  h4 = h4.wrapping_add((load_u32_le(&block[12..16]) >> 8) | hibit);

  let d0 = sum5_mul([h0, h1, h2, h3, h4], [r0, s4, s3, s2, s1]);
  let mut d1 = sum5_mul([h0, h1, h2, h3, h4], [r1, r0, s4, s3, s2]);
  let mut d2 = sum5_mul([h0, h1, h2, h3, h4], [r2, r1, r0, s4, s3]);
  let mut d3 = sum5_mul([h0, h1, h2, h3, h4], [r3, r2, r1, r0, s4]);
  let mut d4 = sum5_mul([h0, h1, h2, h3, h4], [r4, r3, r2, r1, r0]);

  let mut c = d0 >> 26;
  h0 = narrow_limb(d0 & u64::from(LIMB_MASK));
  d1 = d1.wrapping_add(c);

  c = d1 >> 26;
  h1 = narrow_limb(d1 & u64::from(LIMB_MASK));
  d2 = d2.wrapping_add(c);

  c = d2 >> 26;
  h2 = narrow_limb(d2 & u64::from(LIMB_MASK));
  d3 = d3.wrapping_add(c);

  c = d3 >> 26;
  h3 = narrow_limb(d3 & u64::from(LIMB_MASK));
  d4 = d4.wrapping_add(c);

  c = d4 >> 26;
  h4 = narrow_limb(d4 & u64::from(LIMB_MASK));
  h0 = h0.wrapping_add(fivefold_limb(narrow_limb(c)));

  let c = h0 >> 26;
  h0 &= LIMB_MASK;
  h1 = h1.wrapping_add(c);

  state.h = [h0, h1, h2, h3, h4];
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
/// Absorbs one Poly1305 block with the WASM SIMD128 multiplier.
///
/// # Safety
///
/// The current WebAssembly instance must support SIMD128. `state` must satisfy the internal clamped-key and
/// reduced-accumulator limb bounds established by `State::new` and the Poly1305 block kernels.
unsafe fn compute_block_wasm_simd128(state: &mut State, block: &[u8; 16], partial: bool) {
  use core::arch::wasm32::{i64x2_add, u32x4, u64x2_extmul_high_u32x4, u64x2_extmul_low_u32x4, u64x2_extract_lane};

  #[inline(always)]
  fn sum4_mul(lhs: [u32; 4], rhs: [u32; 4]) -> u64 {
    let a = u32x4(lhs[0], lhs[1], lhs[2], lhs[3]);
    let b = u32x4(rhs[0], rhs[1], rhs[2], rhs[3]);
    let lo = u64x2_extmul_low_u32x4(a, b);
    let hi = u64x2_extmul_high_u32x4(a, b);
    let sum = i64x2_add(lo, hi);
    u64x2_extract_lane::<0>(sum).wrapping_add(u64x2_extract_lane::<1>(sum))
  }

  let hibit = if partial { 0 } else { FULL_BLOCK_HIBIT };

  let r0 = state.r[0];
  let r1 = state.r[1];
  let r2 = state.r[2];
  let r3 = state.r[3];
  let r4 = state.r[4];

  let s1 = r1.wrapping_mul(5);
  let s2 = r2.wrapping_mul(5);
  let s3 = r3.wrapping_mul(5);
  let s4 = r4.wrapping_mul(5);

  let mut h0 = state.h[0];
  let mut h1 = state.h[1];
  let mut h2 = state.h[2];
  let mut h3 = state.h[3];
  let mut h4 = state.h[4];

  h0 = h0.wrapping_add(load_u32_le(&block[0..4]) & LIMB_MASK);
  h1 = h1.wrapping_add((load_u32_le(&block[3..7]) >> 2) & LIMB_MASK);
  h2 = h2.wrapping_add((load_u32_le(&block[6..10]) >> 4) & LIMB_MASK);
  h3 = h3.wrapping_add((load_u32_le(&block[9..13]) >> 6) & LIMB_MASK);
  h4 = h4.wrapping_add((load_u32_le(&block[12..16]) >> 8) | hibit);

  let d0 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r0, s4, s3, s2]), h4, s1);
  let mut d1 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r1, r0, s4, s3]), h4, s2);
  let mut d2 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r2, r1, r0, s4]), h4, s3);
  let mut d3 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r3, r2, r1, r0]), h4, s4);
  let mut d4 = add_limb_product(sum4_mul([h0, h1, h2, h3], [r4, r3, r2, r1]), h4, r0);

  let mut c = low_u32(d0 >> 26);
  h0 = low_u32(d0) & LIMB_MASK;
  d1 = d1.wrapping_add(u64::from(c));

  c = low_u32(d1 >> 26);
  h1 = low_u32(d1) & LIMB_MASK;
  d2 = d2.wrapping_add(u64::from(c));

  c = low_u32(d2 >> 26);
  h2 = low_u32(d2) & LIMB_MASK;
  d3 = d3.wrapping_add(u64::from(c));

  c = low_u32(d3 >> 26);
  h3 = low_u32(d3) & LIMB_MASK;
  d4 = d4.wrapping_add(u64::from(c));

  c = low_u32(d4 >> 26);
  h4 = low_u32(d4) & LIMB_MASK;
  h0 = h0.wrapping_add(c.wrapping_mul(5));

  c = h0 >> 26;
  h0 &= LIMB_MASK;
  h1 = h1.wrapping_add(c);

  state.h = [h0, h1, h2, h3, h4];
}

impl State {
  fn update_padded_segment(&mut self, segment: &[u8], compute_block: impl Fn(&mut Self, &[u8; 16], bool)) {
    let (blocks, remainder) = segment.as_chunks::<16>();
    for block in blocks {
      compute_block(self, block, false);
    }

    if remainder.is_empty() {
      return;
    }

    let mut block = [0u8; 16];
    block[..remainder.len()].copy_from_slice(remainder);
    compute_block(self, &block, false);
  }
}

pub(crate) fn authenticate_aead(primitive: AeadPrimitive, aad: &[u8], ciphertext: &[u8], key: &[u8; 32]) -> [u8; 16] {
  with_aead_mac(primitive, key, aad, ciphertext.len(), OneShot(ciphertext))
}

#[cfg(any(
  test,
  all(
    feature = "chacha20poly1305",
    any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      all(
        target_arch = "powerpc64",
        feature = "nightly",
        not(feature = "portable-only"),
        target_endian = "little"
      )
    )
  )
))]
fn authenticate_aead_portable_blocks(
  aad: &[u8],
  ciphertext: &[u8],
  key: &[u8; 32],
  lengths: super::AeadByteLengths,
) -> [u8; 16] {
  let mut state = State::new(key);
  state.update_padded_segment(aad, State::compute_block_portable);
  state.update_padded_segment(ciphertext, State::compute_block_portable);

  let mut length_block = lengths.to_le_bytes_block();
  state.compute_block_portable(&length_block, false);

  let tag = state.tag();
  ct::zeroize(&mut length_block);
  tag
}

#[cfg(any(
  test,
  all(
    feature = "chacha20poly1305",
    any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      all(
        target_arch = "powerpc64",
        feature = "nightly",
        not(feature = "portable-only"),
        target_endian = "little"
      )
    )
  )
))]
pub(crate) fn authenticate_aead_empty_text_portable(aad: &[u8], key: &[u8; 32]) -> [u8; 16] {
  authenticate_aead_portable_blocks(aad, &[], key, super::AeadByteLengths::from_usize(aad.len(), 0))
}

#[cfg(all(
  feature = "chacha20poly1305",
  target_arch = "powerpc64",
  feature = "nightly",
  not(feature = "portable-only"),
  target_endian = "little"
))]
pub(crate) fn authenticate_aead_short_text_portable(aad: &[u8], ciphertext: &[u8], key: &[u8; 32]) -> [u8; 16] {
  authenticate_aead_portable_blocks(
    aad,
    ciphertext,
    key,
    super::AeadByteLengths::from_usize(aad.len(), ciphertext.len()),
  )
}

/// The first four powers of the clamped key in 26-bit limbs, for the four-block NEON and RVV
/// AEAD kernels. They derive from the one-time key, so they clear on drop, as the IFMA kernel's
/// powers and the shared `State` do.
#[cfg(any(
  target_arch = "aarch64",
  all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only"))
))]
struct Powers {
  r1: [u32; 5],
  r2: [u32; 5],
  r3: [u32; 5],
  r4: [u32; 5],
}

#[cfg(any(
  target_arch = "aarch64",
  all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only"))
))]
impl Powers {
  #[inline(always)]
  fn new(r1: [u32; 5]) -> Self {
    let r2 = reduce_unreduced(mul_unreduced(r1, r1));
    let r3 = reduce_unreduced(mul_unreduced(r2, r1));
    let r4 = reduce_unreduced(mul_unreduced(r2, r2));
    Self { r1, r2, r3, r4 }
  }
}

#[cfg(any(
  target_arch = "aarch64",
  all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only"))
))]
impl Drop for Powers {
  fn drop(&mut self) {
    for power in [&mut self.r1, &mut self.r2, &mut self.r3, &mut self.r4] {
      ct::zeroize_words_no_fence(power);
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
  }
}

/// The five unreduced 26-bit columns of `a·b mod 2^130 - 5` for limbs below 2^27.
///
/// Each product is below 2^56 and each column below 2^59. The `u128` sums cannot overflow by
/// their operand types; the narrowing keeps the low word, which holds the whole column.
#[cfg(any(
  target_arch = "aarch64",
  all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only"))
))]
#[inline(always)]
fn mul_unreduced(a: [u32; 5], b: [u32; 5]) -> [u64; 5] {
  let [b0, b1, b2, b3, b4] = b.map(u64::from);
  let [s1, s2, s3, s4] = [b1, b2, b3, b4].map(|limb| limb.wrapping_mul(5));
  let column = |terms: [u64; 5]| {
    let sum = a.into_iter().zip(terms).fold(0u128, |sum, (left, right)| {
      sum.wrapping_add(u128::from(left).wrapping_mul(u128::from(right)))
    });
    debug_assert!(sum <= u128::from(u64::MAX));
    let [w0, w1, w2, w3, w4, w5, w6, w7, ..] = sum.to_le_bytes();
    u64::from_le_bytes([w0, w1, w2, w3, w4, w5, w6, w7])
  };
  [
    column([b0, s4, s3, s2, s1]),
    column([b1, b0, s4, s3, s2]),
    column([b2, b1, b0, s4, s3]),
    column([b3, b2, b1, b0, s4]),
    column([b4, b3, b2, b1, b0]),
  ]
}

/// Carry five columns below 2^62 into limbs below 2^26, except limb 1 at most 2^26 plus a carry.
#[cfg(any(
  target_arch = "aarch64",
  all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only"))
))]
#[inline(always)]
fn reduce_unreduced(d: [u64; 5]) -> [u32; 5] {
  let mask = u64::from(LIMB_MASK);
  let [d0, d1, d2, d3, d4] = d;
  let d1 = d1.wrapping_add(d0 >> 26);
  let d2 = d2.wrapping_add(d1 >> 26);
  let d3 = d3.wrapping_add(d2 >> 26);
  let d4 = d4.wrapping_add(d3 >> 26);
  let h0 = (d0 & mask).wrapping_add((d4 >> 26).wrapping_mul(5));
  let h1 = (d1 & mask).wrapping_add(h0 >> 26);
  [h0 & mask, h1, d2 & mask, d3 & mask, d4 & mask].map(low_u32)
}

#[cfg(target_arch = "aarch64")]
#[path = "poly1305/aarch64_neon.rs"]
pub(crate) mod aarch64_neon;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "poly1305/x86_64_avx2_par4.rs"]
mod avx2_par4;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "poly1305/x86_64_avx512_ifma.rs"]
mod avx512_ifma;
/// Shortest text that takes the eight-lane AVX-512 IFMA authenticator.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const AVX512_IFMA_MIN_TEXT: usize = 256;
#[cfg(all(
  target_arch = "powerpc64",
  feature = "nightly",
  not(feature = "portable-only"),
  target_endian = "little"
))]
#[path = "poly1305/powerpc64_vsx.rs"]
mod power_vsx;
#[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
#[path = "poly1305/riscv64_vector.rs"]
mod riscv64_vector;
#[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
#[path = "poly1305/s390x_vector.rs"]
mod s390x_vector;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[path = "poly1305/wasm32_simd128.rs"]
mod wasm_simd128;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "poly1305/x86_64_avx2.rs"]
mod x86_avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "poly1305/x86_64_avx512.rs"]
mod x86_avx512;
#[cfg(test)]
mod tests {
  use alloc::vec::Vec;

  #[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(
      target_arch = "powerpc64",
      feature = "nightly",
      not(feature = "portable-only"),
      target_endian = "little"
    ),
    all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")),
    all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
  ))]
  use super::{AeadKernel, BlockKernel, Blocks, State};
  #[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(
      target_arch = "powerpc64",
      feature = "nightly",
      not(feature = "portable-only"),
      target_endian = "little"
    ),
    all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")),
    all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
  ))]
  use crate::aead::AeadByteLengths;
  use crate::aead::targets::AeadPrimitive;

  fn primitive() -> AeadPrimitive {
    #[cfg(feature = "chacha20poly1305")]
    {
      AeadPrimitive::ChaCha20Poly1305
    }
    #[cfg(all(not(feature = "chacha20poly1305"), feature = "xchacha20poly1305"))]
    {
      AeadPrimitive::XChaCha20Poly1305
    }
  }
  #[cfg(target_arch = "aarch64")]
  use crate::platform::caps::aarch64;
  #[cfg(all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ))]
  use crate::platform::caps::power;
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  use crate::platform::caps::riscv;
  #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
  use crate::platform::caps::s390x;
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  use crate::platform::caps::x86;

  fn patterned_bytes(length: usize, factor: usize, offset: usize) -> Vec<u8> {
    (0..length)
      .map(|index| {
        let [byte, ..] = index.strict_mul(factor).strict_add(offset).to_le_bytes();
        byte
      })
      .collect()
  }

  #[test]
  fn aead_poly1305_matches_rfc_8439_section_2_8_2() {
    let aad = [0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7];
    let ciphertext = [
      0xd3, 0x1a, 0x8d, 0x34, 0x64, 0x8e, 0x60, 0xdb, 0x7b, 0x86, 0xaf, 0xbc, 0x53, 0xef, 0x7e, 0xc2, 0xa4, 0xad, 0xed,
      0x51, 0x29, 0x6e, 0x08, 0xfe, 0xa9, 0xe2, 0xb5, 0xa7, 0x36, 0xee, 0x62, 0xd6, 0x3d, 0xbe, 0xa4, 0x5e, 0x8c, 0xa9,
      0x67, 0x12, 0x82, 0xfa, 0xfb, 0x69, 0xda, 0x92, 0x72, 0x8b, 0x1a, 0x71, 0xde, 0x0a, 0x9e, 0x06, 0x0b, 0x29, 0x05,
      0xd6, 0xa5, 0xb6, 0x7e, 0xcd, 0x3b, 0x36, 0x92, 0xdd, 0xbd, 0x7f, 0x2d, 0x77, 0x8b, 0x8c, 0x98, 0x03, 0xae, 0xe3,
      0x28, 0x09, 0x1b, 0x58, 0xfa, 0xb3, 0x24, 0xe4, 0xfa, 0xd6, 0x75, 0x94, 0x55, 0x85, 0x80, 0x8b, 0x48, 0x31, 0xd7,
      0xbc, 0x3f, 0xf4, 0xde, 0xf0, 0x8e, 0x4b, 0x7a, 0x9d, 0xe5, 0x76, 0xd2, 0x65, 0x86, 0xce, 0xc6, 0x4b, 0x61, 0x16,
    ];
    let poly_key = [
      0x7b, 0xac, 0x2b, 0x25, 0x2d, 0xb4, 0x47, 0xaf, 0x09, 0xb6, 0x7a, 0x55, 0xa4, 0xe9, 0x55, 0x84, 0x0a, 0xe1, 0xd6,
      0x73, 0x10, 0x75, 0xd9, 0xeb, 0x2a, 0x93, 0x75, 0x78, 0x3e, 0xd5, 0x53, 0xff,
    ];
    let expected = [
      0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60, 0x06, 0x91,
    ];

    let actual = super::authenticate_aead(primitive(), &aad, &ciphertext, &poly_key);
    assert_eq!(actual, expected);
  }

  #[test]
  fn empty_text_fast_path_matches_generic_aead_authentication() {
    let key = [0x5au8; 32];

    for aad_len in [0usize, 1, 14, 15, 16, 17, 31, 32, 33, 63] {
      let aad = patterned_bytes(aad_len, 11, 7);
      let expected = super::authenticate_aead(primitive(), &aad, &[], &key);
      let actual = super::authenticate_aead_empty_text_portable(&aad, &key);
      assert_eq!(
        expected, actual,
        "empty-text authentication mismatch at aad_len={aad_len}"
      );
    }
  }

  #[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(
      target_arch = "powerpc64",
      feature = "nightly",
      not(feature = "portable-only"),
      target_endian = "little"
    ),
    all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")),
    all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
  ))]
  fn authenticate_aead_portable(aad: &[u8], ciphertext: &[u8], key: &[u8; 32]) -> [u8; 16] {
    let lengths = AeadByteLengths::from_usize(aad.len(), ciphertext.len());
    super::authenticate_aead_portable_blocks(aad, ciphertext, key, lengths)
  }

  /// The AVX-512 IFMA tag of one message; the caller checks AVX-512F and AVX-512 IFMA.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn ifma(aad: &[u8], ciphertext: &[u8], key: &[u8; 32]) -> [u8; 16] {
    let mut mac = super::avx512_ifma::Aead::new(key);
    // SAFETY: each caller checks AVX-512F and AVX-512 IFMA first.
    unsafe {
      mac.update(aad);
      mac.update(ciphertext);
    }
    mac.finish(AeadByteLengths::from_usize(aad.len(), ciphertext.len()))
  }

  /// The AVX2 four-way tag of one message; the caller checks AVX2.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn par4_x86(aad: &[u8], ciphertext: &[u8], key: &[u8; 32]) -> [u8; 16] {
    // SAFETY: each caller checks AVX2 first.
    unsafe {
      let mut mac = super::avx2_par4::Aead::new(key);
      mac.update_padded(aad);
      mac.update_padded(ciphertext);
      mac.finish(AeadByteLengths::from_usize(aad.len(), ciphertext.len()))
    }
  }

  /// The NEON four-way tag of one message; the caller checks NEON.
  #[cfg(target_arch = "aarch64")]
  fn par4_neon(aad: &[u8], ciphertext: &[u8], key: &[u8; 32]) -> [u8; 16] {
    let mut mac = super::aarch64_neon::AeadPar4::new(key);
    mac.update_padded_segment(aad);
    mac.update_padded_segment(ciphertext);
    mac.finalize(AeadByteLengths::from_usize(aad.len(), ciphertext.len()))
  }

  /// The RVV four-way tag of one message; the caller checks V.
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  fn par4_rvv(aad: &[u8], ciphertext: &[u8], key: &[u8; 32]) -> [u8; 16] {
    let mut mac = super::riscv64_vector::Aead::new(key);
    mac.update_padded(aad);
    mac.update_padded(ciphertext);
    mac.finish(AeadByteLengths::from_usize(aad.len(), ciphertext.len()))
  }

  #[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(
      target_arch = "powerpc64",
      feature = "nightly",
      not(feature = "portable-only"),
      target_endian = "little"
    ),
    all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")),
    all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only"))
  ))]
  fn exercise_backend(kernel: BlockKernel) {
    let key = [0x5au8; 32];
    for aad_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 80] {
      for ciphertext_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 191, 256] {
        let aad = patterned_bytes(aad_len, 11, 7);
        let ciphertext = patterned_bytes(ciphertext_len, 17, 3);
        let portable = authenticate_aead_portable(&aad, &ciphertext, &key);
        let mut blocks = Blocks {
          state: State::new(&key),
          kernel,
        };
        blocks.update(&aad);
        blocks.update(&ciphertext);
        let accelerated = blocks.finish(AeadByteLengths::from_usize(aad.len(), ciphertext.len()));
        assert_eq!(accelerated, portable);
      }
    }
  }

  #[test]
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn avx512_backend_matches_portable_when_available() {
    if !crate::platform::caps().has(x86::AVX512_READY) {
      return;
    }

    exercise_backend(BlockKernel::X86Avx512);
  }

  // Text lengths straddle the 128-byte groups and the scalar tail. AAD takes the same `update`,
  // so its lengths straddle the zero-padded scalar tail and one 128-byte group in the lanes.
  #[test]
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn avx512_ifma_authenticator_matches_portable_when_available() {
    if !crate::platform::caps().has(x86::AVX512F.union(x86::AVX512IFMA)) {
      return;
    }
    let keys = [[0x5au8; 32], [0xffu8; 32], [0u8; 32], patterned_key()];
    for key in &keys {
      for aad_len in [0usize, 1, 13, 16, 17, 31, 64, 129] {
        for ciphertext_len in [
          0usize, 1, 127, 128, 129, 255, 256, 257, 383, 384, 1023, 1024, 1025, 1200, 1350, 1399, 16_384, 16_385,
        ] {
          let aad = patterned_bytes(aad_len, 11, 7);
          let ciphertext = patterned_bytes(ciphertext_len, 17, 3);
          let portable = authenticate_aead_portable(&aad, &ciphertext, key);
          let accelerated = ifma(&aad, &ciphertext, key);
          assert_eq!(accelerated, portable, "aad {aad_len}, text {ciphertext_len}");
        }
      }
    }
    // Messages of all-ones blocks keep every limb at its bound through the lanes.
    let ones = alloc::vec![0xffu8; 4096];
    for key in &keys {
      let accelerated = ifma(&[], &ones, key);
      assert_eq!(accelerated, authenticate_aead_portable(&[], &ones, key));
    }
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn patterned_key() -> [u8; 32] {
    let mut key = [0u8; 32];
    for (byte, value) in key.iter_mut().zip(patterned_bytes(32, 29, 13)) {
      *byte = value;
    }
    key
  }

  #[test]
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn avx2_backend_matches_portable_when_available() {
    if !crate::platform::caps().has(x86::AVX2) {
      return;
    }

    exercise_backend(BlockKernel::X86Avx2);
  }

  #[test]
  #[cfg(target_arch = "aarch64")]
  fn neon_backend_matches_portable_when_available() {
    if !crate::platform::caps().has(aarch64::NEON) {
      return;
    }

    exercise_backend(BlockKernel::Aarch64Neon);
  }

  #[test]
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  fn rvv_backend_matches_portable_when_available() {
    if !crate::platform::caps().has(riscv::V) {
      return;
    }

    exercise_backend(BlockKernel::Riscv64Vector);
  }

  #[test]
  #[cfg(all(
    target_arch = "powerpc64",
    feature = "nightly",
    not(feature = "portable-only"),
    target_endian = "little"
  ))]
  fn power_vsx_backend_matches_portable_when_available() {
    if !crate::platform::caps().has(power::POWER8_VECTOR) {
      return;
    }

    exercise_backend(BlockKernel::PowerVector);
  }

  #[test]
  #[cfg(all(target_arch = "s390x", feature = "nightly", not(feature = "portable-only")))]
  fn s390x_vector_backend_matches_portable_when_available() {
    if !crate::platform::caps().has(s390x::VECTOR) {
      return;
    }

    exercise_backend(BlockKernel::S390xVector);
  }

  #[test]
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn avx2_par4_matches_portable() {
    if !crate::platform::caps().has(x86::AVX2) {
      return;
    }

    let key = [0x5au8; 32];
    for aad_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 80, 128] {
      for ct_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 191, 256, 1024, 4096] {
        let aad = patterned_bytes(aad_len, 11, 7);
        let ct = patterned_bytes(ct_len, 17, 3);
        let portable = authenticate_aead_portable(&aad, &ct, &key);
        let parallel = par4_x86(&aad, &ct, &key);
        assert_eq!(parallel, portable, "mismatch at aad={aad_len} ct={ct_len}");
      }
    }
  }

  #[test]
  #[cfg(target_arch = "aarch64")]
  fn neon_par4_matches_portable() {
    if !crate::platform::caps().has(aarch64::NEON) {
      return;
    }

    let key = [0x5au8; 32];
    for aad_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 80, 128] {
      for ct_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 191, 256, 1024, 4096] {
        let aad = patterned_bytes(aad_len, 11, 7);
        let ct = patterned_bytes(ct_len, 17, 3);
        let portable = authenticate_aead_portable(&aad, &ct, &key);
        let parallel = par4_neon(&aad, &ct, &key);
        assert_eq!(parallel, portable, "mismatch at aad={aad_len} ct={ct_len}");
      }
    }
  }

  #[test]
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  fn rvv_par4_matches_portable() {
    if !crate::platform::caps().has(riscv::V) {
      return;
    }

    let key = [0x5au8; 32];
    for aad_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 80, 128] {
      for ct_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 191, 256, 1024, 4096] {
        let aad = patterned_bytes(aad_len, 11, 7);
        let ct = patterned_bytes(ct_len, 17, 3);
        let portable = authenticate_aead_portable(&aad, &ct, &key);
        let parallel = par4_rvv(&aad, &ct, &key);
        assert_eq!(parallel, portable, "mismatch at aad={aad_len} ct={ct_len}");
      }
    }
  }

  #[test]
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn avx2_par4_handles_high_carry_reduction() {
    if !crate::platform::caps().has(x86::AVX2) {
      return;
    }

    let key = [0xffu8; 32];
    let aad = [0xffu8; 257];
    let ct = [0xffu8; 4112];
    let portable = authenticate_aead_portable(&aad, &ct, &key);
    let parallel = par4_x86(&aad, &ct, &key);
    assert_eq!(parallel, portable);
  }

  #[test]
  #[cfg(target_arch = "aarch64")]
  fn neon_par4_handles_high_carry_reduction() {
    if !crate::platform::caps().has(aarch64::NEON) {
      return;
    }

    let key = [0xffu8; 32];
    let aad = [0xffu8; 257];
    let ct = [0xffu8; 4096];
    let portable = authenticate_aead_portable(&aad, &ct, &key);
    let parallel = par4_neon(&aad, &ct, &key);
    assert_eq!(parallel, portable);
  }

  #[test]
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  fn rvv_par4_handles_high_carry_reduction() {
    if !crate::platform::caps().has(riscv::V) {
      return;
    }

    let key = [0xffu8; 32];
    let aad = [0xffu8; 257];
    let ct = [0xffu8; 4096];
    let portable = authenticate_aead_portable(&aad, &ct, &key);
    let parallel = par4_rvv(&aad, &ct, &key);
    assert_eq!(parallel, portable);
  }

  /// Verify the RFC 8439 AEAD test vector goes through the parallel path.
  #[test]
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn avx2_par4_rfc_8439_aead_vector() {
    if !crate::platform::caps().has(x86::AVX2) {
      return;
    }

    let aad = [0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7];
    let ciphertext = [
      0xd3, 0x1a, 0x8d, 0x34, 0x64, 0x8e, 0x60, 0xdb, 0x7b, 0x86, 0xaf, 0xbc, 0x53, 0xef, 0x7e, 0xc2, 0xa4, 0xad, 0xed,
      0x51, 0x29, 0x6e, 0x08, 0xfe, 0xa9, 0xe2, 0xb5, 0xa7, 0x36, 0xee, 0x62, 0xd6, 0x3d, 0xbe, 0xa4, 0x5e, 0x8c, 0xa9,
      0x67, 0x12, 0x82, 0xfa, 0xfb, 0x69, 0xda, 0x92, 0x72, 0x8b, 0x1a, 0x71, 0xde, 0x0a, 0x9e, 0x06, 0x0b, 0x29, 0x05,
      0xd6, 0xa5, 0xb6, 0x7e, 0xcd, 0x3b, 0x36, 0x92, 0xdd, 0xbd, 0x7f, 0x2d, 0x77, 0x8b, 0x8c, 0x98, 0x03, 0xae, 0xe3,
      0x28, 0x09, 0x1b, 0x58, 0xfa, 0xb3, 0x24, 0xe4, 0xfa, 0xd6, 0x75, 0x94, 0x55, 0x85, 0x80, 0x8b, 0x48, 0x31, 0xd7,
      0xbc, 0x3f, 0xf4, 0xde, 0xf0, 0x8e, 0x4b, 0x7a, 0x9d, 0xe5, 0x76, 0xd2, 0x65, 0x86, 0xce, 0xc6, 0x4b, 0x61, 0x16,
    ];
    let poly_key = [
      0x7b, 0xac, 0x2b, 0x25, 0x2d, 0xb4, 0x47, 0xaf, 0x09, 0xb6, 0x7a, 0x55, 0xa4, 0xe9, 0x55, 0x84, 0x0a, 0xe1, 0xd6,
      0x73, 0x10, 0x75, 0xd9, 0xeb, 0x2a, 0x93, 0x75, 0x78, 0x3e, 0xd5, 0x53, 0xff,
    ];
    let expected = [
      0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60, 0x06, 0x91,
    ];

    let result = par4_x86(&aad, &ciphertext, &poly_key);
    assert_eq!(result, expected);
  }

  /// Verify the RFC 8439 AEAD test vector goes through the aarch64 parallel path.
  #[test]
  #[cfg(target_arch = "aarch64")]
  fn neon_par4_rfc_8439_aead_vector() {
    if !crate::platform::caps().has(aarch64::NEON) {
      return;
    }

    let aad = [0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7];
    let ciphertext = [
      0xd3, 0x1a, 0x8d, 0x34, 0x64, 0x8e, 0x60, 0xdb, 0x7b, 0x86, 0xaf, 0xbc, 0x53, 0xef, 0x7e, 0xc2, 0xa4, 0xad, 0xed,
      0x51, 0x29, 0x6e, 0x08, 0xfe, 0xa9, 0xe2, 0xb5, 0xa7, 0x36, 0xee, 0x62, 0xd6, 0x3d, 0xbe, 0xa4, 0x5e, 0x8c, 0xa9,
      0x67, 0x12, 0x82, 0xfa, 0xfb, 0x69, 0xda, 0x92, 0x72, 0x8b, 0x1a, 0x71, 0xde, 0x0a, 0x9e, 0x06, 0x0b, 0x29, 0x05,
      0xd6, 0xa5, 0xb6, 0x7e, 0xcd, 0x3b, 0x36, 0x92, 0xdd, 0xbd, 0x7f, 0x2d, 0x77, 0x8b, 0x8c, 0x98, 0x03, 0xae, 0xe3,
      0x28, 0x09, 0x1b, 0x58, 0xfa, 0xb3, 0x24, 0xe4, 0xfa, 0xd6, 0x75, 0x94, 0x55, 0x85, 0x80, 0x8b, 0x48, 0x31, 0xd7,
      0xbc, 0x3f, 0xf4, 0xde, 0xf0, 0x8e, 0x4b, 0x7a, 0x9d, 0xe5, 0x76, 0xd2, 0x65, 0x86, 0xce, 0xc6, 0x4b, 0x61, 0x16,
    ];
    let poly_key = [
      0x7b, 0xac, 0x2b, 0x25, 0x2d, 0xb4, 0x47, 0xaf, 0x09, 0xb6, 0x7a, 0x55, 0xa4, 0xe9, 0x55, 0x84, 0x0a, 0xe1, 0xd6,
      0x73, 0x10, 0x75, 0xd9, 0xeb, 0x2a, 0x93, 0x75, 0x78, 0x3e, 0xd5, 0x53, 0xff,
    ];
    let expected = [
      0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60, 0x06, 0x91,
    ];

    let result = par4_neon(&aad, &ciphertext, &poly_key);
    assert_eq!(result, expected);
  }
}

#[cfg(all(test, not(miri), feature = "portable-only", feature = "chacha20poly1305"))]
mod binsec {
  use super::*;
  use crate::binsec::*;
  use core::ptr;

  fn poly1305_block_portable_digest(key: &[u8; 32], block: &[u8; 16], partial: bool) -> [u8; 16] {
    let mut state = State::new(key);
    state.compute_block_portable(block, partial);
    state.tag()
  }

  #[unsafe(no_mangle)]
  #[inline(never)]
  pub(super) extern "C" fn ct_binsec_poly1305_block_portable() -> ! {
    // SAFETY: These pointers reference fixed harness globals with static storage.
    let key = unsafe { array_from_global(&raw const CT_BINSEC_POLY1305_KEY) };
    // SAFETY: These pointers reference fixed harness globals with static storage.
    let block = unsafe { array_from_global(&raw const CT_BINSEC_POLY1305_BLOCK) };
    // SAFETY: This pointer references a fixed harness global with static storage.
    let partial = unsafe { ptr::read_volatile(ptr::addr_of!(CT_BINSEC_POLY1305_PARTIAL)) } != 0;
    let tag = poly1305_block_portable_digest(&key, &block, partial);

    let mut acc = 0u8;
    for byte in tag {
      acc ^= byte;
    }
    ct_binsec_done(acc)
  }
}
