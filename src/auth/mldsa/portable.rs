//! Original portable implementation of FIPS 204 Algorithms 6–8.
//!
//! Matrix rows are expanded on demand to bound stack use independently of k*l.
//! Secret polynomial owners are cleared on every return path.

use super::{
  MlDsaError, MlDsaKeyError, Parameters, encoding,
  poly::{NttBlinding, Poly, power2_round},
  sampling,
};
use crate::{
  backend::{
    stack::private_operation,
    zeroed::{self, Zeroed},
  },
  secret::ZeroizingBytes,
};

/// The scrub size for the transform of a private key, in eight-byte words. The blinded transform of POWER
/// needs the most.
const DECODE_SCRUB_WORDS: usize = 1152;

/// Runs `$work` as a private operation whose frames hold `$polynomials` polynomials, for the matrix
/// dimensions `$k` and `$l`.
macro_rules! private {
  (|$k:ident, $l:ident| $polynomials:expr, $work:expr) => {{
    /// Each polynomial has 128 words, and all other values on the stack have less than 1536.
    const fn scrub_words($k: usize, $l: usize) -> usize {
      usize::strict_mul($polynomials, 128).strict_add(1536)
    }
    let work = $work;
    // A constant argument cannot depend on `K` and `L`, so each parameter set has its own arm.
    match K {
      4 => private_operation::<{ scrub_words(4, 4) }, _>(work),
      6 => private_operation::<{ scrub_words(6, 5) }, _>(work),
      _ => private_operation::<{ scrub_words(8, 7) }, _>(work),
    }
  }};
}

fn index_byte(index: usize) -> u8 {
  u8::try_from(index).expect("ML-DSA matrix dimensions are at most eight")
}

/// Expand matrix entries two streams at a time where the platform permuter runs two Keccak
/// states together: SHA3 on AArch64 macOS and Linux, and AVX-512VL on Linux and Windows x86-64 when the CPU
/// has it (without it the paired call runs the two permutations in turn).
const PAIRED_MATRIX: bool = cfg!(all(
  any(
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
    all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows"))
  ),
  not(feature = "portable-only")
));

fn nonce(index: usize) -> u16 {
  u16::try_from(index).expect("bounded ML-DSA nonce fits two bytes")
}

const fn vector<const LEN: usize>() -> [Poly; LEN] {
  [const { Poly::zero() }; LEN]
}

// Matrix coefficients depend only on the public rho seed. They need no secret
// Drop owner. Expansion writes into caller-owned prepared storage to avoid a
// matrix-sized temporary frame.
pub(super) struct Matrix<const K: usize, const L: usize>([[[u32; 256]; L]; K]);

// SAFETY: the pattern below names the one field, a coefficient array.
unsafe impl<const K: usize, const L: usize> Zeroed for Matrix<K, L> {}
const _: fn(&Matrix<1, 1>) = |Matrix(entries)| zeroed::fields(entries);

impl<const K: usize, const L: usize> Matrix<K, L> {
  pub(super) const fn zero() -> Self {
    Self([[[0; 256]; L]; K])
  }

  pub(super) fn expand_into(&mut self, rho: &[u8]) -> Result<(), MlDsaError> {
    if !PAIRED_MATRIX {
      for (i, row) in self.0.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
          sampling::matrix(rho, index_byte(i), index_byte(j), entry)?;
        }
      }
      return Ok(());
    }
    // Group entries in row-major order, across row boundaries, so every stream shares a
    // four-state permutation where one exists, and a two-state one otherwise; K·L is even
    // for every parameter set.
    const { assert!((K * L).is_multiple_of(2)) };
    let entries = self.0.as_flattened_mut();
    let quad_len = if quad_matrix() { entries.len() & !3 } else { 0 };
    let (quads, pairs) = entries.split_at_mut(quad_len);
    for (first, quad) in (0usize..).step_by(4).zip(quads.as_chunks_mut::<4>().0) {
      let positions = core::array::from_fn(|offset| position::<L>(first.strict_add(offset)));
      sampling::matrix_quad(rho, positions, quad.each_mut())?;
    }
    for (first, [a, b]) in (quad_len..).step_by(2).zip(pairs.as_chunks_mut::<2>().0) {
      sampling::matrix_pair(rho, [position::<L>(first), position::<L>(first.strict_add(1))], a, b)?;
    }
    Ok(())
  }

  /// Row `i` of `Â·input` for NTT-domain `input`, left in the NTT domain.
  // Out of line for signing's code generation; see `sign_with_state`.
  #[inline(never)]
  fn row_ntt(&self, i: usize, input: &[Poly; L], out: &mut Poly) {
    out.row_product(&self.0[i], input);
  }
}

/// Row `row` of `Â·input`, expanding `Â` from `rho`; NTT-domain input and output.
// Out of line for signing's code generation; see `sign_with_state`.
#[inline(never)]
fn matrix_row_ntt<const L: usize>(rho: &[u8], row: usize, input: &[Poly; L], out: &mut Poly) -> Result<(), MlDsaError> {
  out.0.fill(0);
  if !PAIRED_MATRIX {
    let mut entry = Poly::zero();
    for (column, input) in input.iter().enumerate() {
      sampling::matrix(rho, index_byte(row), index_byte(column), &mut entry.0)?;
      out.accumulate_product(&entry.0, input);
    }
    return Ok(());
  }
  // Matrix entries are public; only the accumulated result owns secret data.
  let mut entry_a = [0u32; 256];
  let mut entry_b = [0u32; 256];
  let (pairs, tail) = input.as_chunks::<2>();
  for (pair, [a, b]) in pairs.iter().enumerate() {
    let column = pair.strict_mul(2);
    sampling::matrix_pair(
      rho,
      [
        (index_byte(row), index_byte(column)),
        (index_byte(row), index_byte(column.strict_add(1))),
      ],
      &mut entry_a,
      &mut entry_b,
    )?;
    out.accumulate_product(&entry_a, a);
    out.accumulate_product(&entry_b, b);
  }
  if let [last] = tail {
    sampling::matrix(rho, index_byte(row), index_byte(L.strict_sub(1)), &mut entry_a)?;
    out.accumulate_product(&entry_a, last);
  }
  Ok(())
}

/// Rows `first` and `first + 1` of `Â·input`, expanding `Â` from `rho`; NTT-domain input and
/// output. Each column's two entries share one two-state stream, so an odd L leaves no
/// single-state stream.
#[inline(never)]
fn matrix_rows_ntt<const L: usize>(
  rho: &[u8],
  first: usize,
  input: &[Poly; L],
  [out_a, out_b]: [&mut Poly; 2],
) -> Result<(), MlDsaError> {
  if L == 5 && triple_matrix() {
    return matrix_rows_triple_ntt(rho, first, input, [out_a, out_b]);
  }
  if quad_matrix() {
    return matrix_rows_quad_ntt(rho, first, input, [out_a, out_b]);
  }
  if !PAIRED_MATRIX {
    matrix_row_ntt(rho, first, input, out_a)?;
    return matrix_row_ntt(rho, first.strict_add(1), input, out_b);
  }
  out_a.0.fill(0);
  out_b.0.fill(0);
  let rows = [index_byte(first), index_byte(first.strict_add(1))];
  let mut entry_a = [0u32; 256];
  let mut entry_b = [0u32; 256];
  for (column, input) in input.iter().enumerate() {
    let column = index_byte(column);
    sampling::matrix_pair(rho, [(rows[0], column), (rows[1], column)], &mut entry_a, &mut entry_b)?;
    out_a.accumulate_product(&entry_a, input);
    out_b.accumulate_product(&entry_b, input);
  }
  Ok(())
}

fn triple_matrix() -> bool {
  cfg_select! {
    all(
      target_arch = "aarch64",
      target_os = "linux",
      not(miri),
      not(feature = "portable-only")
    ) => crate::platform::caps().has(crate::platform::caps::aarch64::SHA3),
    _ => false,
  }
}

/// Group the existing two rows' public entry streams in threes, alternating
/// rows before advancing the column. The verification row order is unchanged.
#[inline(never)]
fn matrix_rows_triple_ntt<const L: usize>(
  rho: &[u8],
  first: usize,
  input: &[Poly; L],
  [out_a, out_b]: [&mut Poly; 2],
) -> Result<(), MlDsaError> {
  out_a.0.fill(0);
  out_b.0.fill(0);
  let rows = [index_byte(first), index_byte(first.strict_add(1))];
  let streams = L.strict_mul(2);
  let mut entries = [[0u32; 256]; 3];
  let mut stream = 0usize;
  while stream.strict_add(3) <= streams {
    let positions = core::array::from_fn(|offset| {
      let index = stream.strict_add(offset);
      (rows[index.strict_rem(2)], index_byte(index.strict_div(2)))
    });
    sampling::matrix_triple(rho, positions, entries.each_mut())?;
    for (offset, entry) in entries.iter().enumerate() {
      let index = stream.strict_add(offset);
      let input = &input[index.strict_div(2)];
      if index.is_multiple_of(2) {
        out_a.accumulate_product(entry, input);
      } else {
        out_b.accumulate_product(entry, input);
      }
    }
    stream = stream.strict_add(3);
  }
  let column = stream.strict_div(2);
  match streams.strict_sub(stream) {
    2 => {
      let [a, b, _] = &mut entries;
      let column = index_byte(column);
      sampling::matrix_pair(rho, [(rows[0], column), (rows[1], column)], a, b)?;
      out_a.accumulate_product(a, &input[usize::from(column)]);
      out_b.accumulate_product(b, &input[usize::from(column)]);
    }
    1 => {
      sampling::matrix(rho, rows[1], index_byte(column), &mut entries[0])?;
      out_b.accumulate_product(&entries[0], &input[column]);
    }
    _ => {}
  }
  Ok(())
}

fn quad_matrix() -> bool {
  cfg_select! {
    all(
      target_arch = "x86_64",
      any(target_os = "linux", target_os = "windows"),
      not(miri),
      not(feature = "portable-only")
    ) => {{
      use crate::platform::caps::x86;
      crate::platform::caps().has(x86::AVX512F.union(x86::AVX512VL).union(x86::SSE41))
    }}
    _ => false,
  }
}

/// Four streams cover both rows and two columns. Keep the larger public-entry
/// buffer out of the paired/scalar caller's frame on targets without a four-state kernel.
#[inline(never)]
fn matrix_rows_quad_ntt<const L: usize>(
  rho: &[u8],
  first: usize,
  input: &[Poly; L],
  [out_a, out_b]: [&mut Poly; 2],
) -> Result<(), MlDsaError> {
  out_a.0.fill(0);
  out_b.0.fill(0);
  let rows = [index_byte(first), index_byte(first.strict_add(1))];
  let mut entries = [[0u32; 256]; 4];
  let (pairs, last) = input.as_chunks::<2>();
  for (pair, [a, b]) in pairs.iter().enumerate() {
    let column = pair.strict_mul(2);
    let columns = [index_byte(column), index_byte(column.strict_add(1))];
    let [a0, b0, a1, b1] = &mut entries;
    sampling::matrix_quad(
      rho,
      [
        (rows[0], columns[0]),
        (rows[1], columns[0]),
        (rows[0], columns[1]),
        (rows[1], columns[1]),
      ],
      [a0, b0, a1, b1],
    )?;
    out_a.accumulate_product(a0, a);
    out_b.accumulate_product(b0, a);
    out_a.accumulate_product(a1, b);
    out_b.accumulate_product(b1, b);
  }
  if let [last] = last {
    let column = index_byte(L.strict_sub(1));
    let [a, b, _, _] = &mut entries;
    sampling::matrix_pair(rho, [(rows[0], column), (rows[1], column)], a, b)?;
    out_a.accumulate_product(a, last);
    out_b.accumulate_product(b, last);
  }
  Ok(())
}

/// The `(row, column)` bytes of row-major matrix entry `index`.
fn position<const L: usize>(index: usize) -> (u8, u8) {
  (index_byte(index.strict_div(L)), index_byte(index.strict_rem(L)))
}

pub(super) fn keygen<const K: usize, const L: usize>(
  seed: &[u8; 32],
  p: Parameters,
  public: &mut [u8],
  secret: &mut [u8],
) -> Result<(), MlDsaError> {
  private!(|_k, l| l.strict_add(6), || {
    let mut expanded = ZeroizingBytes::<128>::zeroed();
    sampling::hash(&[seed, &[index_byte(K), index_byte(L)]], expanded.as_mut_array());
    let bytes = expanded.as_array();
    let rho = &bytes[..32];
    public[..32].copy_from_slice(rho);
    secret[..32].copy_from_slice(rho);
    secret[32..64].copy_from_slice(&bytes[96..]);
    let noise_bytes = p.eta_bits.strict_mul(32);
    let s2_start = 128usize.strict_add(L.strict_mul(noise_bytes));
    let t0_start = s2_start.strict_add(K.strict_mul(noise_bytes));
    let noise_seed: &[u8; 64] = bytes[32..96].try_into().expect("64-byte noise seed");
    let blinding = NttBlinding::new(&bytes[96..]);
    // Consecutive nonces share one two-state SHAKE256 schedule, as in signing.
    let mut s1 = vector::<L>();
    let (pairs, last) = s1.as_chunks_mut::<2>();
    for (first, [a, b]) in (0usize..).step_by(2).zip(pairs) {
      sampling::noise_pair(noise_seed, [nonce(first), nonce(first.strict_add(1))], p.eta, [a, b])?;
    }
    if let [last] = last {
      sampling::noise(noise_seed, nonce(L.strict_sub(1)), p.eta, last)?;
    }
    for (i, poly) in s1.iter_mut().enumerate() {
      let start = 128usize.strict_add(i.strict_mul(noise_bytes));
      encoding::pack(
        poly,
        p.eta_bits,
        Some(p.eta),
        &mut secret[start..start.strict_add(noise_bytes)],
      );
      blinding.ntt(poly);
    }
    // Rows are taken in pairs, so both rows' entries of each column share the matrix streams
    // that verification uses; K is even for every parameter set.
    const { assert!(K.is_multiple_of(2)) };
    let mut rows = [Poly::zero(), Poly::zero()];
    let mut s2 = [Poly::zero(), Poly::zero()];
    let mut high = Poly::zero();
    let mut low = Poly::zero();
    for first in (0..K).step_by(2) {
      let first_nonce = L.strict_add(first);
      sampling::noise_pair(
        noise_seed,
        [nonce(first_nonce), nonce(first_nonce.strict_add(1))],
        p.eta,
        s2.each_mut(),
      )?;
      let [row_a, row_b] = &mut rows;
      matrix_rows_ntt(rho, first, &s1, [row_a, row_b])?;
      for (i, (row, s2)) in (first..).zip(rows.iter_mut().zip(&s2)) {
        let start = s2_start.strict_add(i.strict_mul(noise_bytes));
        encoding::pack(
          s2,
          p.eta_bits,
          Some(p.eta),
          &mut secret[start..start.strict_add(noise_bytes)],
        );
        row.inverse_ntt();
        row.add_assign(s2);
        for ((&coefficient, high), low) in row.0.iter().zip(&mut high.0).zip(&mut low.0) {
          (*high, *low) = power2_round(coefficient);
        }
        let pk_start = 32usize.strict_add(i.strict_mul(320));
        encoding::pack(&high, 10, None, &mut public[pk_start..pk_start.strict_add(320)]);
        let sk_start = t0_start.strict_add(i.strict_mul(416));
        encoding::pack(&low, 13, Some(4096), &mut secret[sk_start..sk_start.strict_add(416)]);
      }
    }
    sampling::hash(&[public], &mut secret[64..128]);
    Ok(())
  })
}

pub(super) struct SigningState<const K: usize, const L: usize> {
  s1: [Poly; L],
  s2: [Poly; K],
  t0: [Poly; K],
}

// SAFETY: the pattern below names every field, and each is `Zeroed`.
unsafe impl<const K: usize, const L: usize> Zeroed for SigningState<K, L> {}
const _: fn(&SigningState<1, 1>) = |SigningState { s1, s2, t0 }| {
  zeroed::fields(s1);
  zeroed::fields(s2);
  zeroed::fields(t0);
};

impl<const K: usize, const L: usize> SigningState<K, L> {
  // As for `VerifyingState::ZERO`: one constant, never a field-wise temporary.
  const ZERO: Self = Self {
    s1: vector(),
    s2: vector(),
    t0: vector(),
  };

  pub(super) const fn zero() -> Self {
    Self::ZERO
  }

  /// Clear every transformed secret polynomial while the owner stays in place.
  pub(super) fn clear(&mut self) {
    for poly in self.s1.iter_mut().chain(&mut self.s2).chain(&mut self.t0) {
      poly.clear();
    }
  }

  /// Decode and transform the secret polynomials. Returns whether every noise
  /// coefficient was in range; the result is computed without early exit.
  #[must_use]
  pub(super) fn decode(&mut self, secret: &[u8], p: Parameters) -> bool {
    private_operation::<DECODE_SCRUB_WORDS, _>(|| {
      let mut offset = 128usize;
      let size = p.eta_bits.strict_mul(32);
      let mut valid = true;
      let blinding = NttBlinding::new(&secret[32..64]);
      for poly in self.s1.iter_mut().chain(self.s2.iter_mut()) {
        valid &= encoding::decode_noise(&secret[offset..offset.strict_add(size)], p, poly);
        offset = offset.strict_add(size);
        blinding.ntt(poly);
      }
      for poly in &mut self.t0 {
        encoding::unpack(&secret[offset..offset.strict_add(416)], 13, 4096, poly);
        offset = offset.strict_add(416);
        blinding.ntt(poly);
      }
      valid
    })
  }
}

/// Reconstruct the public key and validate the redundant t0 and tr fields.
///
/// Row `i` of `t = A·s1 + s2` needs all of s1 but only `s2[i]` and `t0[i]`, so only s1 is held
/// whole. The inverse transform is linear, so `s2[i]` joins after it, and `t0[i]` is compared
/// as decoded: neither needs a transform.
pub(super) fn validate_secret<const K: usize, const L: usize>(
  secret: &[u8],
  p: Parameters,
  public: &mut [u8],
) -> Result<(), MlDsaKeyError> {
  private!(|_k, l| l.strict_add(5), || {
    let size = p.eta_bits.strict_mul(32);
    let (s1_bytes, rest) = secret[128..].split_at(L.strict_mul(size));
    let (s2_bytes, t0_bytes) = rest.split_at(K.strict_mul(size));
    let blinding = NttBlinding::new(&secret[32..64]);
    let mut s1 = vector::<L>();
    let mut s2 = Poly::zero();
    let mut valid = true;
    for (poly, bytes) in s1.iter_mut().zip(s1_bytes.chunks_exact(size)) {
      valid &= encoding::decode_noise(bytes, p, poly);
      blinding.ntt(poly);
    }
    // Every noise coefficient is checked before the public matrix is sampled.
    for bytes in s2_bytes.chunks_exact(size) {
      valid &= encoding::decode_noise(bytes, p, &mut s2);
    }
    if !valid {
      return Err(MlDsaKeyError::InvalidSecretKey);
    }
    public[..32].copy_from_slice(&secret[..32]);
    let mut difference = 0u32;
    // Rows are taken in pairs, as in key generation; K is even for every parameter set.
    const { assert!(K.is_multiple_of(2)) };
    let mut rows = [Poly::zero(), Poly::zero()];
    let mut low = Poly::zero();
    let mut high = Poly::zero();
    let row_inputs = s2_bytes.chunks_exact(size).zip(t0_bytes.as_chunks::<416>().0);
    for first in (0..K).step_by(2) {
      let [row_a, row_b] = &mut rows;
      // Matrix expansion fails only by exhausting its FIPS 204 sampling bound.
      matrix_rows_ntt(&secret[..32], first, &s1, [row_a, row_b]).map_err(|_| MlDsaKeyError::RejectionLimit)?;
      for ((i, row), (s2_row, t0_row)) in (first..).zip(&mut rows).zip(row_inputs.clone().skip(first)) {
        row.inverse_ntt();
        // The first pass accepted this polynomial; decoding it again keeps one s2 polynomial here.
        difference |= u32::from(!encoding::decode_noise(s2_row, p, &mut s2));
        row.add_assign(&s2);
        encoding::unpack(t0_row, 13, 4096, &mut low);
        for ((&x, &expected_low), high) in row.0.iter().zip(&low.0).zip(&mut high.0) {
          let (h, l) = power2_round(x);
          *high = h;
          difference |= l ^ expected_low;
        }
        let start = 32usize.strict_add(i.strict_mul(320));
        encoding::pack(&high, 10, None, &mut public[start..start.strict_add(320)]);
      }
    }
    let mut tr = [0u8; 64];
    sampling::hash(&[public], &mut tr);
    for (&a, &b) in tr.iter().zip(&secret[64..128]) {
      difference |= u32::from(a ^ b);
    }
    if difference != 0 {
      return Err(MlDsaKeyError::InvalidSecretKey);
    }
    Ok(())
  })
}

/// Sign an already domain-separated message representative (Algorithm 7).
/// The caller owns the output in a zeroizing guard until this function succeeds.
// Out of line: a caller with a deterministic and a hedged call held one matrix of up to 56 KiB for each.
#[inline(never)]
pub(super) fn sign<const K: usize, const L: usize>(
  secret: &[u8],
  mu: &[u8; 64],
  random: &[u8; 32],
  p: Parameters,
  signature: &mut [u8],
) -> Result<(), MlDsaError> {
  let mut sign = |matrix: Option<&Matrix<K, L>>| {
    private!(|k, l| k.strict_add(l).strict_mul(3).strict_add(1), || {
      let mut state = SigningState::<K, L>::zero();
      if !state.decode(secret, p) {
        return Err(MlDsaError::InvalidSecretKey);
      }
      sign_with_state(secret, mu, random, p, signature, &state, matrix)
    })
  };
  if MATRIX_ONCE {
    // A constant initializer, so no frame returns the matrix by value. The matrix is public, so it stays
    // outside the private operation.
    let mut matrix = const { Matrix::<K, L>::zero() };
    matrix.expand_into(&secret[..32])?;
    return sign(Some(&matrix));
  }
  sign(None)
}

/// Compact signing expands the public matrix once per signature, not once per rejection attempt,
/// except on bare metal. There the `K·L` KiB matrix would not fit the measured stack bounds, so each
/// attempt expands its rows again. Both paths produce the same signature.
const MATRIX_ONCE: bool = cfg!(not(any(target_os = "none", target_os = "uefi")));

/// Sign with the prepared `state` and `matrix`, as [`sign`] does with an encoded key.
pub(super) fn sign_prepared<const K: usize, const L: usize>(
  secret: &[u8],
  mu: &[u8; 64],
  random: &[u8; 32],
  p: Parameters,
  signature: &mut [u8],
  state: &SigningState<K, L>,
  matrix: &Matrix<K, L>,
) -> Result<(), MlDsaError> {
  private!(|k, l| l.strict_mul(2).strict_add(k).strict_add(1), || sign_with_state(
    secret,
    mu,
    random,
    p,
    signature,
    state,
    Some(matrix)
  ))
}

// Kept out of line with both row products: when LLVM inlined this loop into
// the generic prepared-key callers, prepared signing became measurably slower.
#[inline(never)]
fn sign_with_state<const K: usize, const L: usize>(
  secret: &[u8],
  mu: &[u8; 64],
  random: &[u8; 32],
  p: Parameters,
  signature: &mut [u8],
  state: &SigningState<K, L>,
  matrix: Option<&Matrix<K, L>>,
) -> Result<(), MlDsaError> {
  let mut rho_prime = ZeroizingBytes::<64>::zeroed();
  sampling::hash(&[&secret[32..64], random, mu], rho_prime.as_mut_array());
  let mut y = vector::<L>();
  let mut z = vector::<L>();
  let mut w = vector::<K>();
  let mut challenge = Poly::zero();
  let mut packed_high = ZeroizingBytes::<192>::zeroed();
  let w1_len = p.w1_bits.strict_mul(32);
  let z_len = p.z_bits.strict_mul(32);
  let hints_start = p.challenge_bytes.strict_add(L.strict_mul(z_len));
  let mut commitment = ZeroizingBytes::<64>::zeroed();

  // FIPS 204 potential corrections (2026-07-31): the minimum cap is 821.
  // Each attempt consumes L nonces; 821*7 remains below 2^16.
  for attempt in 0usize..821 {
    signature.fill(0);
    // Nonces stay attempt·L + i; consecutive pairs share one two-state Keccak schedule.
    let first_nonce = attempt.strict_mul(L);
    let (pairs, last) = y.as_chunks_mut::<2>();
    for (pair_index, [first, second]) in pairs.iter_mut().enumerate() {
      let i = first_nonce.strict_add(pair_index.strict_mul(2));
      sampling::mask_pair(
        rho_prime.as_array(),
        [nonce(i), nonce(i.strict_add(1))],
        p,
        [first, second],
      );
    }
    if let Some(y) = last.first_mut() {
      sampling::mask(
        rho_prime.as_array(),
        nonce(first_nonce.strict_add(L).strict_sub(1)),
        p,
        y,
      );
    }
    for (z, y) in z.iter_mut().zip(&y) {
      z.copy_from(y);
      z.ntt();
    }
    let mut hash = crate::hashes::crypto::keccak::KeccakCore::<136>::default();
    hash.update(mu);
    // An encoded key expands rows in pairs, as verification does; K is even for every parameter set.
    const { assert!(K.is_multiple_of(2) && L > 0) };
    for (first, [row_a, row_b]) in (0usize..).step_by(2).zip(w.as_chunks_mut::<2>().0) {
      if let Some(matrix) = matrix {
        matrix.row_ntt(first, &z, row_a);
        matrix.row_ntt(first.strict_add(1), &z, row_b);
      } else {
        matrix_rows_ntt(&secret[..32], first, &z, [row_a, row_b])?;
      }
    }
    // The matrix product consumed NTT(y). The response overwrites all of z below.
    let high = &mut z[0];
    for row in &mut w {
      row.inverse_ntt();
      row.high_bits_into(p.gamma2, high);
      encoding::pack(high, p.w1_bits, None, &mut packed_high.as_mut_array()[..w1_len]);
      hash.update(&packed_high.as_array()[..w1_len]);
    }
    hash
      .finalize_xof(0x1f)
      .squeeze_into(&mut commitment.as_mut_array()[..p.challenge_bytes]);
    sampling::challenge(&commitment.as_array()[..p.challenge_bytes], p.tau, &mut challenge)?;
    challenge.ntt();
    let mut invalid = 0u32;
    for ((z, y), s1) in z.iter_mut().zip(&y).zip(&state.s1) {
      z.product(&challenge, &s1.0);
      z.inverse_ntt();
      z.add_assign(y);
      invalid |= z.exceeds_bound(p.gamma1.strict_sub(p.beta));
    }
    // The response consumed y. Each product is dead after subtraction.
    let work = &mut y[0];
    for (row, s2) in w.iter_mut().zip(&state.s2) {
      work.product(&challenge, &s2.0);
      work.inverse_ntt();
      row.sub_assign(work);
      row.low_bits_into(p.gamma2, work);
      invalid |= work.exceeds_bound(p.gamma2.strict_sub(p.beta));
    }
    // This is the scheme's aggregate rejection decision, never an error oracle.
    if invalid != 0 {
      continue;
    }
    let mut count = 0usize;
    for (row, t0) in w.iter_mut().zip(&state.t0) {
      work.product(&challenge, &t0.0);
      work.inverse_ntt();
      invalid |= work.exceeds_bound(p.gamma2);
      // Candidate hints remain in the zeroizing polynomial owner until every
      // rejection check passes. The candidate controls no output addresses.
      count = count.strict_add(row.make_hints(work, p.gamma2));
    }
    if invalid != 0 || count > p.omega {
      continue;
    }
    // The accepted hint positions are part of the public signature.
    count = 0;
    for (i, row) in w.iter().enumerate() {
      for (j, &hint) in row.0.iter().enumerate() {
        if hint != 0 {
          signature[hints_start.strict_add(count)] = index_byte(j);
          count = count.strict_add(1);
        }
      }
      signature[hints_start.strict_add(p.omega).strict_add(i)] = index_byte(count);
    }
    signature[..p.challenge_bytes].copy_from_slice(&commitment.as_array()[..p.challenge_bytes]);
    for (i, z) in z.iter().enumerate() {
      let start = p.challenge_bytes.strict_add(i.strict_mul(z_len));
      encoding::pack(
        z,
        p.z_bits,
        Some(p.gamma1),
        &mut signature[start..start.strict_add(z_len)],
      );
    }
    return Ok(());
  }
  Err(MlDsaError::RejectionLimit)
}

pub(super) fn verify<const K: usize, const L: usize>(
  public: &[u8],
  mu: &[u8; 64],
  signature: &[u8],
  p: Parameters,
) -> Result<(), MlDsaError> {
  verify_with_state::<K, L>(VerifyingKey::Encoded(public), mu, signature, p)
}

/// The verification key: an encoded key whose rows are expanded on demand, or
/// a prepared state.
#[derive(Clone, Copy)]
pub(super) enum VerifyingKey<'a, const K: usize, const L: usize> {
  Encoded(&'a [u8]),
  Prepared(&'a VerifyingState<K, L>),
}

pub(super) struct VerifyingState<const K: usize, const L: usize> {
  pub(super) tr: [u8; 64],
  matrix: Matrix<K, L>,
  t1: [[u32; 256]; K],
}

// SAFETY: the pattern below names every field, and each is `Zeroed`.
unsafe impl<const K: usize, const L: usize> Zeroed for VerifyingState<K, L> {}
const _: fn(&VerifyingState<1, 1>) = |VerifyingState { tr, matrix, t1 }| {
  zeroed::fields(tr);
  zeroed::fields(matrix);
  zeroed::fields(t1);
};

impl<const K: usize, const L: usize> VerifyingState<K, L> {
  // Copying one zero constant lets LLVM write caller storage in place. The
  // field-wise literal built a 64 KiB stack temporary for ML-DSA-87.
  const ZERO: Self = Self {
    tr: [0; 64],
    matrix: Matrix::zero(),
    t1: [[0; 256]; K],
  };

  pub(super) const fn zero() -> Self {
    Self::ZERO
  }

  /// Overwrite every field from `public` in place. All inputs are public.
  pub(super) fn prepare(&mut self, public: &[u8]) -> Result<(), MlDsaError> {
    self.matrix.expand_into(&public[..32])?;
    sampling::hash(&[public], &mut self.tr);
    let mut poly = Poly::zero();
    for (i, t1) in self.t1.iter_mut().enumerate() {
      decode_public_poly(public, i, &mut poly);
      t1.copy_from_slice(&poly.0);
    }
    Ok(())
  }
}

fn decode_public_poly(public: &[u8], i: usize, t1: &mut Poly) {
  let start = 32usize.strict_add(i.strict_mul(320));
  encoding::unpack_raw(&public[start..start.strict_add(320)], 10, t1);
  for x in &mut t1.0 {
    *x <<= 13;
  }
  t1.ntt();
}

pub(super) fn verify_with_state<const K: usize, const L: usize>(
  key: VerifyingKey<'_, K, L>,
  mu: &[u8; 64],
  signature: &[u8],
  p: Parameters,
) -> Result<(), MlDsaError> {
  if !encoding::valid_signature_structure(signature, p) {
    return Err(MlDsaError::InvalidSignature);
  }
  let mut z = vector::<L>();
  let z_len = p.z_bits.strict_mul(32);
  for (i, z) in z.iter_mut().enumerate() {
    let start = p.challenge_bytes.strict_add(i.strict_mul(z_len));
    encoding::unpack(&signature[start..start.strict_add(z_len)], p.z_bits, p.gamma1, z);
    // The response norm completes `encoding::valid_signature` on this single decoding.
    if z.exceeds_bound(p.gamma1.strict_sub(p.beta)) != 0 {
      return Err(MlDsaError::InvalidSignature);
    }
    z.ntt();
  }
  let hints = &signature[p.challenge_bytes.strict_add(L.strict_mul(z_len))..];
  let mut challenge = Poly::zero();
  // Verification challenges are public; only unpublished signing candidates
  // need the fixed-address sampler.
  sampling::challenge_public(&signature[..p.challenge_bytes], p.tau, &mut challenge)?;
  challenge.ntt();
  // Rows are taken in pairs, so an encoded key expands both rows' entries of each column
  // with one two-state stream; K is even for every parameter set.
  const { assert!(K.is_multiple_of(2)) };
  let mut rows = [Poly::zero(), Poly::zero()];
  let mut t1 = Poly::zero();
  let mut work = Poly::zero();
  let mut packed = [0u8; 192];
  let w1_len = p.w1_bits.strict_mul(32);
  let mut hash = crate::hashes::crypto::keccak::KeccakCore::<136>::default();
  hash.update(mu);
  let mut hint_start = 0usize;
  for first in (0..K).step_by(2) {
    let [row_a, row_b] = &mut rows;
    match key {
      VerifyingKey::Prepared(state) => {
        state.matrix.row_ntt(first, &z, row_a);
        state.matrix.row_ntt(first.strict_add(1), &z, row_b);
      }
      VerifyingKey::Encoded(public) => matrix_rows_ntt(&public[..32], first, &z, [row_a, row_b])?,
    }
    for (i, row) in (first..).zip(&mut rows) {
      // w'ᵢ = NTT⁻¹(Âᵢ·ẑ − ĉ·t̂1ᵢ·2^d): both terms are NTT-domain Montgomery
      // residues, so one inverse transform covers their difference.
      match key {
        VerifyingKey::Prepared(state) => work.product(&challenge, &state.t1[i]),
        VerifyingKey::Encoded(public) => {
          decode_public_poly(public, i, &mut t1);
          work.product(&challenge, &t1.0);
        }
      }
      row.sub_assign(&work);
      row.inverse_ntt();
      // The validated hint positions of row i are strictly increasing and below N.
      let hint_end = usize::from(hints[p.omega.strict_add(i)]);
      let mut row_hints = [0u32; 256];
      for &position in &hints[hint_start..hint_end] {
        row_hints[usize::from(position)] = 1;
      }
      row.use_hints(&row_hints, p.gamma2);
      hint_start = hint_end;
      encoding::pack(row, p.w1_bits, None, &mut packed[..w1_len]);
      hash.update(&packed[..w1_len]);
    }
  }
  let mut expected = [0u8; 64];
  hash.finalize_xof(0x1f).squeeze_into(&mut expected[..p.challenge_bytes]);
  if expected[..p.challenge_bytes] != signature[..p.challenge_bytes] {
    return Err(MlDsaError::InvalidSignature);
  }
  Ok(())
}

#[cfg(test)]
pub(super) mod tests {
  use super::SigningState;

  /// Report whether every transformed secret polynomial is zero.
  pub(in crate::auth::mldsa) fn is_clear<const K: usize, const L: usize>(state: &SigningState<K, L>) -> bool {
    state
      .s1
      .iter()
      .chain(&state.s2)
      .chain(&state.t0)
      .all(|poly| poly.0.iter().all(|&x| x == 0))
  }
}
