//! FIPS 204 Algorithms 29–34, with Appendix C output bounds.

use super::{
  MlDsaError, Parameters,
  poly::{N, Poly, Q, select, to_montgomery},
};
use crate::{
  hashes::crypto::keccak::{
    KeccakCore, KeccakXof, PublicKeccakXof, secret, xof_seeded_32_2_pair, xof_seeded_32_2_quad, xof_seeded_32_2_triple,
  },
  secret::ZeroizingBytes,
};

const NOISE_BYTES: usize = 481;
const NOISE_CANDIDATES: usize = NOISE_BYTES * 2;
const NOISE_INPUT_PLANE_BYTES: usize = 4 * 8;
const NOISE_PLANE_BYTES: usize = 4 * 4 * 8;
// Keep the acceptance mask and running count in the same cleanup owners as
// their input/output planes. Helpers borrow these owners across calls.
const NOISE_INPUT_BYTES: usize = NOISE_INPUT_PLANE_BYTES + 8;
const NOISE_STATE_BYTES: usize = NOISE_PLANE_BYTES + 4;
pub(super) const CHALLENGE_BYTES: usize = 221;
/// Sixteen-byte windows over the challenge candidates `8..CHALLENGE_BYTES` for
/// vector scans. The last window ends at the buffer end and overlaps its
/// predecessor; a repeated candidate cannot change a minimum.
#[cfg(any(
  test,
  all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows"),
    not(miri),
    not(feature = "portable-only")
  ),
  all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux"),
    target_feature = "neon",
    not(feature = "portable-only")
  )
))]
pub(super) const CHALLENGE_WINDOWS: [usize; 14] = [8, 24, 40, 56, 72, 88, 104, 120, 136, 152, 168, 184, 200, 205];

/// Return one when `value` is non-zero and zero otherwise.
#[inline]
const fn nonzero_bit(value: u32) -> u32 {
  (value | value.wrapping_neg()) >> 31
}

/// Compare values known to be below 2^31 without data-dependent control flow.
#[inline]
const fn less_than_bit(left: u32, right: u32) -> u32 {
  left.wrapping_sub(right) >> 31
}

#[inline]
const fn equal_bit(left: u32, right: u32) -> u32 {
  nonzero_bit(left ^ right) ^ 1
}

#[inline]
fn mask_u64(choice: u32) -> u64 {
  // Each caller supplies one bit. Hide that range before widening so LLVM
  // cannot replace word selections with branches on secret sampler state.
  0u64.wrapping_sub(u64::from(crate::traits::ct::opaque(choice)))
}

#[inline]
fn popcount_u64(mut value: u64) -> u32 {
  // These word-parallel additions and subtraction are intentionally modular.
  value = value.wrapping_sub((value >> 1) & 0x5555_5555_5555_5555);
  value = (value & 0x3333_3333_3333_3333).wrapping_add((value >> 2) & 0x3333_3333_3333_3333);
  value = value.wrapping_add(value >> 4) & 0x0f0f_0f0f_0f0f_0f0f;
  value = value.wrapping_add(value >> 8);
  value = value.wrapping_add(value >> 16);
  value = value.wrapping_add(value >> 32);
  u32::try_from(value & 0x7f).expect("a 64-bit population count fits u32")
}

#[inline]
fn read_u64_word<const BYTES: usize>(bytes: &[u8; BYTES], word: usize) -> u64 {
  let offset = word.strict_mul(8);
  u64::from_le_bytes(
    bytes[offset..offset.strict_add(8)]
      .try_into()
      .expect("fixed-width word"),
  )
}

#[inline]
fn write_u64_word<const BYTES: usize>(bytes: &mut [u8; BYTES], word: usize, value: u64) {
  let offset = word.strict_mul(8);
  bytes[offset..offset.strict_add(8)].copy_from_slice(&value.to_le_bytes());
}

// Keep compression and positioning in one call so the caller passes only owners, rather than
// retaining scalar bookkeeping across calls. Changes to this boundary require linked spill and
// cleanup review.
//
// The four planes of a block share its acceptance mask and the running count. So the compress
// network, the shift selections, and the word selections are built once and applied to all four.
#[inline(never)]
fn append_noise_planes(planes: &mut [u8; NOISE_STATE_BYTES], input: &[u8; NOISE_INPUT_BYTES]) {
  let acceptance = read_u64_word(input, 4);
  let mut packed: [u64; 4] = core::array::from_fn(|plane| read_u64_word(input, plane) & acceptance);
  // Hacker's Delight compress-right network: fixed shifts and register masks move the bits that
  // `acceptance` selects to the bottom of each word, in their original order.
  let mut mask = acceptance;
  let mut movable = !mask << 1;
  for bit in 0..6 {
    let mut prefix = movable ^ (movable << 1);
    prefix ^= prefix << 2;
    prefix ^= prefix << 4;
    prefix ^= prefix << 8;
    prefix ^= prefix << 16;
    prefix ^= prefix << 32;
    let selected = prefix & mask;
    mask = (mask ^ selected) | (selected >> (1 << bit));
    for value in &mut packed {
      let moved = *value & selected;
      *value = (*value ^ moved) | (moved >> (1 << bit));
    }
    movable &= !prefix;
  }
  // Place the packed bits at the running count: `low` in word `count / 64`, and the bits that
  // cross into the next word in `high`. Each shift is six fixed steps under register masks.
  let accepted = u32::from_le_bytes(planes[NOISE_PLANE_BYTES..].try_into().expect("four count bytes"));
  let word_index = accepted >> 6;
  let bit_index = accepted & 63;
  let high_shift = bit_index.wrapping_neg() & 63;
  let mut low = packed;
  let mut high = packed;
  for bit in 0..6 {
    let distance = 1 << bit;
    let left = mask_u64((bit_index >> bit) & 1);
    let right = mask_u64((high_shift >> bit) & 1);
    for (low, high) in low.iter_mut().zip(&mut high) {
      *low = (*low & !left) | ((*low << distance) & left);
      *high = (*high & !right) | ((*high >> distance) & right);
    }
  }
  let crosses = mask_u64(nonzero_bit(bit_index));
  for word in 0..4u32 {
    let low_mask = mask_u64(equal_bit(word_index, word));
    let high_mask = mask_u64(equal_bit(word_index.strict_add(1), word)) & crosses;
    for (plane, (low, high)) in low.iter().zip(&high).enumerate() {
      let output_word = plane
        .strict_mul(4)
        .strict_add(usize::try_from(word).expect("word index fits usize"));
      let output = read_u64_word(planes, output_word);
      write_u64_word(planes, output_word, output | (low & low_mask) | (high & high_mask));
    }
  }
  // There are only 962 candidates. Modular addition avoids an overflow-check branch on the
  // secret-derived count, even in debug builds.
  planes[NOISE_PLANE_BYTES..].copy_from_slice(&accepted.wrapping_add(popcount_u64(acceptance)).to_le_bytes());
}

pub(super) fn xof<const RATE: usize>(parts: &[&[u8]]) -> KeccakXof<RATE> {
  let mut state = KeccakCore::<RATE>::default();
  for part in parts {
    state.update(part);
  }
  state.finalize_xof(0x1f)
}

/// SHAKE256 of secret (or conservatively scrubbed) input, through the shared
/// scrubbed Keccak worker.
pub(super) fn hash(parts: &[&[u8]], out: &mut [u8]) {
  secret::shake256(parts, out);
}

pub(super) fn matrix(rho: &[u8], row: u8, column: u8, out: &mut [u32; N]) -> Result<(), MlDsaError> {
  let mut reader = xof::<168>(&[rho, &[column, row]]);
  let mut block = [0u8; 168];
  let mut count = 0usize;
  let mut remaining = 298usize;
  // At least 894 bytes are required by FIPS 204 Appendix C.
  while remaining != 0 {
    let candidates = remaining.min(56);
    let bytes = &mut block[..candidates.strict_mul(3)];
    reader.squeeze_into(bytes);
    count = uniform(bytes, out, count);
    if count == N {
      return Ok(());
    }
    remaining = remaining.strict_sub(candidates);
  }
  Err(MlDsaError::RejectionLimit)
}

/// Append the Montgomery form of each three-byte candidate below q, in order, until `out`
/// holds N coefficients; return the new count. Candidates come from the public rho seed.
#[inline]
fn uniform(bytes: &[u8], out: &mut [u32; N], count: usize) -> usize {
  cfg_select! {
    all(
      target_arch = "aarch64",
      any(target_os = "macos", target_os = "linux"),
      target_feature = "neon",
      not(feature = "portable-only")
    ) => {{
      // SAFETY: This branch requires compile-time NEON on macOS/Linux AArch64.
      unsafe { super::poly::aarch64::uniform(bytes, out, count) }
    }}
    all(
      target_arch = "x86_64",
      any(target_os = "linux", target_os = "windows"),
      not(miri),
      not(feature = "portable-only")
    ) => {{
      if crate::platform::caps().has(crate::platform::caps::x86::AVX2) {
        // SAFETY: Cached capability detection establishes CPU and OS AVX2 support.
        return unsafe { super::poly::x86_64::uniform(bytes, out, count) };
      }
      uniform_portable(bytes, out, count)
    }}
    _ => uniform_portable(bytes, out, count),
  }
}

/// The scalar authority for [`uniform`].
pub(in crate::auth::mldsa) fn uniform_portable(bytes: &[u8], out: &mut [u32; N], mut count: usize) -> usize {
  for candidate in bytes.as_chunks::<3>().0 {
    if count == N {
      break;
    }
    let value = u32::from_le_bytes([candidate[0], candidate[1], candidate[2] & 0x7f, 0]);
    if value < Q {
      out[count] = to_montgomery(value);
      count = count.strict_add(1);
    }
  }
  count
}

/// Expand the matrix entries at two `(row, column)` positions together.
///
/// Both streams and their rejection decisions depend only on the public rho seed. Their
/// squeeze positions stay equal so the shared Keccak backend can permute two independent
/// states together. Each stream retains the 298-candidate bound.
pub(super) fn matrix_pair(
  rho: &[u8],
  positions: [(u8, u8); 2],
  out_a: &mut [u32; N],
  out_b: &mut [u32; N],
) -> Result<(), MlDsaError> {
  let seed = rho.try_into().expect("ML-DSA rho is 32 bytes");
  let [(row_a, column_a), (row_b, column_b)] = positions;
  let (mut a, mut b) = xof_seeded_32_2_pair::<168>(0x1f, seed, (column_a, row_a), (column_b, row_b));
  let mut block_a = [0u8; 168];
  let mut block_b = [0u8; 168];
  let mut counts = [0usize; 2];
  let mut remaining = 298usize;
  while remaining != 0 {
    let candidates = remaining.min(56);
    let bytes = candidates.strict_mul(3);
    PublicKeccakXof::squeeze_pair_into(&mut a, &mut b, &mut block_a[..bytes], &mut block_b[..bytes]);
    counts[0] = uniform(&block_a[..bytes], out_a, counts[0]);
    counts[1] = uniform(&block_b[..bytes], out_b, counts[1]);
    if counts == [N; 2] {
      return Ok(());
    }
    remaining = remaining.strict_sub(candidates);
  }
  Err(MlDsaError::RejectionLimit)
}

/// Expand four public matrix entries with equal squeeze positions. Each stream
/// keeps its own coefficient count and the same 298-candidate bound as [`matrix`].
pub(super) fn matrix_quad(rho: &[u8], positions: [(u8, u8); 4], outputs: [&mut [u32; N]; 4]) -> Result<(), MlDsaError> {
  let seed = rho.try_into().expect("ML-DSA rho is 32 bytes");
  let [
    (row_a, column_a),
    (row_b, column_b),
    (row_c, column_c),
    (row_d, column_d),
  ] = positions;
  let (mut a, mut b, mut c, mut d) = xof_seeded_32_2_quad::<168>(
    0x1f,
    seed,
    (column_a, row_a),
    (column_b, row_b),
    (column_c, row_c),
    (column_d, row_d),
  );
  let [out_a, out_b, out_c, out_d] = outputs;
  let mut blocks = [[0u8; 168]; 4];
  let mut counts = [0usize; 4];
  let mut remaining = 298usize;
  while remaining != 0 {
    let candidates = remaining.min(56);
    let bytes = candidates.strict_mul(3);
    let [block_a, block_b, block_c, block_d] = &mut blocks;
    PublicKeccakXof::squeeze_quad_into(
      [&mut a, &mut b, &mut c, &mut d],
      [
        &mut block_a[..bytes],
        &mut block_b[..bytes],
        &mut block_c[..bytes],
        &mut block_d[..bytes],
      ],
    );
    counts[0] = uniform(&block_a[..bytes], out_a, counts[0]);
    counts[1] = uniform(&block_b[..bytes], out_b, counts[1]);
    counts[2] = uniform(&block_c[..bytes], out_c, counts[2]);
    counts[3] = uniform(&block_d[..bytes], out_d, counts[3]);
    if counts == [N; 4] {
      return Ok(());
    }
    remaining = remaining.strict_sub(candidates);
  }
  Err(MlDsaError::RejectionLimit)
}

/// Three public matrix streams, preserving each stream's coefficient order and
/// the same 298-candidate bound as [`matrix`].
pub(super) fn matrix_triple(
  rho: &[u8],
  positions: [(u8, u8); 3],
  outputs: [&mut [u32; N]; 3],
) -> Result<(), MlDsaError> {
  let seed = rho.try_into().expect("ML-DSA rho is 32 bytes");
  let [(row_a, column_a), (row_b, column_b), (row_c, column_c)] = positions;
  let (mut a, mut b, mut c) =
    xof_seeded_32_2_triple::<168>(0x1f, seed, (column_a, row_a), (column_b, row_b), (column_c, row_c));
  let [out_a, out_b, out_c] = outputs;
  let mut blocks = [[0u8; 168]; 3];
  let mut counts = [0usize; 3];
  let mut remaining = 298usize;
  while remaining != 0 {
    let candidates = remaining.min(56);
    let bytes = candidates.strict_mul(3);
    let [block_a, block_b, block_c] = &mut blocks;
    PublicKeccakXof::squeeze_triple_into(
      &mut a,
      &mut b,
      &mut c,
      &mut block_a[..bytes],
      &mut block_b[..bytes],
      &mut block_c[..bytes],
    );
    counts[0] = uniform(&block_a[..bytes], out_a, counts[0]);
    counts[1] = uniform(&block_b[..bytes], out_b, counts[1]);
    counts[2] = uniform(&block_c[..bytes], out_c, counts[2]);
    if counts == [N; 3] {
      return Ok(());
    }
    remaining = remaining.strict_sub(candidates);
  }
  Err(MlDsaError::RejectionLimit)
}

pub(super) fn noise(seed: &[u8; 64], nonce: u16, eta: u32, out: &mut Poly) -> Result<(), MlDsaError> {
  let mut bytes = ZeroizingBytes::<NOISE_BYTES>::zeroed();
  hash(&[seed, &nonce.to_le_bytes()], bytes.as_mut_array());
  noise_from_bytes(bytes.as_array(), eta, out)
}

/// [`noise`] for two nonces, with both SHAKE256 streams permuted together where supported.
pub(super) fn noise_pair(
  seed: &[u8; 64],
  nonces: [u16; 2],
  eta: u32,
  [first, second]: [&mut Poly; 2],
) -> Result<(), MlDsaError> {
  let mut bytes_first = ZeroizingBytes::<NOISE_BYTES>::zeroed();
  let mut bytes_second = ZeroizingBytes::<NOISE_BYTES>::zeroed();
  secret::shake256_seeded64_pair(seed, nonces, [bytes_first.as_mut_array(), bytes_second.as_mut_array()]);
  noise_from_bytes(bytes_first.as_array(), eta, first)?;
  noise_from_bytes(bytes_second.as_array(), eta, second)
}

/// Bit `bit` of each nibble of `word`: nibble `i` gives bit `i` of the result.
#[inline]
fn nibble_plane(word: u64, bit: u32) -> u64 {
  let mut plane = (word >> bit) & 0x1111_1111_1111_1111;
  plane = (plane | (plane >> 3)) & 0x0303_0303_0303_0303;
  plane = (plane | (plane >> 6)) & 0x000f_000f_000f_000f;
  plane = (plane | (plane >> 12)) & 0x0000_00ff_0000_00ff;
  (plane | (plane >> 24)) & 0xffff
}

/// The inverse of [`nibble_plane`] for bit zero: bit `i` of the low 16 bits of `plane` goes to bit `4 * i`.
#[inline]
fn spread_plane(plane: u64) -> u64 {
  let mut spread = plane & 0xffff;
  spread = (spread | (spread << 24)) & 0x0000_00ff_0000_00ff;
  spread = (spread | (spread << 12)) & 0x000f_000f_000f_000f;
  spread = (spread | (spread << 6)) & 0x0303_0303_0303_0303;
  (spread | (spread << 3)) & 0x1111_1111_1111_1111
}

/// Write the four bit planes of the 64 candidates of `block`, and the plane of the accepted
/// candidates among `valid`, into `input`. Candidate `i` is nibble `i` of the little-endian block.
fn noise_input_planes(block: &[u8; 32], valid: u64, eta: u32, input: &mut [u8; NOISE_INPUT_BYTES]) {
  let (words, _) = block.as_chunks::<8>();
  for bit in 0..4 {
    let mut plane = 0u64;
    for (index, word) in (0u32..).zip(words) {
      plane |= nibble_plane(u64::from_le_bytes(*word), bit) << index.strict_mul(16);
    }
    write_u64_word(input, usize::try_from(bit).expect("plane index fits usize"), plane);
  }
  let [b0, b1, b2, b3] = core::array::from_fn(|bit| read_u64_word(input, bit));
  // FIPS 204 CoeffFromHalfByte rejects nibble 15 for eta = 2, and nibbles 9 to 15 for eta = 4.
  let rejected = if eta == 2 {
    b0 & b1 & b2 & b3
  } else {
    b3 & (b0 | b1 | b2)
  };
  write_u64_word(input, 4, !rejected & valid);
}

fn noise_from_bytes(bytes: &[u8; NOISE_BYTES], eta: u32, out: &mut Poly) -> Result<(), MlDsaError> {
  // Each 32-byte block holds 64 candidates. The last block is partial, and its zero padding
  // decodes to admissible nibbles, so only its first candidates are valid.
  const LAST_VALID: u64 = (1u64 << NOISE_CANDIDATES.strict_rem(64)).wrapping_sub(1);
  let mut output_planes = ZeroizingBytes::<NOISE_STATE_BYTES>::zeroed();
  let mut input_planes = ZeroizingBytes::<NOISE_INPUT_BYTES>::zeroed();
  let (blocks, tail) = bytes.as_chunks::<32>();
  let mut last = ZeroizingBytes::<32>::zeroed();
  last.as_mut_array()[..tail.len()].copy_from_slice(tail);
  let blocks = blocks.iter().map(|block| (block, u64::MAX));
  for (block, valid) in blocks.chain(core::iter::once((last.as_array(), LAST_VALID))) {
    noise_input_planes(block, valid, eta, input_planes.as_mut_array());
    append_noise_planes(output_planes.as_mut_array(), input_planes.as_array());
  }

  // Sixteen coefficients at a time: output word `group / 4` of each plane holds their bits.
  for (group, outputs) in out.0.as_chunks_mut::<16>().0.iter_mut().enumerate() {
    let shift = group.strict_rem(4).strict_mul(16);
    let mut nibbles = 0u64;
    for plane in 0usize..4 {
      let output_word = plane.strict_mul(4).strict_add(group / 4);
      nibbles |= spread_plane(read_u64_word(output_planes.as_array(), output_word) >> shift) << plane;
    }
    for (index, output) in (0u32..).zip(outputs) {
      let n = u32::try_from((nibbles >> index.strict_mul(4)) & 15).expect("a nibble fits u32");
      // For eta=2, reduce the accepted range 0..15 modulo five. For every n
      // below 16, floor(n / 5) == (13 * n) >> 6. The multiply-shift contains no
      // comparison that LLVM could lower to a branch on this secret value.
      // eta is a public parameter-set constant.
      let value = if eta == 2 {
        n.wrapping_sub(5u32.wrapping_mul(n.wrapping_mul(13) >> 6))
      } else {
        n
      };
      // `value` is in 0..=2*eta, so eta+q-value is in [q-eta, q+eta] within
      // [0, 2q). The shared reduction keeps its correction behind the register
      // barrier; wrapping arithmetic keeps overflow checks off this value.
      *output = super::poly::reduce(eta.wrapping_add(Q).wrapping_sub(value));
    }
  }

  let accepted = u32::from_le_bytes(
    output_planes.as_array()[NOISE_PLANE_BYTES..]
      .try_into()
      .expect("four count bytes"),
  );
  if less_than_bit(accepted, 256) == 0 {
    Ok(())
  } else {
    Err(MlDsaError::RejectionLimit)
  }
}

pub(super) fn mask(seed: &[u8], nonce: u16, p: Parameters, out: &mut Poly) {
  let mut bytes = ZeroizingBytes::<640>::zeroed();
  let len = p.z_bits.strict_mul(32);
  hash(&[seed, &nonce.to_le_bytes()], &mut bytes.as_mut_array()[..len]);
  super::encoding::unpack(&bytes.as_array()[..len], p.z_bits, p.gamma1, out);
}

/// [`mask`] for two nonces, with both SHAKE256 streams permuted together where supported.
pub(super) fn mask_pair(seed: &[u8; 64], nonces: [u16; 2], p: Parameters, [first, second]: [&mut Poly; 2]) {
  let mut bytes_first = ZeroizingBytes::<640>::zeroed();
  let mut bytes_second = ZeroizingBytes::<640>::zeroed();
  let len = p.z_bits.strict_mul(32);
  secret::shake256_seeded64_pair(
    seed,
    nonces,
    [
      &mut bytes_first.as_mut_array()[..len],
      &mut bytes_second.as_mut_array()[..len],
    ],
  );
  super::encoding::unpack(&bytes_first.as_array()[..len], p.z_bits, p.gamma1, first);
  super::encoding::unpack(&bytes_second.as_array()[..len], p.z_bits, p.gamma1, second);
}

pub(super) fn challenge(seed: &[u8], tau: usize, out: &mut Poly) -> Result<(), MlDsaError> {
  let mut bytes = ZeroizingBytes::<CHALLENGE_BYTES>::zeroed();
  hash(&[seed], bytes.as_mut_array());
  challenge_from_bytes(bytes.as_array(), tau, out)
}

pub(super) fn challenge_public(seed: &[u8], tau: usize, out: &mut Poly) -> Result<(), MlDsaError> {
  let mut bytes = ZeroizingBytes::<CHALLENGE_BYTES>::zeroed();
  hash(&[seed], bytes.as_mut_array());
  let b = bytes.as_array();
  let mut signs = u64::from_le_bytes(b[..8].try_into().expect("fixed challenge sign prefix"));
  let mut offset = 8usize;
  out.0.fill(0);
  for i in N.strict_sub(tau)..N {
    let j = loop {
      let Some(&candidate) = b.get(offset) else {
        return Err(MlDsaError::RejectionLimit);
      };
      offset = offset.strict_add(1);
      if usize::from(candidate) <= i {
        break usize::from(candidate);
      }
    };
    let sign = select(1, Q.strict_sub(1), u32::from(signs & 1 != 0));
    out.0[i] = out.0[j];
    out.0[j] = sign;
    signs >>= 1;
  }
  Ok(())
}

fn challenge_from_bytes(bytes: &[u8; CHALLENGE_BYTES], tau: usize, out: &mut Poly) -> Result<(), MlDsaError> {
  if challenge_from_bytes_valid(bytes, tau, out) == 1 {
    Ok(())
  } else {
    Err(MlDsaError::RejectionLimit)
  }
}

cfg_select! {
  all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux"),
    target_feature = "neon",
    not(feature = "portable-only")
  ) => {
    /// Run the fixed candidate scan on NEON, which these targets require at compile time.
    fn challenge_first_candidate(bytes: &[u8; CHALLENGE_BYTES], offset: u32, limit: u32) -> u32 {
      // SAFETY: This configuration requires compile-time NEON on macOS/Linux AArch64.
      unsafe { super::poly::aarch64::challenge_first_candidate(bytes, offset, limit) }
    }
  }
  _ => {
    /// Run the fixed candidate scan on AVX2 when detected, otherwise portably.
    fn challenge_first_candidate(bytes: &[u8; CHALLENGE_BYTES], offset: u32, limit: u32) -> u32 {
      #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows"),
        not(miri),
        not(feature = "portable-only")
      ))]
      if crate::platform::caps().has(crate::platform::caps::x86::AVX2) {
        // SAFETY: Cached capability detection establishes CPU and OS AVX2 support.
        return unsafe { super::poly::x86_64::challenge_first_candidate(bytes, offset, limit) };
      }
      first_challenge_candidate(bytes, offset, limit)
    }
    /// Run the fixed placement scan on AVX2 when detected, otherwise portably.
    fn challenge_place(coefficients: &mut [u32; N], j: u32, sign: u32) -> u32 {
      #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows"),
        not(miri),
        not(feature = "portable-only")
      ))]
      if crate::platform::caps().has(crate::platform::caps::x86::AVX2) {
        // SAFETY: Cached capability detection establishes CPU and OS AVX2 support.
        return unsafe { super::poly::x86_64::challenge_place(coefficients, j, sign) };
      }
      place_challenge_coefficient(coefficients, j, sign)
    }
  }
}

// Keep one fixed scan out of the outer tau loop. Inlining lets LLVM hoist
// expanded secret bytes into many spill slots and greatly enlarges the frame.
#[cfg_attr(
  all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux"),
    target_feature = "neon",
    not(feature = "portable-only"),
    not(test)
  ),
  expect(dead_code, reason = "NEON targets always use the vector scan")
)]
#[inline(never)]
fn first_challenge_candidate(bytes: &[u8; CHALLENGE_BYTES], offset: u32, limit: u32) -> u32 {
  // Pack position above value so an unsigned minimum chooses the first
  // eligible byte. Independent candidates let the compiler parallelize the
  // fixed scan without a secret-dependent address or early exit.
  let mut first = u32::MAX;
  for (index, &candidate) in bytes[8..].iter().enumerate() {
    let position = u32::try_from(index)
      .expect("challenge buffer indices fit u32")
      .strict_add(8);
    let candidate = u32::from(candidate);
    let after_offset = less_than_bit(position, offset) ^ 1;
    let in_range = less_than_bit(limit, candidate) ^ 1;
    let packed = (position << 8) | candidate;
    let candidate = select(u32::MAX, packed, after_offset & in_range);
    cfg_select! {
      any(target_arch = "s390x", target_arch = "riscv64", target_arch = "riscv32") => {
        // Keep the minimum behind the same register barrier as selection. On
        // these targets an unprotected integer minimum can become a secret branch.
        first = select(first, candidate, u32::from(candidate < first));
      }
      _ => {
        first = first.min(candidate);
      }
    }
  }
  first
}

cfg_select! {
  all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux"),
    target_feature = "neon",
    not(feature = "portable-only")
  ) => {
    /// Sample the challenge with fixed-work scans of the XOF buffer and coefficients.
    ///
    /// NEON builds the coefficients as bytes `0`, `1` and `0xff`, so each placement scans sixteen
    /// coefficients per vector, then widens them once to canonical residues.
    fn challenge_from_bytes_valid(bytes: &[u8; CHALLENGE_BYTES], tau: usize, out: &mut Poly) -> u32 {
      let b = bytes;
      let mut signs = u64::from_le_bytes(b[..8].try_into().expect("fixed challenge sign prefix"));
      let mut offset = 8u32;
      let mut valid = 1u32;
      let mut coefficients = ZeroizingBytes::<N>::zeroed();
      for i in N.strict_sub(tau)..N {
        let i_u32 = u32::try_from(i).expect("ML-DSA polynomial indices fit u32");
        let first = challenge_first_candidate(b, offset, i_u32);
        let found = nonzero_bit(first ^ u32::MAX);
        let j = select(0, first & 255, found);
        offset = select(offset, (first >> 8).strict_add(1), found);
        valid &= found;
        // A signing candidate's challenge is not public until that candidate is
        // accepted. Scan both the XOF buffer and polynomial instead of indexing
        // either one with secret-derived rejection state. The sign byte is 1 for a
        // clear bit and 0xff for a set one.
        let sign = 1u8 | 0u8.wrapping_sub(u8::from(signs & 1 != 0));
        // SAFETY: This configuration requires compile-time NEON on macOS/Linux AArch64.
        let previous = unsafe { super::poly::aarch64::challenge_place_bytes(coefficients.as_mut_array(), j, sign) };
        let placed = select(u32::from(previous), u32::from(sign), equal_bit(i_u32, j));
        coefficients.as_mut_array()[i] = placed.to_le_bytes()[0];
        signs >>= 1;
      }
      // SAFETY: This configuration requires compile-time NEON on macOS/Linux AArch64.
      unsafe { super::poly::aarch64::challenge_expand(coefficients.as_array(), &mut out.0) };
      valid
    }
  }
  _ => {
    /// Write `sign` at coefficient `j` and return the coefficient it replaces.
    fn place_challenge_coefficient(coefficients: &mut [u32; N], j: u32, sign: u32) -> u32 {
      let mut previous = 0;
      for (index, coefficient) in coefficients.iter_mut().enumerate() {
        let index = u32::try_from(index).expect("ML-DSA polynomial indices fit u32");
        let hit = equal_bit(index, j);
        previous |= select(0, *coefficient, hit);
        *coefficient = select(*coefficient, sign, hit);
      }
      previous
    }
  }
}

/// Sample the challenge with fixed-work scans of the XOF buffer and coefficients.
#[cfg(not(all(
  target_arch = "aarch64",
  any(target_os = "macos", target_os = "linux"),
  target_feature = "neon",
  not(feature = "portable-only")
)))]
fn challenge_from_bytes_valid(bytes: &[u8; CHALLENGE_BYTES], tau: usize, out: &mut Poly) -> u32 {
  let b = bytes;
  let mut signs = u64::from_le_bytes(b[..8].try_into().expect("fixed challenge sign prefix"));
  let mut offset = 8u32;
  let mut valid = 1u32;
  out.0.fill(0);
  for i in N.strict_sub(tau)..N {
    let i_u32 = u32::try_from(i).expect("ML-DSA polynomial indices fit u32");
    let first = challenge_first_candidate(b, offset, i_u32);
    let found = nonzero_bit(first ^ u32::MAX);
    let j = select(0, first & 255, found);
    offset = select(offset, (first >> 8).strict_add(1), found);
    valid &= found;
    // A signing candidate's challenge is not public until that candidate is
    // accepted. Scan both the XOF buffer and polynomial instead of indexing
    // either one with secret-derived rejection state.
    let sign = select(1, Q.strict_sub(1), u32::from(signs & 1 != 0));
    let previous = challenge_place(&mut out.0, j, sign);
    out.0[i] = select(previous, sign, equal_bit(i_u32, j));
    signs >>= 1;
  }
  valid
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn challenge_windows_cover_every_candidate_position() {
    let mut covered = [false; CHALLENGE_BYTES];
    for start in CHALLENGE_WINDOWS {
      assert!(start >= 8 && start.strict_add(16) <= CHALLENGE_BYTES);
      covered[start..start.strict_add(16)].fill(true);
    }
    assert!(covered[8..].iter().all(|&position| position));
  }

  #[test]
  fn dispatched_challenge_scans_match_portable_scans() {
    // The sampler requests offsets 8..=221 and limits 196..=255; lower limits
    // and all-zero / all-0xff buffers also exercise the no-candidate sentinel.
    let mut state = 0x3c6e_f372_fe94_f82bu64;
    let mut next = || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };
    let mut buffers = vec![[0u8; CHALLENGE_BYTES], [0xff; CHALLENGE_BYTES]];
    for _ in 0..3 {
      let mut bytes = [0u8; CHALLENGE_BYTES];
      for byte in &mut bytes {
        *byte = next().to_le_bytes()[0];
      }
      buffers.push(bytes);
    }
    let last_offset = u32::try_from(CHALLENGE_BYTES).expect("challenge length fits u32");
    let limits: Vec<u32> = if cfg!(miri) {
      vec![0, 196, 255]
    } else {
      [0, 1, 7, 100, 127, 128].into_iter().chain(190..=255).collect()
    };
    for bytes in &buffers {
      for offset in 8..=last_offset {
        for &limit in &limits {
          assert_eq!(
            challenge_first_candidate(bytes, offset, limit),
            first_challenge_candidate(bytes, offset, limit),
            "offset {offset}, limit {limit}"
          );
        }
      }
    }

    let n = u32::try_from(N).expect("ML-DSA degree fits u32");
    for j in 0..n {
      cfg_select! {
        all(
          target_arch = "aarch64",
          any(target_os = "macos", target_os = "linux"),
          target_feature = "neon",
          not(feature = "portable-only")
        ) => {
          for sign in [1u8, 0xff] {
            let mut placed = [0u8; N];
            for coefficient in &mut placed {
              *coefficient = next().to_le_bytes()[0];
            }
            let mut expected = placed;
            let index = usize::try_from(j).expect("index fits usize");
            let replaced = expected[index];
            expected[index] = sign;
            // SAFETY: These targets require compile-time NEON.
            let previous = unsafe { super::super::poly::aarch64::challenge_place_bytes(&mut placed, j, sign) };
            assert_eq!((previous, placed), (replaced, expected), "j {j}");
          }
        }
        _ => {
          for sign in [1, Q.strict_sub(1)] {
            let mut dispatched = [0u32; N];
            for coefficient in &mut dispatched {
              *coefficient = u32::try_from(next() >> 32).expect("high half fits u32");
            }
            let mut portable = dispatched;
            assert_eq!(
              challenge_place(&mut dispatched, j, sign),
              place_challenge_coefficient(&mut portable, j, sign),
              "j {j}"
            );
            assert_eq!(dispatched, portable, "j {j}");
          }
        }
      }
    }
  }

  #[test]
  fn constant_time_challenge_matches_public_sampler() {
    // `challenge_public` is the independent variable-time sampler that verification uses.
    let seeds = if cfg!(miri) { 4u32 } else { 3_000 };
    for tau in [39, 49, 60] {
      for seed in 0..seeds {
        let seed = [seed.to_le_bytes(), [0x5a; 4]].concat();
        let (mut fixed, mut public) = (Poly::zero(), Poly::zero());
        let fixed_result = challenge(&seed, tau, &mut fixed);
        let public_result = challenge_public(&seed, tau, &mut public);
        assert_eq!(fixed_result.is_ok(), public_result.is_ok(), "tau {tau}");
        if fixed_result.is_ok() {
          assert_eq!(fixed.0, public.0, "tau {tau}");
        }
      }
    }
  }

  #[test]
  fn hash_parts_match_independent_shake256_across_rate_boundaries() {
    use tiny_keccak::Hasher as _;

    let mut input = [0u8; 409];
    for (index, byte) in input.iter_mut().enumerate() {
      *byte = u8::try_from(index % 251).expect("test byte fits u8");
    }
    for input_len in [0, 1, 66, 135, 136, 137, 271, 272, 273, 409] {
      let message = &input[..input_len];
      let mut oracle = tiny_keccak::Shake::v256();
      oracle.update(message);
      let mut expected = [0u8; 640];
      oracle.finalize(&mut expected);
      for split in [0, input_len / 2, input_len.min(135), input_len.min(136), input_len] {
        let parts = [&message[..split], &[][..], &message[split..]];
        for output_len in [0, 1, 32, 64, 135, 136, 137, 221, 272, 481, 576, 640] {
          let mut actual = [0xa5; 642];
          hash(&parts, &mut actual[1..output_len + 1]);
          assert_eq!(&actual[1..output_len + 1], &expected[..output_len]);
          assert_eq!(actual[0], 0xa5);
          assert!(actual[output_len + 1..].iter().all(|&byte| byte == 0xa5));
        }
      }
    }
  }

  #[test]
  fn paired_mask_matches_independent_shake256_streams() {
    use tiny_keccak::Hasher as _;

    let mut seed = [0u8; 64];
    for (index, byte) in seed.iter_mut().enumerate() {
      *byte = u8::try_from(index.strict_mul(37) % 251).expect("test byte fits u8");
    }
    for p in [super::super::P44, super::super::P65, super::super::P87] {
      let len = p.z_bits.strict_mul(32);
      for nonces in [[0u16, 1], [4, 5], [0x00ff, 0x0100], [0xfffe, 0xffff], [7, 7]] {
        let mut paired = [Poly::zero(), Poly::zero()];
        let [first, second] = &mut paired;
        mask_pair(&seed, nonces, p, [first, second]);
        for (poly, nonce) in paired.iter().zip(nonces) {
          // Independent oracle: SHAKE256(seed || nonce) from tiny_keccak, unpacked like FIPS 204.
          let mut oracle = tiny_keccak::Shake::v256();
          oracle.update(&seed);
          oracle.update(&nonce.to_le_bytes());
          let mut bytes = [0u8; 640];
          oracle.finalize(&mut bytes[..len]);
          let mut expected = Poly::zero();
          super::super::encoding::unpack(&bytes[..len], p.z_bits, p.gamma1, &mut expected);
          assert_eq!(poly.0, expected.0, "nonce {nonce}");
          let mut single = Poly::zero();
          mask(&seed, nonce, p, &mut single);
          assert_eq!(poly.0, single.0, "nonce {nonce}");
        }
      }
    }
  }

  #[test]
  fn parallel_matrix_preserves_stream_order_and_coefficients() {
    // Compare distinct production paths: paired public SHAKE against the
    // original scalar stream, including reversed and repeated coordinates.
    for seed_byte in [0u8, 1, 127, 255] {
      for row in 0..8 {
        // Same-row pairs, cross-row pairs (verification pairs rows), and repeats.
        for positions in [
          [(row, 0), (row, 1)],
          [(row, 4), (row, 5)],
          [(row, 6), (row, 0)],
          [(row, 2), (row, 2)],
          [(row, 4), (row ^ 1, 4)],
          [(row, 6), (7 - row, 3)],
        ] {
          let seed = [seed_byte; 32];
          let mut a = [0; N];
          let mut b = [0; N];
          let mut expected_a = [0; N];
          let mut expected_b = [0; N];
          matrix(&seed, positions[0].0, positions[0].1, &mut expected_a).expect("scalar matrix");
          matrix(&seed, positions[1].0, positions[1].1, &mut expected_b).expect("scalar matrix");
          matrix_pair(&seed, positions, &mut a, &mut b).expect("paired matrix");
          assert_eq!(a, expected_a);
          assert_eq!(b, expected_b);
          let positions = [positions[0], positions[1], (7 - row, 0), (row, 7)];
          let mut quad = [[0; N]; 4];
          let [a, b, c, d] = &mut quad;
          matrix_quad(&seed, positions, [a, b, c, d]).expect("four-way matrix");
          for (actual, (row, column)) in quad.iter().zip(positions) {
            let mut expected = [0; N];
            matrix(&seed, row, column, &mut expected).expect("scalar matrix");
            assert_eq!(*actual, expected);
          }
          let positions = [positions[0], positions[1], positions[2]];
          let mut triple = [[0; N]; 3];
          let [a, b, c] = &mut triple;
          matrix_triple(&seed, positions, [a, b, c]).expect("three-way matrix");
          for (actual, (row, column)) in triple.iter().zip(positions) {
            let mut expected = [0; N];
            matrix(&seed, row, column, &mut expected).expect("scalar matrix");
            assert_eq!(*actual, expected);
          }
        }
      }
    }
  }

  #[test]
  fn dispatched_uniform_sampling_matches_scalar_authority() {
    // Random blocks, blocks with rejected candidates (2^23 - 1 and q) in varying positions, and
    // starting counts at and around the last full group exercise the vector fast path, its
    // scalar fallback and the N bound.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };
    let q = Q.to_le_bytes();
    for case in 0..64usize {
      let mut bytes = [0u8; 168];
      for byte in &mut bytes {
        *byte = next().to_le_bytes()[0];
      }
      if case % 2 == 1 {
        let reject = (case / 2) % 56;
        bytes[reject * 3..reject * 3 + 3].copy_from_slice(&[0xff, 0xff, 0x7f]);
        let other = (reject * 7 + 5) % 56;
        bytes[other * 3..other * 3 + 3].copy_from_slice(&q[..3]);
      }
      for len in [168, 165, 54, 24, 23, 3, 0] {
        for start in [0, 1, 200, N - 9, N - 8, N - 7, N - 1, N] {
          let mut fill = [0u32; N];
          for (i, x) in fill.iter_mut().enumerate() {
            *x = u32::try_from(i).expect("index fits u32");
          }
          let mut expected = fill;
          let expected_count = uniform_portable(&bytes[..len], &mut expected, start);
          let count = uniform(&bytes[..len], &mut fill, start);
          assert_eq!(
            (count, fill),
            (expected_count, expected),
            "case {case}, {len} bytes, start {start}"
          );
        }
      }
    }
  }

  fn set_nibble(bytes: &mut [u8; NOISE_BYTES], index: usize, nibble: u8) {
    if index & 1 == 0 {
      bytes[index / 2] = (bytes[index / 2] & 0xf0) | nibble;
    } else {
      bytes[index / 2] = (bytes[index / 2] & 0x0f) | (nibble << 4);
    }
  }

  #[test]
  fn bounded_noise_compaction_preserves_order_across_blocks() {
    // Cycle through every admissible nibble. FIPS 204 CoeffFromHalfByte maps
    // eta=2 nibbles 0..=14 to 2 - (b mod 5), and eta=4 nibbles 0..=8 to 4 - b.
    for (eta, admissible) in [(2, 15u8), (4, 9u8)] {
      let mut bytes = [0xff; NOISE_BYTES];
      let mut expected = [0u32; N];
      for (coefficient, output) in expected.iter_mut().enumerate() {
        let nibble = u8::try_from(coefficient % usize::from(admissible)).expect("test nibble fits u8");
        set_nibble(&mut bytes, coefficient.strict_mul(3), nibble);
        let value = if eta == 2 {
          u32::from(nibble % 5)
        } else {
          u32::from(nibble)
        };
        *output = if eta >= value { eta - value } else { Q - (value - eta) };
      }

      let mut output = Poly::zero();
      noise_from_bytes(&bytes, eta, &mut output).expect("exactly 256 candidates are admissible");
      assert_eq!(output.0, expected);
    }
  }

  #[test]
  fn bounded_noise_compaction_accepts_first_coefficients_and_reports_exhaustion() {
    for eta in [2, 4] {
      let mut output = Poly::zero();
      noise_from_bytes(&[0; NOISE_BYTES], eta, &mut output).expect("zero nibbles are admissible");
      assert!(output.0.iter().all(|&coefficient| coefficient == eta));

      let mut bytes = [0xff; NOISE_BYTES];
      for index in 0..N.strict_sub(1) {
        set_nibble(&mut bytes, index, 0);
      }
      assert_eq!(
        noise_from_bytes(&bytes, eta, &mut output),
        Err(MlDsaError::RejectionLimit)
      );
      // Only the final available nibble supplies coefficient 256. This also
      // checks that padding in the last 64-candidate block is never accepted.
      set_nibble(&mut bytes, NOISE_CANDIDATES.strict_sub(1), 0);
      noise_from_bytes(&bytes, eta, &mut output).expect("the final candidate completes the polynomial");
      assert!(output.0.iter().all(|&coefficient| coefficient == eta));
    }
  }

  #[test]
  fn bounded_challenge_scan_reports_exhaustion() {
    for tau in [super::super::P44.tau, super::super::P65.tau, super::super::P87.tau] {
      let mut output = Poly::zero();
      assert_eq!(
        challenge_from_bytes(&[0xff; CHALLENGE_BYTES], tau, &mut output),
        Err(MlDsaError::RejectionLimit)
      );
      let mut bytes = [0xff; CHALLENGE_BYTES];
      bytes[..8].fill(0);
      let start = CHALLENGE_BYTES.strict_sub(tau);
      for (candidate, index) in bytes[start..].iter_mut().zip(N.strict_sub(tau)..N) {
        *candidate = u8::try_from(index).expect("polynomial index fits a byte");
      }
      // Reject the prefix, then select j=i for each remaining coefficient.
      // The last selection consumes byte 221; zero sign bits select +1.
      challenge_from_bytes(&bytes, tau, &mut output).expect("the final byte completes the challenge");
      assert!(
        output.0[..N.strict_sub(tau)]
          .iter()
          .all(|&coefficient| coefficient == 0)
      );
      assert!(
        output.0[N.strict_sub(tau)..]
          .iter()
          .all(|&coefficient| coefficient == 1)
      );
      bytes[start] = 0xff;
      assert_eq!(
        challenge_from_bytes(&bytes, tau, &mut output),
        Err(MlDsaError::RejectionLimit)
      );
    }
  }
}
