//! Two interleaved groups of sixteen lanes of BLAKE3 for Zen 5.
//!
//! One group runs four mixing functions at once, and each of them is one chain of dependent instructions. Zen 5 has
//! four vector units and starts a dependent instruction after two cycles, so one group leaves half of the units idle.
//! On an EPYC 9R45, a block of sixteen lanes takes 253 cycles in a pair of groups, and 390 alone. On a Xeon 6975P-C,
//! one group almost fills both units: a pair takes 3% less time for data in the L1 cache, and 3% more for 8 MiB.
//!
//! The kernel has no branch and no address that depends on the state or on the message.

use core::arch::naked_asm;

use super::{
  super::{BLOCK_LEN, CHUNK_LEN, OUT_LEN, kernels::InputFlags},
  avx512::DEGREE,
  one_lane::IV_ROW,
};

/// The most inputs in one call.
pub(super) const LANES: usize = 2 * DEGREE;

/// The number of each lane in its group.
static LANE_NUMBERS: [u32; DEGREE] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Hashes the sixteen inputs from `input`, and the sixteen inputs from input number `second`, under `key`.
///
/// The inputs are adjacent, and `LEN` is the length of a chunk or of a parent block. The first chunk has `counter`. Each
/// parent has the counter zero. The low three bytes of `flags` are the flags of the first block, of the blocks between,
/// and of the last block. A parent has only the first one.
///
/// The frame starts on a cache line. It holds the message words of the first group, and then those of the second one:
/// one word of each lane in a line. The first 256 bytes of `out` hold the counters of the chunks until the end: the low
/// and then the high words of each group.
///
/// # Safety
///
/// The CPU supports AVX-512F and AVX-512VL. `key` is readable for 32 bytes, and `input` for `second + 16` inputs. `out`
/// is writable for a chaining value of each input, and it does not overlap an input. `second` is at least one.
#[unsafe(naked)]
unsafe extern "C" fn group_pair<const LEN: usize>(
  key: *const u8,
  input: *const u8,
  counter: u64,
  second: usize,
  flags: u32,
  out: *mut u8,
) {
  naked_asm!(
    r#"
    // The first or the second half of four mixing functions in one group. `at` is the offset of its message words.
    .macro rscrypto_blake3_pair_half at, rotate_d, rotate_b, m0, m1, m2, m3, a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3
      vpaddd zmm\a0, zmm\a0, [rsp + \at + 64*\m0]
      vpaddd zmm\a1, zmm\a1, [rsp + \at + 64*\m1]
      vpaddd zmm\a2, zmm\a2, [rsp + \at + 64*\m2]
      vpaddd zmm\a3, zmm\a3, [rsp + \at + 64*\m3]
      vpaddd zmm\a0, zmm\a0, zmm\b0
      vpaddd zmm\a1, zmm\a1, zmm\b1
      vpaddd zmm\a2, zmm\a2, zmm\b2
      vpaddd zmm\a3, zmm\a3, zmm\b3
      vpxord zmm\d0, zmm\d0, zmm\a0
      vpxord zmm\d1, zmm\d1, zmm\a1
      vpxord zmm\d2, zmm\d2, zmm\a2
      vpxord zmm\d3, zmm\d3, zmm\a3
      vprord zmm\d0, zmm\d0, \rotate_d
      vprord zmm\d1, zmm\d1, \rotate_d
      vprord zmm\d2, zmm\d2, \rotate_d
      vprord zmm\d3, zmm\d3, \rotate_d
      vpaddd zmm\c0, zmm\c0, zmm\d0
      vpaddd zmm\c1, zmm\c1, zmm\d1
      vpaddd zmm\c2, zmm\c2, zmm\d2
      vpaddd zmm\c3, zmm\c3, zmm\d3
      vpxord zmm\b0, zmm\b0, zmm\c0
      vpxord zmm\b1, zmm\b1, zmm\c1
      vpxord zmm\b2, zmm\b2, zmm\c2
      vpxord zmm\b3, zmm\b3, zmm\c3
      vprord zmm\b0, zmm\b0, \rotate_b
      vprord zmm\b1, zmm\b1, \rotate_b
      vprord zmm\b2, zmm\b2, \rotate_b
      vprord zmm\b3, zmm\b3, \rotate_b
    .endm

    // One half of the columns or of the diagonals, in the first group and then in the second one.
    .macro rscrypto_blake3_pair_columns rotate_d, rotate_b, m0, m1, m2, m3
      rscrypto_blake3_pair_half 0, \rotate_d, \rotate_b, \m0, \m1, \m2, \m3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
      rscrypto_blake3_pair_half 1024, \rotate_d, \rotate_b, \m0, \m1, \m2, \m3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    .endm
    .macro rscrypto_blake3_pair_diagonals rotate_d, rotate_b, m0, m1, m2, m3
      rscrypto_blake3_pair_half 0, \rotate_d, \rotate_b, \m0, \m1, \m2, \m3, 0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14
      rscrypto_blake3_pair_half 1024, \rotate_d, \rotate_b, \m0, \m1, \m2, \m3, 16, 17, 18, 19, 21, 22, 23, 20, 26, 27, 24, 25, 31, 28, 29, 30
    .endm

    .macro rscrypto_blake3_pair_round m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15
      rscrypto_blake3_pair_columns 16, 12, \m0, \m2, \m4, \m6
      rscrypto_blake3_pair_columns 8, 7, \m1, \m3, \m5, \m7
      rscrypto_blake3_pair_diagonals 16, 12, \m8, \m10, \m12, \m14
      rscrypto_blake3_pair_diagonals 8, 7, \m9, \m11, \m13, \m15
    .endm

    // The counters of the group whose first lane has the counter rax. The registers 16 and 17 hold the number of each
    // lane, and minus one.
    .macro rscrypto_blake3_pair_counters at
      vpbroadcastd zmm18, eax
      vpaddd zmm18, zmm18, zmm16
      vpcmpud k1, zmm18, zmm16, 1
      shr rax, 32
      vpbroadcastd zmm19, eax
      vpsubd zmm19{{k1}}, zmm19, zmm17
      vmovdqu64 [r9 + \at], zmm18
      vmovdqu64 [r9 + \at + 64], zmm19
    .endm

    // Four message words of each lane in one group: the bytes from `part` of the block at `input`.
    .macro rscrypto_blake3_pair_words input, part, at, t0, t1, t2, t3, u0, u1, u2, u3
      vmovdqu64 xmm\t0, [\input + \part]
      vmovdqu64 xmm\t1, [\input + \part + {len}]
      vmovdqu64 xmm\t2, [\input + \part + 2*{len}]
      vmovdqu64 xmm\t3, [\input + \part + 3*{len}]
      vinserti32x4 zmm\t0, zmm\t0, [\input + \part + 4*{len}], 1
      vinserti32x4 zmm\t1, zmm\t1, [\input + \part + 5*{len}], 1
      vinserti32x4 zmm\t2, zmm\t2, [\input + \part + 6*{len}], 1
      vinserti32x4 zmm\t3, zmm\t3, [\input + \part + 7*{len}], 1
      vinserti32x4 zmm\t0, zmm\t0, [\input + \part + 8*{len}], 2
      vinserti32x4 zmm\t1, zmm\t1, [\input + \part + 9*{len}], 2
      vinserti32x4 zmm\t2, zmm\t2, [\input + \part + 10*{len}], 2
      vinserti32x4 zmm\t3, zmm\t3, [\input + \part + 11*{len}], 2
      vinserti32x4 zmm\t0, zmm\t0, [\input + \part + 12*{len}], 3
      vinserti32x4 zmm\t1, zmm\t1, [\input + \part + 13*{len}], 3
      vinserti32x4 zmm\t2, zmm\t2, [\input + \part + 14*{len}], 3
      vinserti32x4 zmm\t3, zmm\t3, [\input + \part + 15*{len}], 3
      rscrypto_blake3_pair_transpose \t0, \t1, \t2, \t3, \u0, \u1, \u2, \u3
      vmovdqa64 [rsp + \at + 16*\part], zmm\t0
      vmovdqa64 [rsp + \at + 16*\part + 64], zmm\t1
      vmovdqa64 [rsp + \at + 16*\part + 128], zmm\t2
      vmovdqa64 [rsp + \at + 16*\part + 192], zmm\t3
    .endm

    // Transposes four words by four in each 128-bit part of the registers t0 to t3.
    .macro rscrypto_blake3_pair_transpose t0, t1, t2, t3, u0, u1, u2, u3
      vpunpckldq zmm\u0, zmm\t0, zmm\t1
      vpunpckhdq zmm\u1, zmm\t0, zmm\t1
      vpunpckldq zmm\u2, zmm\t2, zmm\t3
      vpunpckhdq zmm\u3, zmm\t2, zmm\t3
      vpunpcklqdq zmm\t0, zmm\u0, zmm\u2
      vpunpckhqdq zmm\t1, zmm\u0, zmm\u2
      vpunpcklqdq zmm\t2, zmm\u1, zmm\u3
      vpunpckhqdq zmm\t3, zmm\u1, zmm\u3
    .endm

    // One half of the chaining values of four lanes, from the 128-bit parts of `v`.
    .macro rscrypto_blake3_pair_store out, v
      vmovdqu64 [\out], xmm\v
      vextracti32x4 [\out + 4*{out_len}], zmm\v, 1
      vextracti32x4 [\out + 8*{out_len}], zmm\v, 2
      vextracti32x4 [\out + 12*{out_len}], zmm\v, 3
    .endm

    // The chaining values of one group, from eight registers with one word of each lane.
    .macro rscrypto_blake3_pair_output out, v0, v1, v2, v3, v4, v5, v6, v7
      rscrypto_blake3_pair_transpose \v0, \v1, \v2, \v3, 8, 9, 10, 11
      rscrypto_blake3_pair_transpose \v4, \v5, \v6, \v7, 8, 9, 10, 11
      rscrypto_blake3_pair_store \out, \v0
      rscrypto_blake3_pair_store \out + 16, \v4
      rscrypto_blake3_pair_store \out + {out_len}, \v1
      rscrypto_blake3_pair_store \out + {out_len} + 16, \v5
      rscrypto_blake3_pair_store \out + 2*{out_len}, \v2
      rscrypto_blake3_pair_store \out + 2*{out_len} + 16, \v6
      rscrypto_blake3_pair_store \out + 3*{out_len}, \v3
      rscrypto_blake3_pair_store \out + 3*{out_len} + 16, \v7
    .endm

    push rbp
    mov rbp, rsp
    "#,
    // rax, r10, rdx, rcx, r8, and r9 get the six arguments. Both calling conventions leave them and r11 free. Windows
    // preserves the low halves of the registers 6 to 15.
    #[cfg(any(windows, target_os = "uefi"))]
    "sub rsp, 160
    vmovdqu [rbp - 16], xmm6
    vmovdqu [rbp - 32], xmm7
    vmovdqu [rbp - 48], xmm8
    vmovdqu [rbp - 64], xmm9
    vmovdqu [rbp - 80], xmm10
    vmovdqu [rbp - 96], xmm11
    vmovdqu [rbp - 112], xmm12
    vmovdqu [rbp - 128], xmm13
    vmovdqu [rbp - 144], xmm14
    vmovdqu [rbp - 160], xmm15
    mov rax, rcx
    mov r10, rdx
    mov rdx, r8
    mov rcx, r9
    mov r8d, [rbp + 48]
    mov r9, [rbp + 56]",
    #[cfg(not(any(windows, target_os = "uefi")))]
    "mov rax, rdi
    mov r10, rsi",
    r#"
    sub rsp, 2048
    and rsp, -64
    vpbroadcastd zmm0, [rax]
    vpbroadcastd zmm1, [rax + 4]
    vpbroadcastd zmm2, [rax + 8]
    vpbroadcastd zmm3, [rax + 12]
    vpbroadcastd zmm4, [rax + 16]
    vpbroadcastd zmm5, [rax + 20]
    vpbroadcastd zmm6, [rax + 24]
    vpbroadcastd zmm7, [rax + 28]

    .if {len} == {chunk_len}
    vmovdqu64 zmm16, [rip + {lane_numbers}]
    vpternlogd zmm17, zmm17, zmm17, 0xff
    mov rax, rdx
    rscrypto_blake3_pair_counters 0
    lea rax, [rdx + rcx]
    rscrypto_blake3_pair_counters 128
    .endif

    // r11 gets the first input of the second group, and rdx the place of its first chaining value.
    imul r11, rcx, {len}
    add r11, r10
    shl rcx, {out_shift}
    lea rdx, [r9 + rcx]
    mov ecx, {len} / {block_len}
    vmovdqa64 zmm16, zmm0
    vmovdqa64 zmm17, zmm1
    vmovdqa64 zmm18, zmm2
    vmovdqa64 zmm19, zmm3
    vmovdqa64 zmm20, zmm4
    vmovdqa64 zmm21, zmm5
    vmovdqa64 zmm22, zmm6
    vmovdqa64 zmm23, zmm7

    // Align the loop for chunks. Parents take only one pass.
    .if {len} == {chunk_len}
    .p2align 6
    .endif
    // The next block. ecx counts the blocks that remain, and the low byte of r8 holds the flags of this one.
  2:
    .irp part, 0, 16, 32, 48
    rscrypto_blake3_pair_words r10, \part, 0, 8, 9, 10, 11, 12, 13, 14, 15
    .endr
    .irp part, 0, 16, 32, 48
    rscrypto_blake3_pair_words r11, \part, 1024, 24, 25, 26, 27, 28, 29, 30, 31
    .endr
    vpbroadcastd zmm8, [rip + {iv}]
    vpbroadcastd zmm9, [rip + {iv} + 4]
    vpbroadcastd zmm10, [rip + {iv} + 8]
    vpbroadcastd zmm11, [rip + {iv} + 12]
    .if {len} == {chunk_len}
    vmovdqu64 zmm12, [r9]
    vmovdqu64 zmm13, [r9 + 64]
    vmovdqu64 zmm28, [r9 + 128]
    vmovdqu64 zmm29, [r9 + 192]
    .else
    // The counter of a parent is zero.
    vpxor xmm12, xmm12, xmm12
    vpxor xmm13, xmm13, xmm13
    vmovdqa64 zmm28, zmm12
    vmovdqa64 zmm29, zmm13
    .endif
    mov eax, {block_len}
    vpbroadcastd zmm14, eax
    movzx eax, r8b
    vpbroadcastd zmm15, eax
    vmovdqa64 zmm24, zmm8
    vmovdqa64 zmm25, zmm9
    vmovdqa64 zmm26, zmm10
    vmovdqa64 zmm27, zmm11
    vmovdqa64 zmm30, zmm14
    vmovdqa64 zmm31, zmm15
    rscrypto_blake3_pair_round 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    rscrypto_blake3_pair_round 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
    rscrypto_blake3_pair_round 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1
    rscrypto_blake3_pair_round 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6
    rscrypto_blake3_pair_round 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4
    rscrypto_blake3_pair_round 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7
    rscrypto_blake3_pair_round 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13
    vpxord zmm0, zmm0, zmm8
    vpxord zmm1, zmm1, zmm9
    vpxord zmm2, zmm2, zmm10
    vpxord zmm3, zmm3, zmm11
    vpxord zmm4, zmm4, zmm12
    vpxord zmm5, zmm5, zmm13
    vpxord zmm6, zmm6, zmm14
    vpxord zmm7, zmm7, zmm15
    vpxord zmm16, zmm16, zmm24
    vpxord zmm17, zmm17, zmm25
    vpxord zmm18, zmm18, zmm26
    vpxord zmm19, zmm19, zmm27
    vpxord zmm20, zmm20, zmm28
    vpxord zmm21, zmm21, zmm29
    vpxord zmm22, zmm22, zmm30
    vpxord zmm23, zmm23, zmm31
    .if {len} == {chunk_len}
    // The first and the last block have their own flags.
    dec ecx
    jz 4f
    add r10, {block_len}
    add r11, {block_len}
    cmp ecx, 1
    je 3f
    cmp ecx, {len} / {block_len} - 1
    jne 2b
  3:
    shr r8d, 8
    jmp 2b
  4:
    .endif

    rscrypto_blake3_pair_output r9, 0, 1, 2, 3, 4, 5, 6, 7
    rscrypto_blake3_pair_output rdx, 16, 17, 18, 19, 20, 21, 22, 23
    vzeroupper
    "#,
    #[cfg(any(windows, target_os = "uefi"))]
    "vmovdqu xmm6, [rbp - 16]
    vmovdqu xmm7, [rbp - 32]
    vmovdqu xmm8, [rbp - 48]
    vmovdqu xmm9, [rbp - 64]
    vmovdqu xmm10, [rbp - 80]
    vmovdqu xmm11, [rbp - 96]
    vmovdqu xmm12, [rbp - 112]
    vmovdqu xmm13, [rbp - 128]
    vmovdqu xmm14, [rbp - 144]
    vmovdqu xmm15, [rbp - 160]",
    r#"
    mov rsp, rbp
    pop rbp
    ret

    .purgem rscrypto_blake3_pair_half
    .purgem rscrypto_blake3_pair_columns
    .purgem rscrypto_blake3_pair_diagonals
    .purgem rscrypto_blake3_pair_round
    .purgem rscrypto_blake3_pair_counters
    .purgem rscrypto_blake3_pair_words
    .purgem rscrypto_blake3_pair_transpose
    .purgem rscrypto_blake3_pair_store
    .purgem rscrypto_blake3_pair_output
    "#,
    len = const LEN,
    chunk_len = const CHUNK_LEN,
    block_len = const BLOCK_LEN,
    out_len = const OUT_LEN,
    out_shift = const OUT_LEN.trailing_zeros(),
    lane_numbers = sym LANE_NUMBERS,
    iv = sym IV_ROW,
  )
}

/// Writes the chaining value of each of 17 to 32 inputs to `out`: complete chunks from `counter`, or parent blocks.
///
/// The second group takes the last sixteen inputs. So both groups can hash the same input, and then they write the same
/// value.
///
/// # Safety
///
/// The CPU supports AVX-512F and AVX-512VL. `out` is writable for one chaining value for each input, and it does not
/// overlap an input. The counter of a parent is zero.
#[inline(always)]
pub(super) unsafe fn hash_many<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  const { assert!(LEN == CHUNK_LEN || LEN == BLOCK_LEN) };
  let second = inputs.len().strict_sub(DEGREE);
  assert!((1..=DEGREE).contains(&second));
  let InputFlags { each, first, last } = InputFlags::new::<LEN>(flags);
  let flags = (each | first) | (each << 8) | ((each | last) << 16);
  // SAFETY: the caller provides the contract. The words of the key have the layout of their little-endian bytes.
  unsafe {
    group_pair::<LEN>(key.as_ptr().cast(), inputs.as_ptr().cast(), counter, second, flags, out);
  }
}
