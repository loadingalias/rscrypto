//! Two to four chunks of BLAKE3 for CPUs with AVX-512, and the tree above them.
//!
//! The blocks of one chunk form one chain of dependent instructions, so one chunk leaves most of a vector idle. This
//! kernel gives each chunk one 128-bit lane, and four chunks take almost the time of one. The last chunk can be
//! short: its lane stops, and the other lanes go on. Then the same registers hold the parents and the root.
//!
//! Every value stays in registers, so the kernel leaves nothing on the stack. It uses only the wide registers 16 to
//! 31. A wide write to a lower register costs Intel cores a microcode assist at the next legacy SSE instruction.
//!
//! The kernel has no branch and no address that depends on the state or on the message.

use core::arch::naked_asm;

use super::{
  super::{
    BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, PARENT, ROOT,
    kernels::{InputFlags, Kernel},
  },
  one_lane::{IV_ROW, row_macros},
};

/// What the kernel writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Output {
  /// The chaining value of each chunk.
  Chunks,
  /// The two children of the root.
  Children,
  /// The root hash.
  Root,
}

/// The chunk of each lane, as offsets of a counter: for four chunks, and for three. Three chunks fill the first two
/// lanes with the first chunk, so the last chunk always has the last lane. Two chunks take the first half of the
/// first row.
static LANE_COUNTERS: [[u64; 8]; 2] = [[0, 0, 1, 0, 2, 0, 3, 0], [0, 0, 0, 0, 1, 0, 2, 0]];

// The control value of the kernel. The low 40 bits are the state words 14 and 15 of the complete lanes in the first
// block: the length, and the flags of the first block of a chunk. The other fields follow.
const FLAGS_SHIFT: u32 = 32;
/// The flags that the last block of the last chunk adds.
const END_SHIFT: u32 = 40;
/// The length of that block, 1 to 64.
const TAIL_SHIFT: u32 = 48;
/// The complete chunks before the last chunk, 1 to 3.
const BEFORE_SHIFT: u32 = 56;
const CHUNKS_BIT: u32 = 62;
const ROOT_BIT: u32 = 63;

/// Hashes 2 to 4 chunks from `input` under `key`, and writes the output that `control` selects.
///
/// `last_block` is the offset of the last block of the last chunk from the end of a complete chunk: a negative
/// multiple of 64.
///
/// On Zen 5, a vector addition, exclusive-or, or shuffle takes one cycle, but two cycles when more operations wait
/// than fit in a vector scheduler. A long chain always fills the schedulers. So with `WAITING`, each half step moves
/// one word of the state to a general register, and that many scalar instructions wait for it. They fill the integer
/// scheduler, and the CPU stops to dispatch before the vector schedulers are full. A block then takes 231 cycles
/// instead of 341. Rotations always take two cycles, so 224 is the limit.
///
/// # Safety
///
/// The CPU supports AVX-512F, AVX-512VL, AVX-512BW, AVX-512DQ, and BMI2. `key` is readable for 32 bytes, and `input`
/// for the bytes that `control` and `last_block` describe. `out` is writable for the selected output.
#[unsafe(naked)]
unsafe extern "C" fn row_lanes<const WAITING: usize>(
  key: *const u8,
  input: *const u8,
  counter: u64,
  last_block: isize,
  control: u64,
  out: *mut u8,
) {
  naked_asm!(
    row_macros!(),
    r#"
    // The last block of the last chunk. This sets rax to its length and flags, and k7 to the mask of its bytes.
    .macro rscrypto_blake3_last_block
      mov rax, r8
      shr rax, {tail_shift}
      and eax, 127
      mov rcx, -1
      bzhi rcx, rcx, rax
      kmovq k7, rcx
      mov rcx, r8
      shr rcx, {end_shift} - {flags_shift}
      or rcx, r8
      shr rcx, {flags_shift}
      movzx ecx, cl
      shl rcx, {flags_shift}
      or rax, rcx
    .endm

    // The state of the complete lanes before a leaf block: the chaining values, the constants, the counters, and the
    // length and the flags.
    .macro rscrypto_blake3_leaf_state v
      vmovdqa64 \v\()22, \v\()26
      vmovdqa64 \v\()23, \v\()27
      vbroadcasti32x4 \v\()24, [rip + {iv}]
      vmovdqa64 \v\()25, \v\()30
      mov eax, {end_shift}
      bzhi rax, r8, rax
      vpbroadcastq \v\()25{{k4}}, rax
    .endm

    // The rounds of one block for each lane, and the next chaining values of the active lanes.
    .macro rscrypto_blake3_lane_block v
      rscrypto_blake3_rows \v, d, 22, 23, 24, 25
      vpxord \v\()26{{k5}}, \v\()22, \v\()24
      vpxord \v\()27{{k5}}, \v\()23, \v\()25
      kmovw k5, k6
    .endm
    "#,
    // r10, r11, rdx, xmm4, r8, and xmm5 get the six arguments. Both calling conventions leave them, rax, rcx, and r9
    // free.
    #[cfg(any(windows, target_os = "uefi"))]
    "vmovq xmm4, r9
    vmovq xmm5, qword ptr [rsp + 48]
    mov r10, rcx
    mov r11, rdx
    mov rdx, r8
    mov r8, [rsp + 40]",
    #[cfg(not(any(windows, target_os = "uefi")))]
    "vmovq xmm4, rcx
    vmovq xmm5, r9
    mov r10, rdi
    mov r11, rsi",
    r#"
    // k4 selects the length and the flags in row `d`. k5 holds the active lanes, and k6 the ones of the next block.
    rscrypto_blake3_row_masks
    mov eax, 0xaa
    kmovd k4, eax
    kxnorw k5, k5, k5
    kxnorw k6, k6, k6

    // r11, r9, and rdx get the ends of the first chunk, of the chunk before the last one, and of the last one. r10
    // counts the bytes from an end up to zero.
    mov rcx, r8
    shr rcx, {before_shift}
    and ecx, 3
    mov eax, ecx
    shl eax, 10
    lea r9, [r11 + rax]
    add r11, {chunk_len}
    cmp ecx, 1
    je 20f

    // Three or four chunks.
    vbroadcasti32x4 zmm28, [r10]
    vbroadcasti32x4 zmm29, [r10 + 16]
    vmovdqa64 zmm26, zmm28
    vmovdqa64 zmm27, zmm29
    xor ecx, 3
    shl ecx, 6
    lea r10, [rip + {lane_counters}]
    vpbroadcastq zmm30, rdx
    vpaddq zmm30, zmm30, [r10 + rcx]
    lea rdx, [r9 + {chunk_len}]
    mov r10, -{chunk_len}
  2:
    vmovdqu64 xmm20, [r11 + r10]
    vmovdqu64 xmm21, [r11 + r10 + 16]
    vmovdqu64 xmm18, [r11 + r10 + 32]
    vmovdqu64 xmm19, [r11 + r10 + 48]
    vinserti32x4 zmm20, zmm20, [r9 + r10 - {chunk_len}], 1
    vinserti32x4 zmm21, zmm21, [r9 + r10 - {chunk_len} + 16], 1
    vinserti32x4 zmm18, zmm18, [r9 + r10 - {chunk_len} + 32], 1
    vinserti32x4 zmm19, zmm19, [r9 + r10 - {chunk_len} + 48], 1
    vinserti32x4 zmm20, zmm20, [r9 + r10], 2
    vinserti32x4 zmm21, zmm21, [r9 + r10 + 16], 2
    vinserti32x4 zmm18, zmm18, [r9 + r10 + 32], 2
    vinserti32x4 zmm19, zmm19, [r9 + r10 + 48], 2
    rscrypto_blake3_leaf_state zmm
    vmovq rcx, xmm4
    cmp r10, rcx
    je 4f
    vinserti32x4 zmm20, zmm20, [rdx + r10], 3
    vinserti32x4 zmm21, zmm21, [rdx + r10 + 16], 3
    vinserti32x4 zmm18, zmm18, [rdx + r10 + 32], 3
    vinserti32x4 zmm19, zmm19, [rdx + r10 + 48], 3
  3:
    rscrypto_blake3_lane_block zmm
    add r10, {block_len}
    jz 5f
    btr r8, {chunk_start_bit}
    cmp r10, -{block_len}
    jne 2b
    bts r8, {chunk_end_bit}
    jmp 2b

    // The last block of the last chunk goes to lane 3. After it, this lane reads the chunk before it again, and its
    // chaining value stays.
  4:
    rscrypto_blake3_last_block
    vmovdqu8 zmm31{{k7}}{{z}}, [rdx + r10]
    mov ecx, 0xf000
    kmovd k7, ecx
    vshufi32x4 zmm20{{k7}}, zmm31, zmm31, 0x00
    vshufi32x4 zmm21{{k7}}, zmm31, zmm31, 0x55
    vshufi32x4 zmm18{{k7}}, zmm31, zmm31, 0xaa
    vshufi32x4 zmm19{{k7}}, zmm31, zmm31, 0xff
    mov ecx, 0x80
    kmovd k7, ecx
    vpbroadcastq zmm25{{k7}}, rax
    mov ecx, 0x0fff
    kmovd k6, ecx
    mov rdx, r9
    jmp 3b

    // The chunks are complete. Of three chunks, move the lanes 1 to 3 to the lanes 0 to 2, and pair only the first
    // two.
  5:
    bt r8, {before_shift}
    jc 6f
    vshufi64x2 zmm26, zmm26, zmm26, 0xf9
    vshufi64x2 zmm27, zmm27, zmm27, 0xf9
    mov eax, 0x0f
    kmovd k5, eax
  6:
    bt r8, {chunks_bit}
    jc 8f

    // The parents of the nodes 0 and 1, and of the nodes 2 and 3. A third node goes up without a parent.
    vshufi64x2 zmm20, zmm26, zmm26, 0x08
    vshufi64x2 zmm21, zmm27, zmm27, 0x08
    vshufi64x2 zmm18, zmm26, zmm26, 0x0d
    vshufi64x2 zmm19, zmm27, zmm27, 0x0d
    vmovdqa64 ymm26, ymm20
    vmovdqa64 ymm27, ymm21
    mov r10, -{block_len}
    jmp 27f

    // The chaining values of three or four chunks.
  8:
    vmovq r9, xmm5
    vshufi64x2 zmm20, zmm26, zmm27, 0x44
    vshufi64x2 zmm21, zmm26, zmm27, 0xee
    vshufi64x2 zmm20, zmm20, zmm20, 0xd8
    vshufi64x2 zmm21, zmm21, zmm21, 0xd8
    vmovdqu64 [r9], zmm20
    bt r8, {before_shift}
    jc 9f
    vmovdqu64 [r9 + 64], ymm21
    ret
  9:
    vmovdqu64 [r9 + 64], zmm21
    ret

    // Two chunks, with half of the vector width.
  20:
    vbroadcasti32x4 ymm28, [r10]
    vbroadcasti32x4 ymm29, [r10 + 16]
    vmovdqa64 ymm26, ymm28
    vmovdqa64 ymm27, ymm29
    vpbroadcastq ymm30, rdx
    vpaddq ymm30, ymm30, [rip + {lane_counters}]
    lea rdx, [r9 + {chunk_len}]
    mov r10, -{chunk_len}
  22:
    vmovdqu64 xmm20, [r11 + r10]
    vmovdqu64 xmm21, [r11 + r10 + 16]
    vmovdqu64 xmm18, [r11 + r10 + 32]
    vmovdqu64 xmm19, [r11 + r10 + 48]
    rscrypto_blake3_leaf_state ymm
    vmovq rcx, xmm4
    cmp r10, rcx
    je 24f
    vinserti32x4 ymm20, ymm20, [rdx + r10], 1
    vinserti32x4 ymm21, ymm21, [rdx + r10 + 16], 1
    vinserti32x4 ymm18, ymm18, [rdx + r10 + 32], 1
    vinserti32x4 ymm19, ymm19, [rdx + r10 + 48], 1

    // Parents and the root also come here, with r10 at -64 and at zero.
  23:
    rscrypto_blake3_lane_block ymm
    add r10, {block_len}
    jz 26f
    jns 28f
    btr r8, {chunk_start_bit}
    cmp r10, -{block_len}
    jne 22b
    bts r8, {chunk_end_bit}
    jmp 22b

    // The last block of the last chunk goes to lane 1, as for three or four chunks.
  24:
    rscrypto_blake3_last_block
    vmovdqu8 ymm31{{k7}}{{z}}, [rdx + r10]
    kshiftrq k7, k7, 32
    vshufi32x4 ymm20, ymm20, ymm31, 0
    vshufi32x4 ymm21, ymm21, ymm31, 2
    vmovdqu8 ymm31{{k7}}{{z}}, [rdx + r10 + 32]
    vshufi32x4 ymm18, ymm18, ymm31, 0
    vshufi32x4 ymm19, ymm19, ymm31, 2
    mov ecx, 0x08
    kmovd k7, ecx
    vpbroadcastq ymm25{{k7}}, rax
    mov ecx, 0x0f
    kmovd k6, ecx
    mov rdx, r9
    jmp 23b

    // Two nodes remain: the output, or the children of the root.
  26:
    bt r8, {root_bit}
    jnc 29f
    vmovdqa64 xmm20, xmm26
    vmovdqa64 xmm21, xmm27
    vextracti32x4 xmm18, ymm26, 1
    vextracti32x4 xmm19, ymm27, 1
    bts r8, {root_flag_bit}

    // The state before a parent block.
  27:
    btr r8, {chunk_end_bit}
    bts r8, {parent_bit}
    vmovdqa64 ymm22, ymm28
    vmovdqa64 ymm23, ymm29
    vbroadcasti32x4 ymm24, [rip + {iv}]
    vpxord xmm25, xmm25, xmm25
    mov eax, {end_shift}
    bzhi rax, r8, rax
    vpbroadcastq ymm25{{k4}}, rax
    jmp 23b

  28:
    vmovq r9, xmm5
    vmovdqu64 [r9], xmm26
    vmovdqu64 [r9 + 16], xmm27
    ret

  29:
    vmovq r9, xmm5
    vinserti32x4 ymm20, ymm26, xmm27, 1
    vshufi32x4 ymm21, ymm26, ymm27, 3
    vmovdqu64 [r9], ymm20
    vmovdqu64 [r9 + 32], ymm21
    ret

    .purgem rscrypto_blake3_last_block
    .purgem rscrypto_blake3_leaf_state
    .purgem rscrypto_blake3_lane_block
    rscrypto_blake3_row_purge
    .purgem rscrypto_blake3_row_purge
    "#,
    waiting = const WAITING,
    iv = sym IV_ROW,
    lane_counters = sym LANE_COUNTERS,
    chunk_len = const CHUNK_LEN,
    block_len = const BLOCK_LEN,
    flags_shift = const FLAGS_SHIFT,
    end_shift = const END_SHIFT,
    tail_shift = const TAIL_SHIFT,
    before_shift = const BEFORE_SHIFT,
    chunks_bit = const CHUNKS_BIT,
    root_bit = const ROOT_BIT,
    chunk_start_bit = const CHUNK_START.trailing_zeros() + FLAGS_SHIFT,
    chunk_end_bit = const CHUNK_END.trailing_zeros() + FLAGS_SHIFT,
    parent_bit = const PARENT.trailing_zeros() + FLAGS_SHIFT,
    root_flag_bit = const ROOT.trailing_zeros() + FLAGS_SHIFT,
  )
}

/// The most chunks in one call.
pub(in super::super) const MAX_CHUNKS: usize = 4;

/// Whether one call hashes a whole input of `len` bytes in the least time.
///
/// On Zen 5, a second chunk of at most three blocks costs less in the scalar code for one lane.
#[inline(always)]
pub(in super::super) fn takes(kernel: Kernel, len: usize) -> bool {
  let least = if kernel == Kernel::X86Zen5 {
    CHUNK_LEN + 3 * BLOCK_LEN
  } else {
    CHUNK_LEN
  };
  kernel.has_avx512() && len > least && len <= MAX_CHUNKS * CHUNK_LEN
}

/// Hashes `input`, which holds 2 to 4 chunks, under `key`, and writes `output` to `out`. The first chunk has
/// `counter`, and only the last chunk can be short.
///
/// `flags.last` applies to the last chunk. Zero leaves it open: then it has at most fifteen blocks, all complete, and
/// the output is [`Output::Chunks`].
///
/// # Safety
///
/// The CPU supports `kernel`, which is one of the two with AVX-512. `key` is readable for 32 bytes. `out` is writable
/// for a chaining value of each chunk, for two of them, or for one, as `output` selects.
#[inline]
pub(in super::super) unsafe fn hash_chunks(
  kernel: Kernel,
  key: *const u8,
  input: &[u8],
  counter: u64,
  flags: InputFlags,
  output: Output,
  out: *mut u8,
) {
  debug_assert!(input.len() > CHUNK_LEN && input.len() <= MAX_CHUNKS * CHUNK_LEN);
  let before = input.len().strict_sub(1).strict_div(CHUNK_LEN);
  let last = input.len().strict_sub(before.strict_mul(CHUNK_LEN));
  let last_block = last.strict_sub(1).strict_div(BLOCK_LEN).strict_mul(BLOCK_LEN);
  let tail = last.strict_sub(last_block);
  debug_assert!(flags.last != 0 || (tail == BLOCK_LEN && last < CHUNK_LEN && output == Output::Chunks));
  let control = BLOCK_LEN as u64
    | (u64::from(flags.each | flags.first) << FLAGS_SHIFT)
    | (u64::from(flags.last) << END_SHIFT)
    | ((tail as u64) << TAIL_SHIFT)
    | ((before as u64) << BEFORE_SHIFT)
    | match output {
      Output::Chunks => 1 << CHUNKS_BIT,
      Output::Children => 0,
      Output::Root => 1 << ROOT_BIT,
    };
  let last_block = last_block.cast_signed().strict_sub(CHUNK_LEN.cast_signed());
  // SAFETY: the caller provides the contract, and `input` holds the described bytes.
  unsafe {
    if kernel == Kernel::X86Zen5 {
      row_lanes::<12>(key, input.as_ptr(), counter, last_block, control, out);
    } else {
      row_lanes::<0>(key, input.as_ptr(), counter, last_block, control, out);
    }
  }
}
