//! One lane of BLAKE3 for CPUs with AVX-512: the blocks of one chunk, a parent, or a root output block.
//!
//! A mixing function is one chain of dependent instructions, so one block cannot fill wide vectors. Two
//! kernels have one contract, and each gets close to the latency limit of its CPUs:
//!
//! - [`rows`] keeps the state in four vector rows. Intel and Zen 4 take one cycle for each vector
//!   instruction of the chain.
//! - [`scalar`] keeps the state in general registers. Zen 5 takes about two cycles for each dependent vector
//!   instruction, and one cycle for each scalar one. Its six integer units can run four mixing functions at
//!   once. On an EPYC 9R45, a block takes 194 cycles here, and 337 cycles in vector rows.
//!
//! A load that takes data from more than one recent store waits until those stores complete. So the kernels
//! load a complete block in 16-byte parts, which are also the stores of a compiled copy. A short last block
//! takes masked loads from the input, because the stores of a padded copy are narrower than that.
//!
//! The kernels have no branch and no address that depends on the state or on the message.

use core::arch::{asm, naked_asm};

use super::super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_LEN, CHUNK_START, IV, PARENT, SecretBlock,
  kernels::{InputFlags, Kernel},
};

/// The initial words 8 to 11.
#[repr(align(64))]
pub(super) struct IvRow([u32; 4]);

pub(super) static IV_ROW: IvRow = IvRow([IV[0], IV[1], IV[2], IV[3]]);

/// The assembler macros of the kernels that keep the state in vector rows.
///
/// `v` is the register class: `xmm` for one input, and `ymm` or `zmm` for two or four inputs, one in each 128-bit
/// lane. No instruction moves data between lanes. `a` to `d` are the registers of the rows, and `x` is `d` when they
/// need the EVEX form of an exclusive-or. The operand `waiting` is a number of instructions; see
/// [`row_lanes`](super::row_lanes).
macro_rules! row_macros {
  () => {
    r#"
    // One half of four mixing functions with the message words of register `words`. Row `b` is the last result of
    // each step, so it stays in place. At the start of a step, the other rows turn around it, each right before its
    // next use: `a` by `turn_a`, `d` by two words, and `c` by `turn_c`.
    .macro rscrypto_blake3_row_half v, x, a, b, c, d, words, rotate_d, rotate_b, turn_a, turn_c
      .ifnb \turn_a
      vpshufd \v\a, \v\a, \turn_a
      .endif
      vpaddd \v\a, \v\a, \v\words
      vpaddd \v\a, \v\a, \v\b
      .ifnb \turn_a
      vpshufd \v\d, \v\d, 0x4e
      .endif
      vpxor\x \v\d, \v\d, \v\a
      vprord \v\d, \v\d, \rotate_d
      .ifnb \turn_a
      vpshufd \v\c, \v\c, \turn_c
      .endif
      vpaddd \v\c, \v\c, \v\d
      vpxor\x \v\b, \v\b, \v\c
      vprord \v\b, \v\b, \rotate_b
      .if {waiting}
      vmovd eax, xmm\b
      .rept {waiting}
      lea ecx, [rax + 2*rax + 1]
      .endr
      .endif
    .endm

    // One round: the columns, then the diagonals.
    .macro rscrypto_blake3_row_round v, x, a, b, c, d, m0, m1, m2, m3, turn_a, turn_c
      rscrypto_blake3_row_half \v, \x, \a, \b, \c, \d, \m0, 16, 12, \turn_a, \turn_c
      rscrypto_blake3_row_half \v, \x, \a, \b, \c, \d, \m1, 8, 7
      rscrypto_blake3_row_half \v, \x, \a, \b, \c, \d, \m2, 16, 12, 0x93, 0x39
      rscrypto_blake3_row_half \v, \x, \a, \b, \c, \d, \m3, 8, 7
    .endm

    // The message words of the next round, and that round. The registers m0 to m3 hold the words A, B, C, and D.
    // The next round takes [A1, B1, B3, A2] from n0, [A3, C2, A0, D3] from m3, [D0, B0, C3, D1] from n2, and
    // [C1, D2, B2, C0] from m1.
    .macro rscrypto_blake3_row_next v, x, a, b, c, d, m0, m1, m2, m3, n0, n2
      vpshufd \v\n0, \v\m1, 0x34
      vpshufd \v\n0{{k1}}, \v\m0, 0x81
      vpshufd \v\n2, \v\m2, 0x30
      vpshufd \v\n2{{k1}}, \v\m3, 0x40
      vpshufd \v\n2{{k2}}, \v\m1, 0x00
      vpshufd \v\m1{{k1}}, \v\m2, 0x01
      vpshufd \v\m1{{k2}}, \v\m3, 0x08
      vpshufd \v\m3{{k3}}, \v\m0, 0x03
      vpshufd \v\m3{{k2}}, \v\m2, 0x08
      rscrypto_blake3_row_round \v, \x, \a, \b, \c, \d, \n0, \m3, \n2, \m1, 0x39, 0x93
    .endm

    // The masks of `rscrypto_blake3_row_next`: the words 0 and 3, word 1, and the words 0 and 2 of each lane.
    .macro rscrypto_blake3_row_masks
      mov eax, 0x9999
      kmovd k1, eax
      mov eax, 0x2222
      kmovd k2, eax
      mov eax, 0x5555
      kmovd k3, eax
    .endm

    // The seven rounds of one block for each lane. The registers 20, 21, 18, and 19 hold the four parts of the block.
    // At the end, the rows are back in place.
    //
    // The words of the first round are [0, 2, 4, 6], [1, 3, 5, 7], [14, 8, 10, 12], and [15, 9, 11, 13]. A diagonal
    // has the place of its `b` word.
    .macro rscrypto_blake3_rows v, x, a, b, c, d
      vshufps \v\()16, \v\()20, \v\()21, 0x88
      vshufps \v\()17, \v\()20, \v\()21, 0xdd
      vshufps \v\()20, \v\()18, \v\()19, 0x88
      vshufps \v\()21, \v\()18, \v\()19, 0xdd
      vpshufd \v\()18, \v\()20, 0x93
      vpshufd \v\()19, \v\()21, 0x93
      rscrypto_blake3_row_round \v, \x, \a, \b, \c, \d, 16, 17, 18, 19
      .rept 3
      rscrypto_blake3_row_next \v, \x, \a, \b, \c, \d, 16, 17, 18, 19, 20, 21
      rscrypto_blake3_row_next \v, \x, \a, \b, \c, \d, 20, 19, 21, 17, 16, 18
      .endr
      vpshufd \v\a, \v\a, 0x39
      vpshufd \v\d, \v\d, 0x4e
      vpshufd \v\c, \v\c, 0x93
    .endm

    .macro rscrypto_blake3_row_purge
      .purgem rscrypto_blake3_row_half
      .purgem rscrypto_blake3_row_round
      .purgem rscrypto_blake3_row_next
      .purgem rscrypto_blake3_row_masks
      .purgem rscrypto_blake3_rows
    .endm
    "#
  };
}
pub(super) use row_macros;

/// Packs the length of an input in bytes, the flags of its first block, and the flags of its last block. The blocks
/// between have the flags of the first block without `CHUNK_START`. One block takes `first`.
///
/// [`PADDED`] and [`ROOT_BLOCK`] apply to one block.
#[inline(always)]
fn control(len: u32, first: u32, last: u32) -> u64 {
  u64::from(len) | (u64::from(first) << 32) | (u64::from(last) << 40)
}

/// The bits of a control value that hold the length and the flags of one block, as the state words 14 and 15.
const LENGTH_AND_FLAGS_BITS: u32 = 40;
/// The bit of `CHUNK_START` in a control value.
const CHUNK_START_BIT: u32 = CHUNK_START.trailing_zeros().strict_add(32);
/// All 64 bytes of the block are readable. The bytes after the input are zero.
const PADDED: u64 = 1 << PADDED_BIT;
const PADDED_BIT: u32 = 62;
/// The output is a root output block of 64 bytes. Otherwise, it is a chaining value of 32 bytes.
const ROOT_BLOCK: u64 = 1 << 63;

/// Compresses the blocks of one input, and writes the result to `out`.
///
/// `low` and `high` address the halves of the first block. Each next block starts 64 bytes after the block before
/// it. `control` is a value of [`control`].
///
/// This kernel does not use the stack. It writes no register wider than 16 bytes: after a wider write, Intel cores
/// take a microcode assist of 115 ns at the next legacy SSE instruction.
///
/// # Safety
///
/// The CPU supports AVX-512F, AVX-512VL, AVX-512BW, and BMI2. `cv` is readable for 32 bytes. Each byte of each block
/// that holds input is readable, and `out` is writable for its bytes. A root output block does not overlap `cv`.
#[unsafe(naked)]
unsafe extern "C" fn rows(cv: *const u8, low: *const u8, high: *const u8, counter: u64, control: u64, out: *mut u8) {
  naked_asm!(
    row_macros!(),
    // r10, r11, rdx, xmm5, r8, and r9 get the six arguments. Both calling conventions leave them, rax, and rcx free.
    #[cfg(any(windows, target_os = "uefi"))]
    "vmovq xmm5, r9
    mov r10, rcx
    mov r11, rdx
    mov rdx, r8
    mov r8, [rsp + 40]
    mov r9, [rsp + 48]",
    #[cfg(not(any(windows, target_os = "uefi")))]
    "vmovq xmm5, rcx
    mov r10, rdi
    mov r11, rsi",
    r#"
    vmovdqu xmm0, [r10]
    vmovdqu xmm1, [r10 + 16]

    // The next block. r8 holds the control value of the blocks that remain.
  2:
    mov eax, {length_and_flags_bits}
    bzhi rax, r8, rax
    cmp r8d, 64
    ja 6f
    jb 5f

    // A complete block.
  3:
    vmovdqu64 xmm20, [r11]
    vmovdqu64 xmm21, [r11 + 16]
    vmovdqu64 xmm18, [rdx]
    vmovdqu64 xmm19, [rdx + 16]

  4:
    vmovdqa xmm2, [rip + {iv}]
    vpinsrq xmm3, xmm5, rax, 1
    rscrypto_blake3_row_masks
    rscrypto_blake3_rows xmm,, 0, 1, 2, 3
    vpxor xmm0, xmm0, xmm2
    vpxor xmm1, xmm1, xmm3
    cmp r8d, 64
    ja 7f
    vmovdqu [r9], xmm0
    vmovdqu [r9 + 16], xmm1
    test r8, r8
    js 8f
    ret

    // A short block. rax starts with its length.
  5:
    bt r8, {padded_bit}
    jc 3b
    mov rcx, -1
    bzhi rcx, rcx, rax
    kmovd k4, ecx
    shr rcx, 16
    kmovd k5, ecx
    shr rcx, 16
    kmovd k6, ecx
    shr rcx, 16
    kmovd k7, ecx
    vmovdqu8 xmm20{{k4}}{{z}}, [r11]
    vmovdqu8 xmm21{{k5}}{{z}}, [r11 + 16]
    vmovdqu8 xmm18{{k6}}{{z}}, [rdx]
    vmovdqu8 xmm19{{k7}}{{z}}, [rdx + 16]
    jmp 4b

    // A block with more blocks after it is complete.
  6:
    shr rax, 32
    shl rax, 32
    or rax, 64
    jmp 3b

    // Only the first block has CHUNK_START. The last block has its own flags.
  7:
    add r11, 64
    lea rdx, [r11 + 32]
    sub r8, 64
    btr r8, {chunk_start_bit}
    cmp r8d, 64
    ja 2b
    mov eax, r8d
    shr r8, 40
    shl r8, 32
    or r8, rax
    jmp 2b

    // The second half of a root output block.
  8:
    vpxor xmm2, xmm2, [r10]
    vpxor xmm3, xmm3, [r10 + 16]
    vmovdqu [r9 + 32], xmm2
    vmovdqu [r9 + 48], xmm3
    ret

    rscrypto_blake3_row_purge
    .purgem rscrypto_blake3_row_purge
    "#,
    waiting = const 0,
    iv = sym IV_ROW,
    length_and_flags_bits = const LENGTH_AND_FLAGS_BITS,
    padded_bit = const PADDED_BIT,
    chunk_start_bit = const CHUNK_START_BIT,
  )
}

/// Compresses the blocks of one input, with the contract of [`rows`].
///
/// Fifteen registers cannot hold the sixteen state words, so one of the words 8 to 11 waits on the stack. In
/// each half of a step, the function that needs this word goes last. It takes the register of the first
/// function, whose word then waits.
///
/// The frame starts on a cache line, so no store of the message crosses one:
///
/// | Offset | Bytes | Contents |
/// |---|---|---|
/// | 0 | 64 | the message block |
/// | 64 | 16 | places for the words 8 to 11 |
/// | 80 | 16 | the address of the block, and the control value of the blocks that remain |
/// | 96 | 32 | `counter`, `cv`, `out`, and the stack pointer of the caller |
///
/// # Safety
///
/// As for [`rows`].
#[unsafe(naked)]
unsafe extern "C" fn scalar(cv: *const u8, low: *const u8, high: *const u8, counter: u64, control: u64, out: *mut u8) {
  naked_asm!(
    r#"
    // The first or the second half of four mixing functions. `x`, `y`, and `z` hold the `c` words of the
    // first three. Word `load` waits on the stack for the last function, and word `store` replaces it.
    .macro rscrypto_blake3_half turn_d, turn_b, store, load, x, y, z, a0, b0, d0, m0, a1, b1, d1, m1, a2, b2, d2, m2, a3, b3, d3, m3
      add \a0, [rsp + 4*\m0]
      add \a0, \b0
      add \a1, [rsp + 4*\m1]
      add \a1, \b1
      add \a2, [rsp + 4*\m2]
      add \a2, \b2
      add \a3, [rsp + 4*\m3]
      add \a3, \b3
      xor \d0, \a0
      ror \d0, \turn_d
      xor \d1, \a1
      ror \d1, \turn_d
      xor \d2, \a2
      ror \d2, \turn_d
      xor \d3, \a3
      ror \d3, \turn_d
      add \x, \d0
      xor \b0, \x
      add \y, \d1
      xor \b1, \y
      add \z, \d2
      xor \b2, \z
      mov [rsp + 4*\store + 32], \x
      mov \x, [rsp + 4*\load + 32]
      add \x, \d3
      xor \b3, \x
      ror \b0, \turn_b
      ror \b1, \turn_b
      ror \b2, \turn_b
      ror \b3, \turn_b
    .endm

    // One round: the columns, then the diagonals. Before it, `x`, `y`, and `z` hold the words 10, 11, and 8.
    // After it, `y`, `z`, and `x` hold them. Word 9 waits on the stack.
    .macro rscrypto_blake3_round x, y, z, m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15
      rscrypto_blake3_half 16, 12, 10, 9, \x, \y, \z, ecx, ebp, r11d, \m4, edx, r8d, r12d, \m6, eax, esi, r9d, \m0, ebx, edi, r10d, \m2
      rscrypto_blake3_half 8, 7, 11, 10, \y, \z, \x, edx, r8d, r12d, \m7, eax, esi, r9d, \m1, ebx, edi, r10d, \m3, ecx, ebp, r11d, \m5
      rscrypto_blake3_half 16, 12, 8, 11, \z, \x, \y, ecx, r8d, r10d, \m12, edx, esi, r11d, \m14, eax, edi, r12d, \m8, ebx, ebp, r9d, \m10
      rscrypto_blake3_half 8, 7, 9, 8, \x, \y, \z, edx, esi, r11d, \m15, eax, edi, r12d, \m9, ebx, ebp, r9d, \m11, ecx, r8d, r10d, \m13
    .endm

    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    "#,
    // rdi, r13, r14, rcx, r15, and r9 get the six arguments.
    #[cfg(any(windows, target_os = "uefi"))]
    "push rdi
    push rsi
    mov rdi, rcx
    mov r13, rdx
    mov r14, r8
    mov rcx, r9
    mov r15, [rsp + 104]
    mov r9, [rsp + 112]",
    #[cfg(not(any(windows, target_os = "uefi")))]
    "mov r13, rsi
    mov r14, rdx
    mov r15, r8",
    r#"
    mov rax, rsp
    sub rsp, 128
    and rsp, -64
    mov [rsp + 120], rax
    mov [rsp + 112], r9
    mov [rsp + 104], rdi
    mov [rsp + 96], rcx
    mov eax, [rdi]
    mov ebx, [rdi + 4]
    mov ecx, [rdi + 8]
    mov edx, [rdi + 12]
    mov esi, [rdi + 16]
    mov ebp, [rdi + 24]
    mov r8d, [rdi + 28]
    mov edi, [rdi + 20]

    // The next block. r15 holds the control value of the blocks that remain, and the registers of the words 0 to 7
    // the chaining value.
  2:
    mov [rsp + 80], r13
    mov [rsp + 88], r15
    mov r12d, {length_and_flags_bits}
    bzhi r12, r15, r12
    cmp r15d, 64
    ja 6f
    jb 5f

    // A complete block.
  3:
    vmovdqu xmm0, [r13]
    vmovdqu xmm1, [r13 + 16]
    vmovdqu xmm2, [r14]
    vmovdqu xmm3, [r14 + 16]
    vmovdqa [rsp], xmm0
    vmovdqa [rsp + 16], xmm1
    vmovdqa [rsp + 32], xmm2
    vmovdqa [rsp + 48], xmm3
  4:
    mov r9d, [rsp + 96]
    mov r10d, [rsp + 100]
    mov r11d, r12d
    shr r12, 32
    mov r13d, {iv2}
    mov r14d, {iv3}
    mov r15d, {iv0}
    mov dword ptr [rsp + 68], {iv1}
    rscrypto_blake3_round r13d, r14d, r15d, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    rscrypto_blake3_round r14d, r15d, r13d, 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
    rscrypto_blake3_round r15d, r13d, r14d, 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1
    rscrypto_blake3_round r13d, r14d, r15d, 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6
    rscrypto_blake3_round r14d, r15d, r13d, 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4
    rscrypto_blake3_round r15d, r13d, r14d, 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7
    rscrypto_blake3_round r13d, r14d, r15d, 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13
    xor eax, r13d
    xor ebx, [rsp + 68]
    xor ecx, r14d
    xor edx, r15d
    xor esi, r9d
    xor edi, r10d
    xor ebp, r11d
    xor r8d, r12d
    cmp dword ptr [rsp + 88], 64
    ja 7f

    // The result goes out in 16-byte stores.
    shl rbx, 32
    or rax, rbx
    shl rdx, 32
    or rcx, rdx
    shl rdi, 32
    or rsi, rdi
    shl r8, 32
    or rbp, r8
    vmovq xmm0, rax
    vmovq xmm1, rcx
    vmovq xmm2, rsi
    vmovq xmm3, rbp
    vpunpcklqdq xmm0, xmm0, xmm1
    vpunpcklqdq xmm2, xmm2, xmm3
    mov rdi, [rsp + 112]
    vmovdqu [rdi], xmm0
    vmovdqu [rdi + 16], xmm2
    cmp qword ptr [rsp + 88], 0
    jns 8f

    // The words 8 to 15 and the input chaining value give the second half of a root output block.
    mov eax, [rsp + 68]
    mov rdx, [rsp + 104]
    shl rax, 32
    or r13, rax
    shl r15, 32
    or r14, r15
    shl r10, 32
    or r9, r10
    shl r12, 32
    or r11, r12
    vmovq xmm0, r13
    vmovq xmm1, r14
    vmovq xmm2, r9
    vmovq xmm3, r11
    vpunpcklqdq xmm0, xmm0, xmm1
    vpunpcklqdq xmm2, xmm2, xmm3
    vpxor xmm0, xmm0, [rdx]
    vpxor xmm2, xmm2, [rdx + 16]
    vmovdqu [rdi + 32], xmm0
    vmovdqu [rdi + 48], xmm2
    jmp 8f

    // A short block. r12 starts with its length.
  5:
    bt r15, {padded_bit}
    jc 3b
    mov r9, -1
    bzhi r9, r9, r12
    kmovd k1, r9d
    shr r9, 32
    kmovd k2, r9d
    vmovdqu8 ymm16{{k1}}{{z}}, [r13]
    vmovdqu8 ymm17{{k2}}{{z}}, [r14]
    vmovdqa64 [rsp], ymm16
    vmovdqa64 [rsp + 32], ymm17
    jmp 4b

    // A block with more blocks after it is complete.
  6:
    shr r12, 32
    shl r12, 32
    or r12, 64
    jmp 3b

    // Only the first block has CHUNK_START. The last block has its own flags.
  7:
    mov r13, [rsp + 80]
    mov r15, [rsp + 88]
    add r13, 64
    lea r14, [r13 + 32]
    sub r15, 64
    btr r15, {chunk_start_bit}
    cmp r15d, 64
    ja 2b
    mov r9d, r15d
    shr r15, 40
    shl r15, 32
    or r15, r9
    jmp 2b

  8:
    mov rsp, [rsp + 120]
    "#,
    // The three cleared registers hold state words. The stack probe of a later function can save them.
    #[cfg(any(windows, target_os = "uefi"))]
    "pop rsi
    pop rdi
    xor ecx, ecx
    xor r10d, r10d
    xor r11d, r11d",
    r#"
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

    .purgem rscrypto_blake3_half
    .purgem rscrypto_blake3_round
    "#,
    length_and_flags_bits = const LENGTH_AND_FLAGS_BITS,
    padded_bit = const PADDED_BIT,
    chunk_start_bit = const CHUNK_START_BIT,
    iv0 = const IV[0],
    iv1 = const IV[1],
    iv2 = const IV[2],
    iv3 = const IV[3],
  )
}

/// Calls the function of `kernel`, which is one of the two with AVX-512.
///
/// # Safety
///
/// As for [`rows`].
#[inline(always)]
unsafe fn compress(
  kernel: Kernel,
  cv: *const u8,
  low: *const u8,
  high: *const u8,
  counter: u64,
  control: u64,
  out: *mut u8,
) {
  // SAFETY: the caller provides the contract.
  unsafe {
    if kernel == Kernel::X86Zen5 {
      scalar(cv, low, high, counter, control, out);
    } else {
      rows(cv, low, high, counter, control, out);
    }
  }
}

/// Whether the 64 bytes from `block` reach the next page. A masked load is slow when that page has no access.
#[inline(always)]
fn reaches_next_page(block: *const u8) -> bool {
  const PAGE_LEN: usize = 4096;
  block.addr() % PAGE_LEN > PAGE_LEN - BLOCK_LEN
}

/// The mask of the first `len` bytes of a block.
#[inline(always)]
fn byte_mask(len: usize) -> u64 {
  let rest = BLOCK_LEN.strict_sub(len);
  if rest == BLOCK_LEN { 0 } else { u64::MAX >> rest }
}

/// Writes `input`, a short block that is not empty, and then zeros to `block`. The stores have 16 bytes, so a kernel
/// that loads the block does not wait for narrower ones.
///
/// # Safety
///
/// As for [`compress_block`].
#[inline(always)]
pub(in super::super) unsafe fn store_padded(block: &mut [u8; BLOCK_LEN], input: &[u8]) {
  if reaches_next_page(input.as_ptr()) {
    *block = [0; BLOCK_LEN];
    block[..input.len()].copy_from_slice(input);
    return;
  }
  // SAFETY: the caller provides the CPU features. The mask selects the bytes of `input`, and no instruction
  // reads another byte. `block` holds the four stores.
  unsafe {
    asm!(
      "kmovq k1, {mask}",
      "kshiftrq k2, k1, 16",
      "kshiftrq k3, k1, 32",
      "kshiftrq k4, k1, 48",
      "vmovdqu8 xmm16{{k1}}{{z}}, [{input}]",
      "vmovdqu8 xmm17{{k2}}{{z}}, [{input} + 16]",
      "vmovdqu8 xmm18{{k3}}{{z}}, [{input} + 32]",
      "vmovdqu8 xmm19{{k4}}{{z}}, [{input} + 48]",
      "vmovdqu64 [{block}], xmm16",
      "vmovdqu64 [{block} + 16], xmm17",
      "vmovdqu64 [{block} + 32], xmm18",
      "vmovdqu64 [{block} + 48], xmm19",
      mask = in(reg) byte_mask(input.len()),
      input = in(reg) input.as_ptr(),
      block = in(reg) block.as_mut_ptr(),
      out("k1") _,
      out("k2") _,
      out("k3") _,
      out("k4") _,
      out("xmm16") _,
      out("xmm17") _,
      out("xmm18") _,
      out("xmm19") _,
      options(nostack, preserves_flags),
    );
  }
}

/// Compresses one input of at most one chunk, and writes the chaining value to `out`. An empty input has one empty
/// block. `cv` and `out` hold chaining values in little-endian bytes.
///
/// # Safety
///
/// The CPU supports AVX-512F, AVX-512VL, AVX-512BW, and BMI2. `cv` is readable for 32 bytes, and `out` is writable for
/// 32 bytes. `out` can be `cv`.
#[inline(always)]
pub(in super::super) unsafe fn compress_input(
  kernel: Kernel,
  cv: *const u8,
  input: &[u8],
  counter: u64,
  flags: InputFlags,
  out: *mut u8,
) {
  debug_assert!(input.len() <= CHUNK_LEN);
  let last_len = input.len().strict_rem(BLOCK_LEN);
  if last_len != 0 && reaches_next_page(input.as_ptr().wrapping_add(input.len().strict_sub(last_len))) {
    // SAFETY: the caller provides the contract.
    unsafe { compress_input_at_page_end(kernel, cv, input, counter, flags, out) };
    return;
  }
  // An empty input can have the address of a page without access. The kernel reads none of its bytes, so it can take
  // another address.
  let low = if input.is_empty() {
    (&raw const IV_ROW.0).cast()
  } else {
    input.as_ptr()
  };
  let last = flags.each | flags.last;
  let first = flags.each | flags.first | if input.len() <= BLOCK_LEN { last } else { 0 };
  let len = u32::try_from(input.len()).expect("a BLAKE3 chunk length fits in u32");
  // SAFETY: the caller provides the contract. `input` holds the blocks.
  unsafe {
    let high = low.wrapping_add(BLOCK_LEN / 2);
    compress(kernel, cv, low, high, counter, control(len, first, last), out);
  }
}

/// Compresses an input whose last block is short and would end on the next page.
///
/// # Safety
///
/// As for [`compress_input`].
#[cold]
#[inline(never)]
unsafe fn compress_input_at_page_end(
  kernel: Kernel,
  mut cv: *const u8,
  input: &[u8],
  counter: u64,
  flags: InputFlags,
  out: *mut u8,
) {
  let (blocks, tail) = input.as_chunks::<BLOCK_LEN>();
  let mut last = SecretBlock([0; BLOCK_LEN], flags.each);
  last.0[..tail.len()].copy_from_slice(tail);
  let mut last_flags = flags.each | flags.last;
  // SAFETY: the caller provides the contract. The first input holds complete blocks, and `last` holds the other one.
  unsafe {
    if blocks.is_empty() {
      last_flags |= flags.first;
    } else {
      compress_input(
        kernel,
        cv,
        blocks.as_flattened(),
        counter,
        InputFlags { last: 0, ..flags },
        out,
      );
      cv = out;
    }
    let last_len = u32::try_from(tail.len()).expect("a BLAKE3 block length fits in u32");
    let (low, high) = last.0.split_at(BLOCK_LEN / 2);
    let control = control(last_len, last_flags, 0) | PADDED;
    compress(kernel, cv, low.as_ptr(), high.as_ptr(), counter, control, out);
  }
  // The scrub of the caller does not reach the frames below this one.
  kernel.scrub_lane(flags.each);
}

/// Compresses one block in place. The bytes after `block_len` are zero.
///
/// # Safety
///
/// The CPU supports AVX-512F, AVX-512VL, AVX-512BW, and BMI2.
#[inline(always)]
pub(in super::super) unsafe fn compress_block(
  kernel: Kernel,
  cv: &mut [u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  let (low, high) = block.split_at(BLOCK_LEN / 2);
  let control = control(block_len, flags, 0) | PADDED;
  let cv = cv.as_mut_ptr().cast();
  // SAFETY: the caller provides the CPU features. `block` holds both halves, and `cv` the 32 bytes of the result.
  unsafe { compress(kernel, cv, low.as_ptr(), high.as_ptr(), counter, control, cv) }
}

/// Writes one root output block. The bytes of `block` after `block_len` are zero.
///
/// # Safety
///
/// As for [`compress_block`].
#[inline(always)]
pub(in super::super) unsafe fn root_output_block(
  kernel: Kernel,
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; BLOCK_LEN],
) {
  let (low, high) = block.split_at(BLOCK_LEN / 2);
  let control = control(block_len, flags, 0) | PADDED | ROOT_BLOCK;
  // SAFETY: the caller provides the CPU features. `block` holds both halves, and `out` is a separate borrow.
  unsafe {
    compress(
      kernel,
      cv.as_ptr().cast(),
      low.as_ptr(),
      high.as_ptr(),
      counter,
      control,
      out.as_mut_ptr(),
    );
  }
}

/// Writes the parent of `left` and `right` to `out`. All three are chaining values in little-endian bytes.
///
/// # Safety
///
/// As for [`compress_block`]. `left` and `right` are readable for 32 bytes, and `out` is writable for 32 bytes. `out`
/// can be one of the children.
#[inline(always)]
pub(in super::super) unsafe fn parent_cv(
  kernel: Kernel,
  left: *const u8,
  right: *const u8,
  key: &[u32; 8],
  flags: u32,
  out: *mut u8,
) {
  let control = control(BLOCK_LEN_U32, PARENT | flags, 0);
  // SAFETY: the caller provides the contract. The kernel reads both children before it writes the result.
  unsafe { compress(kernel, key.as_ptr().cast(), left, right, 0, control, out) }
}
