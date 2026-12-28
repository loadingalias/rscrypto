//! SHA-512 x86-64 kernels for CPUs without the SHA-512 instructions.
//!
//! Both kernels compute the message schedule of two blocks at once, one 128-bit lane for each block
//! (Gueron and Krasnov, "Parallelizing message schedules to accelerate the computations of hash
//! functions", 2012). The schedule stays sixteen words ahead of the rounds. The rounds of the first
//! block run between the schedule instructions. The rounds of the second block then read stored words.
//! An odd last block fills both lanes, and its second lane has no use.
//!
//! Each round first adds `d` to `T1`, which gives the new `e`. The new `a` is that sum plus
//! `Maj(a, b, c) - d + S0(a)`. So the short `e` chain never waits for the `a` chain, and one register
//! holds the old `d` and then the new `a`. The kernels differ in the registers of `a` to `d`:
//!
//! - AVX2 with BMI keeps all eight words in general registers. `Maj(a, b, c)` is the sum of
//!   `a & (b ^ c)` and `b & !(b ^ c)`, and the round leaves `a ^ b` for the next round.
//! - AVX-512VL keeps `a` to `d` in vector registers, where one instruction rotates and one computes
//!   `Maj` or a three-way XOR. Memory carries each `a` to the round that adds it as `d`, three rounds
//!   later. This removes the most work from the general ports, but it needs a core with a fast path
//!   from general to vector registers.
//!
//! The rounds stay in loops of sixteen: unrolled code for eighty rounds exceeds the micro-op cache.
//!
//! The kernels have no branch and no address that depends on the state or on the message.

use core::arch::naked_asm;

use super::{BLOCK_LEN, K};
use crate::hashes::util::Aligned64;

/// Reverses the bytes of each 64-bit word.
static SWAP_BYTES: Aligned64<[u8; 16]> = Aligned64([7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8]);

/// Rotates each 64-bit word right by eight bits.
static ROTATE_8: Aligned64<[u8; 16]> = Aligned64([1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8]);

/// Defines one kernel: a function that compresses `count` blocks, at least one, into `state`.
///
/// `$macros` defines the assembler macros of the rounds. `a` to `d` have the names 2 to 5 there, and
/// `e` to `h` are the registers `r8` to `r11`. The general registers `rax`, `rcx`, and `rdx` are free
/// between the macros, and `$save` and `$restore` keep the registers of the caller.
///
/// The frame, which stays 16-byte aligned:
///
/// | Offset | Bytes | Contents |
/// |---|---|---|
/// | 0 | 128 | `W + K` for the next sixteen rounds of the first block |
/// | 128 | 640 | `W + K` for all rounds of the second block |
/// | 768 | 32 | `a` to `d` for the general registers (AVX-512VL only) |
/// | 800 | 24 | `state`, the input cursor, and the number of blocks that remain |
macro_rules! kernel {
  ($name:ident, save: $save:literal, restore: $restore:literal, macros: $macros:literal) => {
    /// # Safety
    ///
    /// `state` is valid for eight words, and `blocks` is readable for `count` blocks. `count` is not zero.
    /// The CPU supports the instructions of the kernel.
    #[unsafe(naked)]
    unsafe extern "sysv64" fn $name(state: *mut u64, blocks: *const u8, count: usize) {
      naked_asm!(
        $macros,
        r#"
        .macro rscrypto_sha512_step a, b, c, d, e, f, g, h, j, x0, x1, x4, x5, x7
          rscrypto_sha512_round \a, \b, \c, \d, \e, \f, \g, \h, rsp, 2*\j
          rscrypto_sha512_sigma0 \x0, \x1, \x4, \x5
          rscrypto_sha512_round \d, \a, \b, \c, \h, \e, \f, \g, rsp, 2*\j + 1
          rscrypto_sha512_sigma1 \x0, \x7, \j
        .endm
        "#,
        $save,
        r#"
        sub rsp, 824
        mov [rsp + 800], rdi
        mov [rsp + 808], rsi
        mov [rsp + 816], rdx
        vbroadcasti128 ymm15, [rip + {swap_bytes}]
        vbroadcasti128 ymm12, [rip + {rotate_8}]
        .irp r, 8, 9, 10, 11
        mov r\r, [rdi + 8*(\r - 4)]
        .endr
        rscrypto_sha512_load

        // The next one or two blocks: the first sixteen words of both lanes.
        2:
        mov rsi, [rsp + 808]
        lea rdx, [rsi + 128]
        cmp qword ptr [rsp + 816], 1
        cmove rdx, rsi
        lea rdi, [rip + {k}]
        .irp j, 0, 1, 2, 3, 4, 5, 6, 7
        vmovdqu xmm\j, [rsi + 16*\j]
        vinserti128 ymm\j, ymm\j, [rdx + 16*\j], 1
        vpshufb ymm\j, ymm\j, ymm15
        vbroadcasti128 ymm8, [rdi + 16*\j]
        vpaddq ymm8, ymm8, ymm\j
        vmovdqa [rsp + 16*\j], xmm8
        vextracti128 [rsp + 16*\j + 128], ymm8, 1
        .endr
        lea rsi, [rsp + 256]
        sub rdi, -128

        // Rounds 0 to 63 of the first block, and words 16 to 79 of both lanes.
        .p2align 5
        3:
        rscrypto_sha512_step 2, 3, 4, 5, 8, 9, 10, 11, 0, 0, 1, 4, 5, 7
        rscrypto_sha512_step 4, 5, 2, 3, 10, 11, 8, 9, 1, 1, 2, 5, 6, 0
        rscrypto_sha512_step 2, 3, 4, 5, 8, 9, 10, 11, 2, 2, 3, 6, 7, 1
        rscrypto_sha512_step 4, 5, 2, 3, 10, 11, 8, 9, 3, 3, 4, 7, 0, 2
        rscrypto_sha512_step 2, 3, 4, 5, 8, 9, 10, 11, 4, 4, 5, 0, 1, 3
        rscrypto_sha512_step 4, 5, 2, 3, 10, 11, 8, 9, 5, 5, 6, 1, 2, 4
        rscrypto_sha512_step 2, 3, 4, 5, 8, 9, 10, 11, 6, 6, 7, 2, 3, 5
        rscrypto_sha512_step 4, 5, 2, 3, 10, 11, 8, 9, 7, 7, 0, 3, 4, 6
        sub rsi, -128
        sub rdi, -128
        lea rax, [rsp + 768]
        cmp rsi, rax
        jne 3b
        mov rsi, rsp

        // Rounds 64 to 79 of the first block, or all rounds of the second block.
        .p2align 5
        4:
        .irp i, 0, 4, 8, 12
        rscrypto_sha512_round 2, 3, 4, 5, 8, 9, 10, 11, rsi, \i
        rscrypto_sha512_round 5, 2, 3, 4, 11, 8, 9, 10, rsi, \i + 1
        rscrypto_sha512_round 4, 5, 2, 3, 10, 11, 8, 9, rsi, \i + 2
        rscrypto_sha512_round 3, 4, 5, 2, 9, 10, 11, 8, rsi, \i + 3
        .endr
        sub rsi, -128
        lea rax, [rsp + 128]
        cmp rsi, rax
        je 5f
        lea rax, [rsp + 768]
        cmp rsi, rax
        jne 4b

        // The end of a block.
        5:
        mov rax, [rsp + 800]
        rscrypto_sha512_add
        .irp r, 8, 9, 10, 11
        add r\r, [rax + 8*(\r - 4)]
        mov [rax + 8*(\r - 4)], r\r
        .endr
        sub qword ptr [rsp + 808], -128
        dec qword ptr [rsp + 816]
        jz 6f
        lea rax, [rsp + 768]
        cmp rsi, rax
        jne 4b
        jmp 2b

        6:
        vzeroupper
        add rsp, 824
        "#,
        $restore,
        r#"
        ret
        .purgem rscrypto_sha512_load
        .purgem rscrypto_sha512_add
        .purgem rscrypto_sha512_round
        .purgem rscrypto_sha512_sigma0
        .purgem rscrypto_sha512_sigma1
        .purgem rscrypto_sha512_step
        "#,
        k = sym K,
        swap_bytes = sym SWAP_BYTES,
        rotate_8 = sym ROTATE_8,
      )
    }
  };
}

// `rscrypto_sha512_round` takes the names of `a` to `h`, and the base and index of its `W + K`.
// `rscrypto_sha512_sigma0` and then `rscrypto_sha512_sigma1` compute pair `j` of the next sixteen words of both
// lanes in `x0`. The registers `x0`, `x1`, `x4`, `x5`, and `x7` start at W[t-16], W[t-14], W[t-8], W[t-6], and W[t-2].

kernel!(
  rscrypto_sha512_compress_avx2,
  save: "push rbx\npush rbp\npush r12\npush r13\npush r14\npush r15",
  restore: "pop r15\npop r14\npop r13\npop r12\npop rbp\npop rbx",
  macros: r#"
  .macro rscrypto_sha512_load
    .irp r, 2, 3, 4, 5
    mov r1\r, [rdi + 8*(\r - 2)]
    .endr
    mov rbx, r13
    xor rbx, r14
  .endm

  .macro rscrypto_sha512_add
    .irp r, 2, 3, 4, 5
    add r1\r, [rax + 8*(\r - 2)]
    mov [rax + 8*(\r - 2)], r1\r
    .endr
    mov rbx, r13
    xor rbx, r14
  .endm

  .macro rscrypto_sha512_round a, b, c, d, e, f, g, h, base, i
    add r\h, [\base + 8*(\i)]
    add r\h, r1\d
    andn rax, r\e, r\g
    rorx rcx, r\e, 14
    andn rbp, rbx, r1\b
    rorx rdx, r\e, 18
    add r\h, rax
    mov rax, r\e
    and rax, r\f
    xor rcx, rdx
    rorx rdx, r\e, 41
    add r\h, rax
    rorx rax, r1\a, 28
    xor rcx, rdx
    add r\h, rcx
    rorx rdx, r1\a, 34
    and rbx, r1\a
    sub rbp, r1\d
    add rbp, rbx
    mov rbx, r1\a
    xor rbx, r1\b
    lea r1\d, [r\h + rbp]
    xor rax, rdx
    rorx rdx, r1\a, 39
    xor rax, rdx
    add r1\d, rax
  .endm

  .macro rscrypto_sha512_sigma0 x0, x1, x4, x5
    vpalignr ymm8, ymm\x1, ymm\x0, 8
    vpalignr ymm9, ymm\x5, ymm\x4, 8
    vpsrlq ymm10, ymm8, 1
    vpsllq ymm11, ymm8, 63
    vpaddq ymm\x0, ymm\x0, ymm9
    vpshufb ymm9, ymm8, ymm12
    vpsrlq ymm8, ymm8, 7
    vpxor ymm10, ymm10, ymm11
    vpxor ymm8, ymm8, ymm9
    vpxor ymm8, ymm8, ymm10
    vpaddq ymm\x0, ymm\x0, ymm8
  .endm

  .macro rscrypto_sha512_sigma1 x0, x7, j
    vpsrlq ymm8, ymm\x7, 19
    vpsllq ymm9, ymm\x7, 45
    vpsrlq ymm10, ymm\x7, 61
    vpsllq ymm11, ymm\x7, 3
    vpxor ymm8, ymm8, ymm9
    vpxor ymm10, ymm10, ymm11
    vpsrlq ymm9, ymm\x7, 6
    vpxor ymm8, ymm8, ymm10
    vpxor ymm8, ymm8, ymm9
    vpaddq ymm\x0, ymm\x0, ymm8
    vbroadcasti128 ymm9, [rdi + 16*\j]
    vpaddq ymm9, ymm9, ymm\x0
    vmovdqa [rsp + 16*\j], xmm9
    vextracti128 [rsi + 16*\j], ymm9, 1
  .endm
  "#
);

kernel!(
  rscrypto_sha512_compress_avx512vl,
  save: "",
  restore: "",
  macros: r#"
  .macro rscrypto_sha512_load
    .irp r, 2, 3, 4, 5
    vmovq xmm2\r, [rdi + 8*(\r - 2)]
    vmovq [rsp + 8*(\r - 2) + 768], xmm2\r
    .endr
  .endm

  .macro rscrypto_sha512_add
    .irp r, 2, 3, 4, 5
    vpaddq xmm2\r, xmm2\r, [rax + 8*(\r - 2)]
    vmovq [rax + 8*(\r - 2)], xmm2\r
    vmovq [rsp + 8*(\r - 2) + 768], xmm2\r
    .endr
  .endm

  .macro rscrypto_sha512_round a, b, c, d, e, f, g, h, base, i
    andn rax, r\e, r\g
    rorx rdx, r\e, 18
    add r\h, [\base + 8*(\i)]
    rorx rcx, r\e, 14
    add r\h, [rsp + 8*(\d - 2) + 768]
    add r\h, rax
    mov rax, r\e
    xor rcx, rdx
    vprorq xmm28, xmm2\a, 28
    rorx rdx, r\e, 41
    and rax, r\f
    vprorq xmm29, xmm2\a, 34
    xor rcx, rdx
    add r\h, rax
    add r\h, rcx
    vmovq xmm26, r\h
    vmovdqa64 xmm27, xmm2\a
    vpternlogq xmm27, xmm2\b, xmm2\c, 0xe8
    vpsubq xmm27, xmm27, xmm2\d
    vpaddq xmm26, xmm26, xmm27
    vprorq xmm2\d, xmm2\a, 39
    vpternlogq xmm2\d, xmm28, xmm29, 0x96
    vpaddq xmm2\d, xmm2\d, xmm26
    vmovq [rsp + 8*(\d - 2) + 768], xmm2\d
  .endm

  .macro rscrypto_sha512_sigma0 x0, x1, x4, x5
    vpalignr ymm8, ymm\x1, ymm\x0, 8
    vpalignr ymm9, ymm\x5, ymm\x4, 8
    vprorq ymm10, ymm8, 1
    vprorq ymm11, ymm8, 8
    vpsrlq ymm8, ymm8, 7
    vpaddq ymm\x0, ymm\x0, ymm9
    vpternlogq ymm8, ymm10, ymm11, 0x96
    vpaddq ymm\x0, ymm\x0, ymm8
  .endm

  .macro rscrypto_sha512_sigma1 x0, x7, j
    vprorq ymm9, ymm\x7, 19
    vprorq ymm10, ymm\x7, 61
    vpsrlq ymm8, ymm\x7, 6
    vpternlogq ymm8, ymm9, ymm10, 0x96
    vpaddq ymm\x0, ymm\x0, ymm8
    vbroadcasti128 ymm9, [rdi + 16*\j]
    vpaddq ymm9, ymm9, ymm\x0
    vmovdqa [rsp + 16*\j], xmm9
    vextracti128 [rsi + 16*\j], ymm9, 1
  .endm
  "#
);

/// Compresses the whole blocks of `blocks` into `state`.
///
/// # Safety
///
/// The CPU supports AVX2, BMI1, and BMI2.
#[inline(always)]
pub(crate) unsafe fn compress_blocks_avx2(state: &mut [u64; 8], blocks: &[u8]) {
  let count = blocks.len() / BLOCK_LEN;
  if count != 0 {
    // SAFETY: the caller provides the CPU features. `state` is writable for eight words, and `blocks` is
    // readable for `count` blocks. The kernel keeps the registers that its ABI requires.
    unsafe { rscrypto_sha512_compress_avx2(state.as_mut_ptr(), blocks.as_ptr(), count) }
  }
}

/// Compresses the whole blocks of `blocks` into `state`.
///
/// # Safety
///
/// The CPU supports AVX-512F, AVX-512VL, BMI1, and BMI2.
#[inline(always)]
pub(crate) unsafe fn compress_blocks_avx512vl(state: &mut [u64; 8], blocks: &[u8]) {
  let count = blocks.len() / BLOCK_LEN;
  if count != 0 {
    // SAFETY: the caller provides the CPU features. `state` is writable for eight words, and `blocks` is
    // readable for `count` blocks. The kernel keeps the registers that its ABI requires.
    unsafe { rscrypto_sha512_compress_avx512vl(state.as_mut_ptr(), blocks.as_ptr(), count) }
  }
}
