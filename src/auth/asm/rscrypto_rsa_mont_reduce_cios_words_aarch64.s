// Copyright (c) 2026 rscrypto contributors
// SPDX-License-Identifier: Apache-2.0
//
// rscrypto-owned AArch64 RSA Montgomery CIOS reduction for macOS and Linux.
// Provenance: introduced in rscrypto local history by commit 218d15c for the
// RSA private-operation assembly backend and hardened by commit 643dd44.
//
// The routine is the body of a Rust naked function, which names, aligns, and places its entry.
// Each label ends in the function's own symbol, so two rscrypto instances in one assembler
// stream, as fat LTO makes, define different labels.
//
// ABI:
//   x0 = out[words] mut u64
//   x1 = value[words] const u64
//   x2 = modulus[words] const u64
//   x3 = n0 Montgomery word
//   x4 = t[2 * words + 2] mut u64 scratch
//   x5 = words
//
// Computes out = value * R^-1 mod modulus using CIOS Montgomery reduction.

        mov x6, #0
Lrscrypto_rsa_redc_words_copy_value_{me}:
        ldr x10, [x1, x6, lsl #3]
        str x10, [x4, x6, lsl #3]
        add x6, x6, #1
        cmp x6, x5
        b.ne Lrscrypto_rsa_redc_words_copy_value_{me}

        add x14, x5, x5
        add x14, x14, #2
Lrscrypto_rsa_redc_words_zero_tail_{me}:
        str xzr, [x4, x6, lsl #3]
        add x6, x6, #1
        cmp x6, x14
        b.ne Lrscrypto_rsa_redc_words_zero_tail_{me}

        mov x6, #0
Lrscrypto_rsa_redc_words_outer_{me}:
        ldr x7, [x4, x6, lsl #3]
        mul x7, x7, x3
        mov x8, #0
        mov x9, #0

Lrscrypto_rsa_redc_words_inner_{me}:
        add x15, x6, x9
        ldr x10, [x2, x9, lsl #3]
        ldr x11, [x4, x15, lsl #3]
        mul x12, x10, x7
        umulh x13, x10, x7
        adds x12, x12, x11
        adc x13, x13, xzr
        adds x12, x12, x8
        adc x8, x13, xzr
        str x12, [x4, x15, lsl #3]
        add x9, x9, #1
        cmp x9, x5
        b.ne Lrscrypto_rsa_redc_words_inner_{me}

        add x15, x6, x5
        ldr x10, [x4, x15, lsl #3]
        adds x10, x10, x8
        str x10, [x4, x15, lsl #3]
        add x15, x15, #1
        ldr x10, [x4, x15, lsl #3]
        adc x10, x10, xzr
        str x10, [x4, x15, lsl #3]

        add x6, x6, #1
        cmp x6, x5
        b.ne Lrscrypto_rsa_redc_words_outer_{me}

        mov x6, #0
Lrscrypto_rsa_redc_words_copy_result_{me}:
        add x9, x5, x6
        ldr x10, [x4, x9, lsl #3]
        str x10, [x0, x6, lsl #3]
        add x6, x6, #1
        cmp x6, x5
        b.ne Lrscrypto_rsa_redc_words_copy_result_{me}

        cmp xzr, xzr
        mov x6, #0
        mov x16, x5
Lrscrypto_rsa_redc_words_subtract_{me}:
        ldr x10, [x0, x6, lsl #3]
        ldr x11, [x2, x6, lsl #3]
        sbcs x12, x10, x11
        str x12, [x4, x6, lsl #3]
        add x6, x6, #1
        sub x16, x16, #1
        cbnz x16, Lrscrypto_rsa_redc_words_subtract_{me}

        cset x14, cs
        add x9, x5, x5
        ldr x10, [x4, x9, lsl #3]
        cmp x10, #0
        cset x15, ne
        orr x14, x14, x15
        neg x14, x14
        mvn x15, x14

        mov x6, #0
Lrscrypto_rsa_redc_words_select_{me}:
        ldr x10, [x0, x6, lsl #3]
        ldr x11, [x4, x6, lsl #3]
        and x10, x10, x15
        and x11, x11, x14
        orr x10, x10, x11
        str x10, [x0, x6, lsl #3]
        add x6, x6, #1
        cmp x6, x5
        b.ne Lrscrypto_rsa_redc_words_select_{me}

        ret
