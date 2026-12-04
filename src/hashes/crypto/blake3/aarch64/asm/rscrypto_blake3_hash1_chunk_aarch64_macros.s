// Copyright (c) 2026 rscrypto contributors
// SPDX-License-Identifier: Apache-2.0
//
// rscrypto-owned AArch64 BLAKE3 one-chunk compression macros.
// Provenance: introduced in rscrypto local history by commit 795be60.
// Each one-chunk body follows these definitions, and its function removes them after the body.
// Each macro name ends with the symbol of that function, so two rscrypto instances do not collide.

    .macro G_{me} wa, wb, wc, wd, wmx, wmy
        add \wa, \wa, \wb
        add \wa, \wa, \wmx
        eor \wd, \wd, \wa
        ror \wd, \wd, #16
        add \wc, \wc, \wd
        eor \wb, \wb, \wc
        ror \wb, \wb, #12
        add \wa, \wa, \wb
        add \wa, \wa, \wmy
        eor \wd, \wd, \wa
        ror \wd, \wd, #8
        add \wc, \wc, \wd
        eor \wb, \wb, \wc
        ror \wb, \wb, #7
    .endm

    .macro LOAD_IV_{me}
        // IV[0..4)
        movz w8,  #0xE667
        movk w8,  #0x6A09, lsl #16

        movz w9,  #0xAE85
        movk w9,  #0xBB67, lsl #16

        movz w10, #0xF372
        movk w10, #0x3C6E, lsl #16

        movz w11, #0xF53A
        movk w11, #0xA54F, lsl #16
    .endm

    .macro LOAD_MSG_{me}
        // Load 16 little-endian u32 words as 8 x-register pairs.
        // x19 = m0|m1, x20 = m2|m3, ..., x26 = m14|m15.
        ldr x19, [x16, #0]
        ldr x20, [x16, #8]
        ldr x21, [x16, #16]
        ldr x22, [x16, #24]
        ldr x23, [x16, #32]
        ldr x24, [x16, #40]
        ldr x25, [x16, #48]
        ldr x26, [x16, #56]
        add x16, x16, #64
    .endm

    // Message word mapping:
    // - Even indices (low halves):
    //   m0=w19 m2=w20 m4=w21 m6=w22 m8=w23 m10=w24 m12=w25 m14=w26
    // - Odd indices (high halves):
    //   m1=lsr x27,x19,#32 -> w27, m3=lsr x27,x20,#32 -> w27, etc.

    .macro COMPRESS_7ROUNDS_{me}
        // Round 0
        lsr x27, x19, #32
        G_{me} w0, w4, w8,  w12, w19, w27

        lsr x27, x20, #32
        G_{me} w1, w5, w9,  w13, w20, w27

        lsr x27, x21, #32
        G_{me} w2, w6, w10, w14, w21, w27

        lsr x27, x22, #32
        G_{me} w3, w7, w11, w15, w22, w27

        lsr x27, x23, #32
        G_{me} w0, w5, w10, w15, w23, w27

        lsr x27, x24, #32
        G_{me} w1, w6, w11, w12, w24, w27

        lsr x27, x25, #32
        G_{me} w2, w7, w8,  w13, w25, w27

        lsr x27, x26, #32
        G_{me} w3, w4, w9,  w14, w26, w27

        // Round 1
        G_{me} w0, w4, w8,  w12, w20, w22

        lsr x27, x20, #32
        G_{me} w1, w5, w9,  w13, w27, w24

        lsr x27, x22, #32
        G_{me} w2, w6, w10, w14, w27, w19

        lsr x27, x25, #32
        G_{me} w3, w7, w11, w15, w21, w27

        lsr x27, x19, #32
        lsr x28, x24, #32
        G_{me} w0, w5, w10, w15, w27, w28

        lsr x27, x21, #32
        G_{me} w1, w6, w11, w12, w25, w27

        lsr x27, x23, #32
        G_{me} w2, w7, w8,  w13, w27, w26

        lsr x27, x26, #32
        G_{me} w3, w4, w9,  w14, w27, w23

        // Round 2
        lsr x27, x20, #32
        G_{me} w0, w4, w8,  w12, w27, w21

        G_{me} w1, w5, w9,  w13, w24, w25

        lsr x27, x25, #32
        G_{me} w2, w6, w10, w14, w27, w20

        lsr x27, x22, #32
        G_{me} w3, w7, w11, w15, w27, w26

        lsr x27, x21, #32
        G_{me} w0, w5, w10, w15, w22, w27

        lsr x27, x23, #32
        G_{me} w1, w6, w11, w12, w27, w19

        lsr x27, x24, #32
        lsr x28, x26, #32
        G_{me} w2, w7, w8,  w13, w27, w28

        lsr x27, x19, #32
        G_{me} w3, w4, w9,  w14, w23, w27

        // Round 3
        lsr x27, x22, #32
        G_{me} w0, w4, w8,  w12, w24, w27

        lsr x27, x23, #32
        G_{me} w1, w5, w9,  w13, w25, w27

        lsr x27, x20, #32
        G_{me} w2, w6, w10, w14, w26, w27

        lsr x27, x25, #32
        lsr x28, x26, #32
        G_{me} w3, w7, w11, w15, w27, w28

        G_{me} w0, w5, w10, w15, w21, w19

        lsr x27, x24, #32
        G_{me} w1, w6, w11, w12, w27, w20

        lsr x27, x21, #32
        G_{me} w2, w7, w8,  w13, w27, w23

        lsr x27, x19, #32
        G_{me} w3, w4, w9,  w14, w27, w22

        // Round 4
        lsr x27, x25, #32
        G_{me} w0, w4, w8,  w12, w25, w27

        lsr x27, x23, #32
        lsr x28, x24, #32
        G_{me} w1, w5, w9,  w13, w27, w28

        lsr x27, x26, #32
        G_{me} w2, w6, w10, w14, w27, w24

        G_{me} w3, w7, w11, w15, w26, w23

        lsr x27, x22, #32
        G_{me} w0, w5, w10, w15, w27, w20

        lsr x27, x21, #32
        lsr x28, x20, #32
        G_{me} w1, w6, w11, w12, w27, w28

        lsr x27, x19, #32
        G_{me} w2, w7, w8,  w13, w19, w27

        G_{me} w3, w4, w9,  w14, w22, w21

        // Round 5
        lsr x27, x23, #32
        G_{me} w0, w4, w8,  w12, w27, w26

        lsr x27, x24, #32
        lsr x28, x21, #32
        G_{me} w1, w5, w9,  w13, w27, w28

        G_{me} w2, w6, w10, w14, w23, w25

        lsr x27, x26, #32
        lsr x28, x19, #32
        G_{me} w3, w7, w11, w15, w27, w28

        lsr x27, x25, #32
        lsr x28, x20, #32
        G_{me} w0, w5, w10, w15, w27, w28

        G_{me} w1, w6, w11, w12, w19, w24

        G_{me} w2, w7, w8,  w13, w20, w22

        lsr x27, x22, #32
        G_{me} w3, w4, w9,  w14, w21, w27

        // Round 6
        lsr x27, x24, #32
        lsr x28, x26, #32
        G_{me} w0, w4, w8,  w12, w27, w28

        lsr x27, x21, #32
        G_{me} w1, w5, w9,  w13, w27, w19

        lsr x27, x19, #32
        lsr x28, x23, #32
        G_{me} w2, w6, w10, w14, w27, w28

        G_{me} w3, w7, w11, w15, w23, w22

        G_{me} w0, w5, w10, w15, w26, w24

        G_{me} w1, w6, w11, w12, w20, w25

        lsr x27, x20, #32
        G_{me} w2, w7, w8,  w13, w27, w21

        lsr x27, x22, #32
        lsr x28, x25, #32
        G_{me} w3, w4, w9,  w14, w27, w28

        // XOR finalize for chaining value (first 8 words only)
        eor w0, w0, w8
        eor w1, w1, w9
        eor w2, w2, w10
        eor w3, w3, w11
        eor w4, w4, w12
        eor w5, w5, w13
        eor w6, w6, w14
        eor w7, w7, w15
    .endm
