// Copyright (c) 2026 rscrypto contributors
// SPDX-License-Identifier: Apache-2.0
//
// rscrypto-owned macOS AArch64 BLAKE3 one-chunk chaining-value kernel.
// Provenance: introduced in rscrypto local history by commit 795be60 and
// tuned in commits 258c7cc and dd6730e for the rscrypto BLAKE3 AArch64 ABI.
// The routine is the body of a Rust naked function, which names, aligns, and places its entry.
// The function places rscrypto_blake3_hash1_chunk_aarch64_macros.s before this body.

    stp x19, x20, [sp, #-16]!
    stp x21, x22, [sp, #-16]!
    stp x23, x24, [sp, #-16]!
    stp x25, x26, [sp, #-16]!
    stp x27, x28, [sp, #-16]!

    sub sp, sp, #16
    str w3, [sp, #0]
    str x2, [sp, #8]

    mov x16, x0
    mov x17, x4

    mov x9, x1

    // Load initial chaining value (key) into w0..w7.
    // Use 32-bit loads to avoid any alignment requirements.
    ldr w0, [x9, #0]
    ldr w1, [x9, #4]
    ldr w2, [x9, #8]
    ldr w3, [x9, #12]
    ldr w4, [x9, #16]
    ldr w5, [x9, #20]
    ldr w6, [x9, #24]
    ldr w7, [x9, #28]

    // Block 0 (CHUNK_START)
    LOAD_MSG_{me}
    LOAD_IV_{me}
    ldr w12, [sp, #8]
    ldr w13, [sp, #12]
    mov w14, #64
    ldr w15, [sp, #0]
    orr w15, w15, #1
    COMPRESS_7ROUNDS_{me}

    // Blocks 1..14
    .rept 14
        LOAD_MSG_{me}
        LOAD_IV_{me}
        ldr w12, [sp, #8]
        ldr w13, [sp, #12]
        mov w14, #64
        ldr w15, [sp, #0]
        COMPRESS_7ROUNDS_{me}
    .endr

    // Block 15 (CHUNK_END)
    LOAD_MSG_{me}
    LOAD_IV_{me}
    ldr w12, [sp, #8]
    ldr w13, [sp, #12]
    mov w14, #64
    ldr w15, [sp, #0]
    orr w15, w15, #2
    COMPRESS_7ROUNDS_{me}

    // Store 32 output bytes (8 little-endian u32 words).
    str w0, [x17, #0]
    str w1, [x17, #4]
    str w2, [x17, #8]
    str w3, [x17, #12]
    str w4, [x17, #16]
    str w5, [x17, #20]
    str w6, [x17, #24]
    str w7, [x17, #28]

    add sp, sp, #16

    ldp x27, x28, [sp], #16
    ldp x25, x26, [sp], #16
    ldp x23, x24, [sp], #16
    ldp x21, x22, [sp], #16
    ldp x19, x20, [sp], #16
    ret
