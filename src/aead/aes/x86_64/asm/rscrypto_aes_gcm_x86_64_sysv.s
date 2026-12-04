// Copyright (c) 2026 rscrypto contributors
// SPDX-License-Identifier: Apache-2.0
//
// rscrypto-owned System V x86-64 AES-GCM fused CTR/GHASH kernels. Linux and
// Windows call them through extern "sysv64".
// Provenance: introduced in rscrypto local history by commit 11ebc4a and
// widened in commits 56f75c5, 1818785, and 819da76 for the rscrypto AES-GCM ABI.
//
// Each kernel is the body of a Rust naked function, which names, aligns, and places it.
// The body is this file, one kernel macro call, and the purges in
// rscrypto_aes_gcm_x86_64_sysv_purge.s. The me argument is the function's own symbol.
// Each macro, named label, and constant ends in it, so two rscrypto instances in one
// assembler stream, as fat LTO makes, define different names. Each body carries the constants
// that it reads. The elf argument is 0 for the Windows COFF object, which has no
// mergeable constant section.

.macro GCM_COUNTERS_16_SLOW_{me}
  vpbroadcastd zmm25, r10d

  vbroadcasti32x4 zmm0, XMMWORD PTR [rsi]
  vmovdqa64 zmm1, zmm0
  vmovdqa64 zmm2, zmm0
  vmovdqa64 zmm3, zmm0

  vmovdqa32 zmm24, zmm25
  vpaddd zmm24, zmm24, ZMMWORD PTR [rip + .Lrscrypto_x86_ctr_inc_z0_{me}]
  vpshufb zmm24, zmm24, zmm26
  vmovdqu32 zmm0{{k1}}, zmm24

  vmovdqa32 zmm24, zmm25
  vpaddd zmm24, zmm24, ZMMWORD PTR [rip + .Lrscrypto_x86_ctr_inc_z1_{me}]
  vpshufb zmm24, zmm24, zmm26
  vmovdqu32 zmm1{{k1}}, zmm24

  vmovdqa32 zmm24, zmm25
  vpaddd zmm24, zmm24, ZMMWORD PTR [rip + .Lrscrypto_x86_ctr_inc_z2_{me}]
  vpshufb zmm24, zmm24, zmm26
  vmovdqu32 zmm2{{k1}}, zmm24

  vpaddd zmm25, zmm25, ZMMWORD PTR [rip + .Lrscrypto_x86_ctr_inc_z3_{me}]
  vpshufb zmm25, zmm25, zmm26
  vmovdqu32 zmm3{{k1}}, zmm25
.endm

.macro GCM_COUNTERS_16_{me}
  mov eax, r10d
  cmp al, 241
  jae 1f
  bswap eax
  vpbroadcastd zmm24, eax

  vbroadcasti32x4 zmm25, XMMWORD PTR [rsi]
  vmovdqu32 zmm25{{k1}}, zmm24

  vpaddd zmm0, zmm25, ZMMWORD PTR [rip + .Lrscrypto_x86_ctr_incbe_z0_{me}]
  vpaddd zmm1, zmm25, ZMMWORD PTR [rip + .Lrscrypto_x86_ctr_incbe_z1_{me}]
  vpaddd zmm2, zmm25, ZMMWORD PTR [rip + .Lrscrypto_x86_ctr_incbe_z2_{me}]
  vpaddd zmm3, zmm25, ZMMWORD PTR [rip + .Lrscrypto_x86_ctr_incbe_z3_{me}]
  jmp 2f
1:
  GCM_COUNTERS_16_SLOW_{me}
2:
.endm

.macro GCMSIV_COUNTERS_16_{me}
  vpbroadcastd zmm25, r10d

  vbroadcasti32x4 zmm0, XMMWORD PTR [rsi]
  vmovdqa64 zmm1, zmm0
  vmovdqa64 zmm2, zmm0
  vmovdqa64 zmm3, zmm0

  vmovdqa32 zmm24, zmm25
  vpaddd zmm24, zmm24, ZMMWORD PTR [rip + .Lrscrypto_x86_gcmsiv_ctr_inc_z0_{me}]
  vmovdqu32 zmm0{{k1}}, zmm24

  vmovdqa32 zmm24, zmm25
  vpaddd zmm24, zmm24, ZMMWORD PTR [rip + .Lrscrypto_x86_gcmsiv_ctr_inc_z1_{me}]
  vmovdqu32 zmm1{{k1}}, zmm24

  vmovdqa32 zmm24, zmm25
  vpaddd zmm24, zmm24, ZMMWORD PTR [rip + .Lrscrypto_x86_gcmsiv_ctr_inc_z2_{me}]
  vmovdqu32 zmm2{{k1}}, zmm24

  vpaddd zmm25, zmm25, ZMMWORD PTR [rip + .Lrscrypto_x86_gcmsiv_ctr_inc_z3_{me}]
  vmovdqu32 zmm3{{k1}}, zmm25
.endm


.macro AES_ROUND_{me} off
  vbroadcasti32x4 zmm27, XMMWORD PTR [rdi + \off]
  vaesenc zmm0, zmm0, zmm27
  vaesenc zmm1, zmm1, zmm27
  vaesenc zmm2, zmm2, zmm27
  vaesenc zmm3, zmm3, zmm27
.endm

.macro AES_START_{me}
  vbroadcasti32x4 zmm27, XMMWORD PTR [rdi]
  vpxord zmm0, zmm0, zmm27
  vpxord zmm1, zmm1, zmm27
  vpxord zmm2, zmm2, zmm27
  vpxord zmm3, zmm3, zmm27
.endm

.macro AES_LAST_{me} off
  vbroadcasti32x4 zmm27, XMMWORD PTR [rdi + \off]
  vaesenclast zmm0, zmm0, zmm27
  vaesenclast zmm1, zmm1, zmm27
  vaesenclast zmm2, zmm2, zmm27
  vaesenclast zmm3, zmm3, zmm27
.endm

.macro AES_ENCRYPT_16_{me} aes256
  AES_START_{me}
  AES_ROUND_{me} 16
  AES_ROUND_{me} 32
  AES_ROUND_{me} 48
  AES_ROUND_{me} 64
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm


.macro GHASH_FOLD_{me} data, h
  vpclmulqdq zmm21, \data, \h, 0x00
  vpclmulqdq zmm22, \data, \h, 0x11

  vpshufd zmm23, \data, 0x4e
  vpxord zmm23, zmm23, \data
  vpshufd zmm24, \h, 0x4e
  vpxord zmm24, zmm24, \h
  vpclmulqdq zmm23, zmm23, zmm24, 0x00

  vpxorq zmm20, zmm20, zmm23
  vpxorq zmm28, zmm28, zmm21
  vpxorq zmm29, zmm29, zmm22
.endm

.macro GHASH_FOLD_MID_{me} data, h, mid_off
  vpclmulqdq zmm21, \data, \h, 0x00
  vpclmulqdq zmm22, \data, \h, 0x11

  vpshufd zmm23, \data, 0x4e
  vpxord zmm23, zmm23, \data
  vmovdqu64 zmm24, ZMMWORD PTR [rsp + \mid_off]
  vpclmulqdq zmm23, zmm23, zmm24, 0x00

  vpxorq zmm20, zmm20, zmm23
  vpxorq zmm28, zmm28, zmm21
  vpxorq zmm29, zmm29, zmm22
.endm

.macro GHASH_FOLD_MID_MEM_{me} data, h_off, mid_off
  vmovdqu64 zmm25, ZMMWORD PTR [r8 + \h_off]
  vpclmulqdq zmm21, \data, zmm25, 0x00
  vpclmulqdq zmm22, \data, zmm25, 0x11

  vpshufd zmm23, \data, 0x4e
  vpxord zmm23, zmm23, \data
  vmovdqu64 zmm24, ZMMWORD PTR [rsp + \mid_off]
  vpclmulqdq zmm23, zmm23, zmm24, 0x00

  vpxorq zmm20, zmm20, zmm23
  vpxorq zmm28, zmm28, zmm21
  vpxorq zmm29, zmm29, zmm22
.endm


.macro GHASH_PREP_{me} d0, d1, d2, d3
  vpshufb \d0, \d0, zmm31
  vpshufb \d1, \d1, zmm31
  vpshufb \d2, \d2, zmm31
  vpshufb \d3, \d3, zmm31

  vpxord \d0, \d0, zmm30

  vpxord zmm20, zmm20, zmm20
  vpxord zmm28, zmm28, zmm28
  vpxord zmm29, zmm29, zmm29
.endm


.macro GHASH_REDUCE_ASSEMBLE_{me}
  vpxorq zmm20, zmm20, zmm28
  vpxorq zmm20, zmm20, zmm29
  vpslldq zmm24, zmm20, 8
  vpxorq zmm28, zmm28, zmm24
  vpsrldq zmm24, zmm20, 8
  vpxorq zmm29, zmm29, zmm24
.endm

.macro GHASH_REDUCE_COLLAPSE_{me}
  vmovdqa64 ymm20, ymm28
  vextracti64x4 ymm21, zmm28, 1
  vpxorq ymm20, ymm20, ymm21
  vextracti64x2 xmm21, ymm20, 1
  vpxorq xmm20, xmm20, xmm21

  vmovdqa64 ymm22, ymm29
  vextracti64x4 ymm21, zmm29, 1
  vpxorq ymm22, ymm22, ymm21
  vextracti64x2 xmm21, ymm22, 1
  vpxorq xmm22, xmm22, xmm21
.endm

.macro GHASH_REDUCE_FOLD_LO_{me}
  vpsllq xmm21, xmm20, 63
  vpsllq xmm23, xmm20, 62
  vpsllq xmm24, xmm20, 57
  vpternlogq xmm21, xmm23, xmm24, 0x96
  vpslldq xmm21, xmm21, 8
  vpxorq xmm20, xmm20, xmm21
.endm

.macro GHASH_REDUCE_RIGHT_{me}
  vpsrlq xmm21, xmm20, 1
  vpsrlq xmm23, xmm20, 2
  vpsrlq xmm24, xmm20, 7
  vpternlogq xmm21, xmm23, xmm24, 0x96
  vpxorq xmm21, xmm21, xmm20
.endm

.macro GHASH_REDUCE_LEFT2_{me}
  vpsllq xmm23, xmm20, 63
  vpsllq xmm24, xmm20, 62
  vpsllq xmm30, xmm20, 57
  vpternlogq xmm23, xmm24, xmm30, 0x96
  vpsrldq xmm23, xmm23, 8
.endm

.macro GHASH_REDUCE_STORE_{me}
  vpternlogq xmm21, xmm23, xmm22, 0x96
  vmovdqu64 xmm30, xmm21
.endm

.macro GHASH_REDUCE_{me}
  GHASH_REDUCE_ASSEMBLE_{me}
  GHASH_REDUCE_COLLAPSE_{me}
  GHASH_REDUCE_FOLD_LO_{me}
  GHASH_REDUCE_RIGHT_{me}
  GHASH_REDUCE_LEFT2_{me}
  GHASH_REDUCE_STORE_{me}
.endm


.macro GHASH16_REG_{me} d0, d1, d2, d3
  GHASH16_REG_H_{me} \d0, \d1, \d2, \d3, zmm12, zmm13, zmm14, zmm15
.endm

.macro GHASH16_REG_H_{me} d0, d1, d2, d3, h0, h1, h2, h3
  GHASH_PREP_{me} \d0, \d1, \d2, \d3
  GHASH_FOLD_{me} \d0, \h0
  GHASH_FOLD_{me} \d1, \h1
  GHASH_FOLD_{me} \d2, \h2
  GHASH_FOLD_{me} \d3, \h3
  GHASH_REDUCE_{me}
.endm

.macro GHASH16_{me}
  GHASH16_REG_{me} zmm0, zmm1, zmm2, zmm3
.endm

.macro GHASH32_PREP_{me} d0, d1, d2, d3, d4, d5, d6, d7
  vpshufb \d0, \d0, zmm31
  vpshufb \d1, \d1, zmm31
  vpshufb \d2, \d2, zmm31
  vpshufb \d3, \d3, zmm31
  vpshufb \d4, \d4, zmm31
  vpshufb \d5, \d5, zmm31
  vpshufb \d6, \d6, zmm31
  vpshufb \d7, \d7, zmm31

  vpxord \d0, \d0, zmm30

  vpxord zmm20, zmm20, zmm20
  vpxord zmm28, zmm28, zmm28
  vpxord zmm29, zmm29, zmm29
.endm

.macro GHASH32_PREP_CONT_{me} d0, d1, d2, d3, d4, d5, d6, d7
  vpshufb \d0, \d0, zmm31
  vpshufb \d1, \d1, zmm31
  vpshufb \d2, \d2, zmm31
  vpshufb \d3, \d3, zmm31
  vpshufb \d4, \d4, zmm31
  vpshufb \d5, \d5, zmm31
  vpshufb \d6, \d6, zmm31
  vpshufb \d7, \d7, zmm31
.endm

.macro GHASH32_REG_{me} d0, d1, d2, d3, d4, d5, d6, d7
  GHASH32_PREP_{me} \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7
  GHASH_FOLD_{me} \d0, zmm12
  GHASH_FOLD_{me} \d1, zmm13
  GHASH_FOLD_{me} \d2, zmm14
  GHASH_FOLD_{me} \d3, zmm15
  GHASH_FOLD_{me} \d4, zmm16
  GHASH_FOLD_{me} \d5, zmm17
  GHASH_FOLD_{me} \d6, zmm18
  GHASH_FOLD_{me} \d7, zmm19
  GHASH_REDUCE_{me}
.endm

.macro GHASH32_REG_MID_{me} d0, d1, d2, d3, d4, d5, d6, d7
  GHASH32_PREP_{me} \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7
  GHASH_FOLD_MID_{me} \d0, zmm12, 0
  GHASH_FOLD_MID_{me} \d1, zmm13, 64
  GHASH_FOLD_MID_{me} \d2, zmm14, 128
  GHASH_FOLD_MID_{me} \d3, zmm15, 192
  GHASH_FOLD_MID_{me} \d4, zmm16, 256
  GHASH_FOLD_MID_{me} \d5, zmm17, 320
  GHASH_FOLD_MID_{me} \d6, zmm18, 384
  GHASH_FOLD_MID_{me} \d7, zmm19, 448
  GHASH_REDUCE_{me}
.endm

.macro GHASH32_REG_MID_CONT_{me} d0, d1, d2, d3, d4, d5, d6, d7
  GHASH32_PREP_CONT_{me} \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7
  GHASH_FOLD_MID_{me} \d0, zmm12, 0
  GHASH_FOLD_MID_{me} \d1, zmm13, 64
  GHASH_FOLD_MID_{me} \d2, zmm14, 128
  GHASH_FOLD_MID_{me} \d3, zmm15, 192
  GHASH_FOLD_MID_{me} \d4, zmm16, 256
  GHASH_FOLD_MID_{me} \d5, zmm17, 320
  GHASH_FOLD_MID_{me} \d6, zmm18, 384
  GHASH_FOLD_MID_{me} \d7, zmm19, 448
  GHASH_REDUCE_{me}
.endm

.macro GHASH32_PRECOMPUTE_MID_{me}
  vpshufd zmm20, zmm12, 0x4e
  vpxord zmm20, zmm20, zmm12
  vmovdqu64 ZMMWORD PTR [rsp], zmm20
  vpshufd zmm20, zmm13, 0x4e
  vpxord zmm20, zmm20, zmm13
  vmovdqu64 ZMMWORD PTR [rsp + 64], zmm20
  vpshufd zmm20, zmm14, 0x4e
  vpxord zmm20, zmm20, zmm14
  vmovdqu64 ZMMWORD PTR [rsp + 128], zmm20
  vpshufd zmm20, zmm15, 0x4e
  vpxord zmm20, zmm20, zmm15
  vmovdqu64 ZMMWORD PTR [rsp + 192], zmm20
  vpshufd zmm20, zmm16, 0x4e
  vpxord zmm20, zmm20, zmm16
  vmovdqu64 ZMMWORD PTR [rsp + 256], zmm20
  vpshufd zmm20, zmm17, 0x4e
  vpxord zmm20, zmm20, zmm17
  vmovdqu64 ZMMWORD PTR [rsp + 320], zmm20
  vpshufd zmm20, zmm18, 0x4e
  vpxord zmm20, zmm20, zmm18
  vmovdqu64 ZMMWORD PTR [rsp + 384], zmm20
  vpshufd zmm20, zmm19, 0x4e
  vpxord zmm20, zmm20, zmm19
  vmovdqu64 ZMMWORD PTR [rsp + 448], zmm20
.endm

.macro GHASH32_PRECOMPUTE_MID_H64_{me}
  vpshufd zmm20, zmm12, 0x4e
  vpxord zmm20, zmm20, zmm12
  vmovdqu64 ZMMWORD PTR [rsp + 512], zmm20
  vpshufd zmm20, zmm13, 0x4e
  vpxord zmm20, zmm20, zmm13
  vmovdqu64 ZMMWORD PTR [rsp + 576], zmm20
  vpshufd zmm20, zmm14, 0x4e
  vpxord zmm20, zmm20, zmm14
  vmovdqu64 ZMMWORD PTR [rsp + 640], zmm20
  vpshufd zmm20, zmm15, 0x4e
  vpxord zmm20, zmm20, zmm15
  vmovdqu64 ZMMWORD PTR [rsp + 704], zmm20
  vpshufd zmm20, zmm16, 0x4e
  vpxord zmm20, zmm20, zmm16
  vmovdqu64 ZMMWORD PTR [rsp + 768], zmm20
  vpshufd zmm20, zmm17, 0x4e
  vpxord zmm20, zmm20, zmm17
  vmovdqu64 ZMMWORD PTR [rsp + 832], zmm20
  vpshufd zmm20, zmm18, 0x4e
  vpxord zmm20, zmm20, zmm18
  vmovdqu64 ZMMWORD PTR [rsp + 896], zmm20
  vpshufd zmm20, zmm19, 0x4e
  vpxord zmm20, zmm20, zmm19
  vmovdqu64 ZMMWORD PTR [rsp + 960], zmm20
.endm

.macro GHASH32_PRECOMPUTE_MID_MEM_{me} h_base, mid_base
  vmovdqu64 zmm20, ZMMWORD PTR [r8 + \h_base]
  vpshufd zmm21, zmm20, 0x4e
  vpxord zmm21, zmm21, zmm20
  vmovdqu64 ZMMWORD PTR [rsp + \mid_base], zmm21
  vmovdqu64 zmm20, ZMMWORD PTR [r8 + \h_base + 64]
  vpshufd zmm21, zmm20, 0x4e
  vpxord zmm21, zmm21, zmm20
  vmovdqu64 ZMMWORD PTR [rsp + \mid_base + 64], zmm21
  vmovdqu64 zmm20, ZMMWORD PTR [r8 + \h_base + 128]
  vpshufd zmm21, zmm20, 0x4e
  vpxord zmm21, zmm21, zmm20
  vmovdqu64 ZMMWORD PTR [rsp + \mid_base + 128], zmm21
  vmovdqu64 zmm20, ZMMWORD PTR [r8 + \h_base + 192]
  vpshufd zmm21, zmm20, 0x4e
  vpxord zmm21, zmm21, zmm20
  vmovdqu64 ZMMWORD PTR [rsp + \mid_base + 192], zmm21
  vmovdqu64 zmm20, ZMMWORD PTR [r8 + \h_base + 256]
  vpshufd zmm21, zmm20, 0x4e
  vpxord zmm21, zmm21, zmm20
  vmovdqu64 ZMMWORD PTR [rsp + \mid_base + 256], zmm21
  vmovdqu64 zmm20, ZMMWORD PTR [r8 + \h_base + 320]
  vpshufd zmm21, zmm20, 0x4e
  vpxord zmm21, zmm21, zmm20
  vmovdqu64 ZMMWORD PTR [rsp + \mid_base + 320], zmm21
  vmovdqu64 zmm20, ZMMWORD PTR [r8 + \h_base + 384]
  vpshufd zmm21, zmm20, 0x4e
  vpxord zmm21, zmm21, zmm20
  vmovdqu64 ZMMWORD PTR [rsp + \mid_base + 384], zmm21
  vmovdqu64 zmm20, ZMMWORD PTR [r8 + \h_base + 448]
  vpshufd zmm21, zmm20, 0x4e
  vpxord zmm21, zmm21, zmm20
  vmovdqu64 ZMMWORD PTR [rsp + \mid_base + 448], zmm21
.endm

.macro GCM_LOAD_H64_FIRST_{me}
  vmovdqu64 zmm12, ZMMWORD PTR [r8]
  vmovdqu64 zmm13, ZMMWORD PTR [r8 + 64]
  vmovdqu64 zmm14, ZMMWORD PTR [r8 + 128]
  vmovdqu64 zmm15, ZMMWORD PTR [r8 + 192]
  vmovdqu64 zmm16, ZMMWORD PTR [r8 + 256]
  vmovdqu64 zmm17, ZMMWORD PTR [r8 + 320]
  vmovdqu64 zmm18, ZMMWORD PTR [r8 + 384]
  vmovdqu64 zmm19, ZMMWORD PTR [r8 + 448]
.endm

.macro GCM_LOAD_H64_SECOND_{me}
  vmovdqu64 zmm12, ZMMWORD PTR [r8 + 512]
  vmovdqu64 zmm13, ZMMWORD PTR [r8 + 576]
  vmovdqu64 zmm14, ZMMWORD PTR [r8 + 640]
  vmovdqu64 zmm15, ZMMWORD PTR [r8 + 704]
  vmovdqu64 zmm16, ZMMWORD PTR [r8 + 768]
  vmovdqu64 zmm17, ZMMWORD PTR [r8 + 832]
  vmovdqu64 zmm18, ZMMWORD PTR [r8 + 896]
  vmovdqu64 zmm19, ZMMWORD PTR [r8 + 960]
.endm

.macro GCM_LOAD_H128_LAST_{me}
  vmovdqu64 zmm12, ZMMWORD PTR [r8 + 1536]
  vmovdqu64 zmm13, ZMMWORD PTR [r8 + 1600]
  vmovdqu64 zmm14, ZMMWORD PTR [r8 + 1664]
  vmovdqu64 zmm15, ZMMWORD PTR [r8 + 1728]
  vmovdqu64 zmm16, ZMMWORD PTR [r8 + 1792]
  vmovdqu64 zmm17, ZMMWORD PTR [r8 + 1856]
  vmovdqu64 zmm18, ZMMWORD PTR [r8 + 1920]
  vmovdqu64 zmm19, ZMMWORD PTR [r8 + 1984]
.endm


.macro AES_ENCRYPT_16_WITH_GHASH_{me} aes256, d0, d1, d2, d3
  AES_START_{me}
  GHASH_PREP_{me} \d0, \d1, \d2, \d3
  AES_ROUND_{me} 16
  GHASH_FOLD_{me} \d0, zmm12
  AES_ROUND_{me} 32
  GHASH_FOLD_{me} \d1, zmm13
  AES_ROUND_{me} 48
  GHASH_FOLD_{me} \d2, zmm14
  AES_ROUND_{me} 64
  GHASH_FOLD_{me} \d3, zmm15
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    GHASH_REDUCE_{me}
    AES_LAST_{me} 224
  .else
    GHASH_REDUCE_{me}
    AES_LAST_{me} 160
  .endif
.endm

.macro AES_ENCRYPT_16_WITH_GHASH32_LOW_{me} aes256, d0, d1, d2, d3, d4, d5, d6, d7
  AES_START_{me}
  GHASH32_PREP_{me} \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7
  GHASH_FOLD_MID_{me} \d0, zmm12, 0
  AES_ROUND_{me} 16
  GHASH_FOLD_MID_{me} \d1, zmm13, 64
  AES_ROUND_{me} 32
  GHASH_FOLD_MID_{me} \d2, zmm14, 128
  AES_ROUND_{me} 48
  GHASH_FOLD_MID_{me} \d3, zmm15, 192
  vmovdqu64 \d0, ZMMWORD PTR [r12]
  vmovdqu64 \d1, ZMMWORD PTR [r12 + 64]
  vmovdqu64 \d2, ZMMWORD PTR [r12 + 128]
  vmovdqu64 \d3, ZMMWORD PTR [r12 + 192]
  AES_ROUND_{me} 64
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm

.macro AES_ENCRYPT_16_WITH_GHASH32_HIGH_{me} aes256, d4, d5, d6, d7
  AES_START_{me}
  GHASH_FOLD_MID_{me} \d4, zmm16, 256
  AES_ROUND_{me} 16
  GHASH_FOLD_MID_{me} \d5, zmm17, 320
  AES_ROUND_{me} 32
  GHASH_FOLD_MID_{me} \d6, zmm18, 384
  AES_ROUND_{me} 48
  GHASH_FOLD_MID_{me} \d7, zmm19, 448
  vmovdqu64 \d4, ZMMWORD PTR [r12]
  vmovdqu64 \d5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 \d6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 \d7, ZMMWORD PTR [r12 + 192]
  GHASH_REDUCE_ASSEMBLE_{me}
  GHASH_REDUCE_COLLAPSE_{me}
  AES_ROUND_{me} 64
  GHASH_REDUCE_FOLD_LO_{me}
  AES_ROUND_{me} 80
  GHASH_REDUCE_RIGHT_{me}
  AES_ROUND_{me} 96
  GHASH_REDUCE_LEFT2_{me}
  AES_ROUND_{me} 112
  GHASH_REDUCE_STORE_{me}
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm

.macro AES_ENCRYPT_16_WITH_GHASH64_FIRST_LOW_{me} aes256, d0, d1, d2, d3, d4, d5, d6, d7
  AES_START_{me}
  GHASH32_PREP_{me} \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7
  GHASH_FOLD_MID_MEM_{me} \d0, 0, 512
  AES_ROUND_{me} 16
  GHASH_FOLD_MID_MEM_{me} \d1, 64, 576
  AES_ROUND_{me} 32
  GHASH_FOLD_MID_MEM_{me} \d2, 128, 640
  AES_ROUND_{me} 48
  GHASH_FOLD_MID_MEM_{me} \d3, 192, 704
  vmovdqu64 \d0, ZMMWORD PTR [r12]
  vmovdqu64 \d1, ZMMWORD PTR [r12 + 64]
  vmovdqu64 \d2, ZMMWORD PTR [r12 + 128]
  vmovdqu64 \d3, ZMMWORD PTR [r12 + 192]
  AES_ROUND_{me} 64
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm

.macro AES_ENCRYPT_16_WITH_GHASH64_FIRST_HIGH_{me} aes256, d4, d5, d6, d7
  AES_START_{me}
  GHASH_FOLD_MID_MEM_{me} \d4, 256, 768
  AES_ROUND_{me} 16
  GHASH_FOLD_MID_MEM_{me} \d5, 320, 832
  AES_ROUND_{me} 32
  GHASH_FOLD_MID_MEM_{me} \d6, 384, 896
  AES_ROUND_{me} 48
  GHASH_FOLD_MID_MEM_{me} \d7, 448, 960
  vmovdqu64 \d4, ZMMWORD PTR [r12]
  vmovdqu64 \d5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 \d6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 \d7, ZMMWORD PTR [r12 + 192]
  AES_ROUND_{me} 64
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm

.macro AES_ENCRYPT_16_WITH_GHASH32_LOW_CONT_{me} aes256, d0, d1, d2, d3, d4, d5, d6, d7
  AES_START_{me}
  GHASH32_PREP_CONT_{me} \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7
  GHASH_FOLD_MID_{me} \d0, zmm12, 0
  AES_ROUND_{me} 16
  GHASH_FOLD_MID_{me} \d1, zmm13, 64
  AES_ROUND_{me} 32
  GHASH_FOLD_MID_{me} \d2, zmm14, 128
  AES_ROUND_{me} 48
  GHASH_FOLD_MID_{me} \d3, zmm15, 192
  vmovdqu64 \d0, ZMMWORD PTR [r12]
  vmovdqu64 \d1, ZMMWORD PTR [r12 + 64]
  vmovdqu64 \d2, ZMMWORD PTR [r12 + 128]
  vmovdqu64 \d3, ZMMWORD PTR [r12 + 192]
  AES_ROUND_{me} 64
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm

.macro AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_INIT_{me} aes256, h_base, mid_base, d0, d1, d2, d3, d4, d5, d6, d7
  AES_START_{me}
  GHASH32_PREP_{me} \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7
  GHASH_FOLD_MID_MEM_{me} \d0, \h_base, \mid_base
  AES_ROUND_{me} 16
  GHASH_FOLD_MID_MEM_{me} \d1, \h_base + 64, \mid_base + 64
  AES_ROUND_{me} 32
  GHASH_FOLD_MID_MEM_{me} \d2, \h_base + 128, \mid_base + 128
  AES_ROUND_{me} 48
  GHASH_FOLD_MID_MEM_{me} \d3, \h_base + 192, \mid_base + 192
  vmovdqu64 \d0, ZMMWORD PTR [r12]
  vmovdqu64 \d1, ZMMWORD PTR [r12 + 64]
  vmovdqu64 \d2, ZMMWORD PTR [r12 + 128]
  vmovdqu64 \d3, ZMMWORD PTR [r12 + 192]
  AES_ROUND_{me} 64
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm

.macro AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_CONT_{me} aes256, h_base, mid_base, d0, d1, d2, d3, d4, d5, d6, d7
  AES_START_{me}
  GHASH32_PREP_CONT_{me} \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7
  GHASH_FOLD_MID_MEM_{me} \d0, \h_base, \mid_base
  AES_ROUND_{me} 16
  GHASH_FOLD_MID_MEM_{me} \d1, \h_base + 64, \mid_base + 64
  AES_ROUND_{me} 32
  GHASH_FOLD_MID_MEM_{me} \d2, \h_base + 128, \mid_base + 128
  AES_ROUND_{me} 48
  GHASH_FOLD_MID_MEM_{me} \d3, \h_base + 192, \mid_base + 192
  vmovdqu64 \d0, ZMMWORD PTR [r12]
  vmovdqu64 \d1, ZMMWORD PTR [r12 + 64]
  vmovdqu64 \d2, ZMMWORD PTR [r12 + 128]
  vmovdqu64 \d3, ZMMWORD PTR [r12 + 192]
  AES_ROUND_{me} 64
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm

.macro AES_ENCRYPT_16_WITH_GHASH32_MEM_HIGH_{me} aes256, h_base, mid_base, d4, d5, d6, d7
  AES_START_{me}
  GHASH_FOLD_MID_MEM_{me} \d4, \h_base + 256, \mid_base + 256
  AES_ROUND_{me} 16
  GHASH_FOLD_MID_MEM_{me} \d5, \h_base + 320, \mid_base + 320
  AES_ROUND_{me} 32
  GHASH_FOLD_MID_MEM_{me} \d6, \h_base + 384, \mid_base + 384
  AES_ROUND_{me} 48
  GHASH_FOLD_MID_MEM_{me} \d7, \h_base + 448, \mid_base + 448
  vmovdqu64 \d4, ZMMWORD PTR [r12]
  vmovdqu64 \d5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 \d6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 \d7, ZMMWORD PTR [r12 + 192]
  AES_ROUND_{me} 64
  AES_ROUND_{me} 80
  AES_ROUND_{me} 96
  AES_ROUND_{me} 112
  AES_ROUND_{me} 128
  AES_ROUND_{me} 144
  .if \aes256
    AES_ROUND_{me} 160
    AES_ROUND_{me} 176
    AES_ROUND_{me} 192
    AES_ROUND_{me} 208
    AES_LAST_{me} 224
  .else
    AES_LAST_{me} 160
  .endif
.endm


.macro GCM_CLEAR_SCRATCH_{me} bytes
  // The aligned workspace holds key-derived GHASH powers. Explicit assembly
  // stores cannot be removed by LLVM; preserve the saved rsp just above it.
  vpxord zmm0, zmm0, zmm0
  .irp offset, 0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1088, 1152, 1216, 1280, 1344, 1408, 1472, 1536, 1600, 1664, 1728, 1792, 1856, 1920, 1984
    .if \offset < \bytes
      vmovdqa64 ZMMWORD PTR [rsp + \offset], zmm0
    .endif
  .endr
.endm

.macro GCM_ADVANCE_READ256_{me}
  add r12, 256
  test r13, r13
  jz .Lgcm_contiguous\@_{me}
  add r13, 8
  mov r12, QWORD PTR [r13]
.Lgcm_contiguous\@_{me}:
.endm

.macro AES_GCM_STORE_Z_{me} open, d0, d1, d2, d3
  .if \open
    vmovdqu64 \d0, ZMMWORD PTR [r12]
    vmovdqu64 \d1, ZMMWORD PTR [r12 + 64]
    vmovdqu64 \d2, ZMMWORD PTR [r12 + 128]
    vmovdqu64 \d3, ZMMWORD PTR [r12 + 192]
    vpxord zmm0, zmm0, \d0
    vpxord zmm1, zmm1, \d1
    vpxord zmm2, zmm2, \d2
    vpxord zmm3, zmm3, \d3
    vmovdqu64 ZMMWORD PTR [rdx], zmm0
    vmovdqu64 ZMMWORD PTR [rdx + 64], zmm1
    vmovdqu64 ZMMWORD PTR [rdx + 128], zmm2
    vmovdqu64 ZMMWORD PTR [rdx + 192], zmm3
  .else
    vmovdqu64 \d0, ZMMWORD PTR [r12]
    vmovdqu64 \d1, ZMMWORD PTR [r12 + 64]
    vmovdqu64 \d2, ZMMWORD PTR [r12 + 128]
    vmovdqu64 \d3, ZMMWORD PTR [r12 + 192]
    vpxord \d0, \d0, zmm0
    vpxord \d1, \d1, zmm1
    vpxord \d2, \d2, zmm2
    vpxord \d3, \d3, zmm3
    vmovdqu64 ZMMWORD PTR [rdx], \d0
    vmovdqu64 ZMMWORD PTR [rdx + 64], \d1
    vmovdqu64 ZMMWORD PTR [rdx + 128], \d2
    vmovdqu64 ZMMWORD PTR [rdx + 192], \d3
  .endif
.endm

.macro AES_GCM_STORE_Z_LOADED_{me} open, d0, d1, d2, d3
  .if \open
    vpxord zmm0, zmm0, \d0
    vpxord zmm1, zmm1, \d1
    vpxord zmm2, zmm2, \d2
    vpxord zmm3, zmm3, \d3
    vmovdqu64 ZMMWORD PTR [rdx], zmm0
    vmovdqu64 ZMMWORD PTR [rdx + 64], zmm1
    vmovdqu64 ZMMWORD PTR [rdx + 128], zmm2
    vmovdqu64 ZMMWORD PTR [rdx + 192], zmm3
  .else
    vpxord \d0, \d0, zmm0
    vpxord \d1, \d1, zmm1
    vpxord \d2, \d2, zmm2
    vpxord \d3, \d3, zmm3
    vmovdqu64 ZMMWORD PTR [rdx], \d0
    vmovdqu64 ZMMWORD PTR [rdx + 64], \d1
    vmovdqu64 ZMMWORD PTR [rdx + 128], \d2
    vmovdqu64 ZMMWORD PTR [rdx + 192], \d3
  .endif
.endm

.macro AES_GCM_16X_FUNC_{me} name, aes256, open
  push r12
  push r13
  mov r12, QWORD PTR [r9 + 32]
  mov r13, QWORD PTR [r9 + 40]
  test r13, r13
  jz .L\name\()_input_ready
  mov r12, QWORD PTR [r13]
.L\name\()_input_ready:
  xor r11d, r11d
  mov r10d, DWORD PTR [r9 + 16]

  cmp rcx, 256
  jae .L\name\()_have_min
  mov DWORD PTR [r9 + 16], r10d
  vzeroupper
  pop r13
  pop r12
  mov QWORD PTR [rsp - 16], 0
  mov QWORD PTR [rsp - 8], 0
  ret

.L\name\()_have_min:
  vmovdqu64 zmm31, ZMMWORD PTR [rip + .Lrscrypto_x86_gcm_bswap_{me}]
  vmovdqu64 zmm26, ZMMWORD PTR [rip + .Lrscrypto_x86_dword_bswap_{me}]
  vpxord zmm30, zmm30, zmm30
  vmovdqu64 xmm30, XMMWORD PTR [r9]
  mov eax, 0x8888
  kmovw k1, eax

  cmp rcx, 512
  jb .L\name\()_single_16

  mov rax, rsp
  sub rsp, 576
  and rsp, -64
  mov QWORD PTR [rsp + 512], rax
  vmovdqu64 zmm12, ZMMWORD PTR [r8]
  vmovdqu64 zmm13, ZMMWORD PTR [r8 + 64]
  vmovdqu64 zmm14, ZMMWORD PTR [r8 + 128]
  vmovdqu64 zmm15, ZMMWORD PTR [r8 + 192]
  vmovdqu64 zmm16, ZMMWORD PTR [r8 + 256]
  vmovdqu64 zmm17, ZMMWORD PTR [r8 + 320]
  vmovdqu64 zmm18, ZMMWORD PTR [r8 + 384]
  vmovdqu64 zmm19, ZMMWORD PTR [r8 + 448]
  GHASH32_PRECOMPUTE_MID_{me}

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm4, ZMMWORD PTR [r12]
  vmovdqu64 zmm5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm7, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm8, ZMMWORD PTR [r12]
  vmovdqu64 zmm9, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm10, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm11, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256
  cmp rcx, 512
  jb .L\name\()_final_32

  .p2align 5
.L\name\()_loop_32:
  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_LOW_{me} \aes256, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_HIGH_{me} \aes256, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256
  cmp rcx, 512
  jae .L\name\()_loop_32

.L\name\()_final_32:
  GHASH32_REG_MID_{me} zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  cmp rcx, 256
  jb .L\name\()_done_stack

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm4, ZMMWORD PTR [r12]
  vmovdqu64 zmm5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm7, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256
  GHASH16_REG_H_{me} zmm4, zmm5, zmm6, zmm7, zmm16, zmm17, zmm18, zmm19

.L\name\()_done_stack:
  GCM_CLEAR_SCRATCH_{me} 512
  mov rsp, QWORD PTR [rsp + 512]
  jmp .L\name\()_done

.L\name\()_single_16:
  vmovdqu64 zmm12, ZMMWORD PTR [r8 + 256]
  vmovdqu64 zmm13, ZMMWORD PTR [r8 + 320]
  vmovdqu64 zmm14, ZMMWORD PTR [r8 + 384]
  vmovdqu64 zmm15, ZMMWORD PTR [r8 + 448]

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm4, ZMMWORD PTR [r12]
  vmovdqu64 zmm5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm7, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256
  GHASH16_REG_{me} zmm4, zmm5, zmm6, zmm7

.L\name\()_done:
  vmovdqu64 XMMWORD PTR [r9], xmm30
  mov DWORD PTR [r9 + 16], r10d
  mov QWORD PTR [r9 + 24], r11
  vzeroupper
  pop r13
  pop r12
  mov QWORD PTR [rsp - 16], 0
  mov QWORD PTR [rsp - 8], 0
  ret
  GCM_CONSTANTS_{me}
.endm

.macro AES_GCM_64X_FUNC_{me} name, aes256, open
  push r12
  push r13
  mov r12, QWORD PTR [r9 + 32]
  mov r13, QWORD PTR [r9 + 40]
  test r13, r13
  jz .L\name\()_input_ready
  mov r12, QWORD PTR [r13]
.L\name\()_input_ready:
  xor r11d, r11d
  mov r10d, DWORD PTR [r9 + 16]

  cmp rcx, 1024
  jae .L\name\()_have_min
  mov DWORD PTR [r9 + 16], r10d
  vzeroupper
  pop r13
  pop r12
  mov QWORD PTR [rsp - 16], 0
  mov QWORD PTR [rsp - 8], 0
  ret

.L\name\()_have_min:
  vmovdqu64 zmm31, ZMMWORD PTR [rip + .Lrscrypto_x86_gcm_bswap_{me}]
  vmovdqu64 zmm26, ZMMWORD PTR [rip + .Lrscrypto_x86_dword_bswap_{me}]
  vpxord zmm30, zmm30, zmm30
  vmovdqu64 xmm30, XMMWORD PTR [r9]
  mov eax, 0x8888
  kmovw k1, eax

  mov rax, rsp
  sub rsp, 1088
  and rsp, -64
  mov QWORD PTR [rsp + 1024], rax

  GCM_LOAD_H64_SECOND_{me}
  GHASH32_PRECOMPUTE_MID_{me}
  GCM_LOAD_H64_FIRST_{me}
  GHASH32_PRECOMPUTE_MID_H64_{me}
  GCM_LOAD_H64_SECOND_{me}

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm4, ZMMWORD PTR [r12]
  vmovdqu64 zmm5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm7, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm8, ZMMWORD PTR [r12]
  vmovdqu64 zmm9, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm10, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm11, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  cmp rcx, 1024
  jb .L\name\()_maybe_final_pair

  .p2align 5
.L\name\()_loop_64:
  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH64_FIRST_LOW_{me} \aes256, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH64_FIRST_HIGH_{me} \aes256, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_LOW_CONT_{me} \aes256, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_HIGH_{me} \aes256, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256
  cmp rcx, 1024
  jae .L\name\()_loop_64

.L\name\()_maybe_final_pair:
  cmp rcx, 512
  jae .L\name\()_final_pair

.L\name\()_final_32:
  GHASH32_REG_MID_{me} zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  cmp rcx, 256
  jb .L\name\()_done_stack

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm4, ZMMWORD PTR [r12]
  vmovdqu64 zmm5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm7, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256
  GHASH16_REG_H_{me} zmm4, zmm5, zmm6, zmm7, zmm16, zmm17, zmm18, zmm19
  jmp .L\name\()_done_stack

.L\name\()_final_pair:
  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH64_FIRST_LOW_{me} \aes256, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH64_FIRST_HIGH_{me} \aes256, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GHASH32_REG_MID_CONT_{me} zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  cmp rcx, 256
  jb .L\name\()_done_stack

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm4, ZMMWORD PTR [r12]
  vmovdqu64 zmm5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm7, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256
  GHASH16_REG_H_{me} zmm4, zmm5, zmm6, zmm7, zmm16, zmm17, zmm18, zmm19

.L\name\()_done_stack:
  GCM_CLEAR_SCRATCH_{me} 1024
  mov rsp, QWORD PTR [rsp + 1024]

.L\name\()_done:
  vmovdqu64 XMMWORD PTR [r9], xmm30
  mov DWORD PTR [r9 + 16], r10d
  mov QWORD PTR [r9 + 24], r11
  vzeroupper
  pop r13
  pop r12
  mov QWORD PTR [rsp - 16], 0
  mov QWORD PTR [rsp - 8], 0
  ret
  GCM_CONSTANTS_{me}
.endm

.macro AES_GCM_128X_FUNC_{me} name, aes256, open
  push r12
  push r13
  mov r12, QWORD PTR [r9 + 32]
  mov r13, QWORD PTR [r9 + 40]
  test r13, r13
  jz .L\name\()_input_ready
  mov r12, QWORD PTR [r13]
.L\name\()_input_ready:
  xor r11d, r11d
  mov r10d, DWORD PTR [r9 + 16]

  cmp rcx, 4096
  jb .L\name\()_ret_unprocessed
  mov rax, rcx
  and rax, 2047
  jnz .L\name\()_ret_unprocessed
  jmp .L\name\()_have_min

.L\name\()_ret_unprocessed:
  mov DWORD PTR [r9 + 16], r10d
  vzeroupper
  pop r13
  pop r12
  mov QWORD PTR [rsp - 16], 0
  mov QWORD PTR [rsp - 8], 0
  ret

.L\name\()_have_min:
  vmovdqu64 zmm31, ZMMWORD PTR [rip + .Lrscrypto_x86_gcm_bswap_{me}]
  vmovdqu64 zmm26, ZMMWORD PTR [rip + .Lrscrypto_x86_dword_bswap_{me}]
  vpxord zmm30, zmm30, zmm30
  vmovdqu64 xmm30, XMMWORD PTR [r9]
  mov eax, 0x8888
  kmovw k1, eax

  mov rax, rsp
  sub rsp, 2112
  and rsp, -64
  mov QWORD PTR [rsp + 2048], rax

  GCM_LOAD_H128_LAST_{me}
  GHASH32_PRECOMPUTE_MID_{me}
  GHASH32_PRECOMPUTE_MID_MEM_{me} 0, 512
  GHASH32_PRECOMPUTE_MID_MEM_{me} 512, 1024
  GHASH32_PRECOMPUTE_MID_MEM_{me} 1024, 1536

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm4, ZMMWORD PTR [r12]
  vmovdqu64 zmm5, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm6, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm7, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  vmovdqu64 zmm8, ZMMWORD PTR [r12]
  vmovdqu64 zmm9, ZMMWORD PTR [r12 + 64]
  vmovdqu64 zmm10, ZMMWORD PTR [r12 + 128]
  vmovdqu64 zmm11, ZMMWORD PTR [r12 + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  cmp rcx, 2048
  jb .L\name\()_final_128

  .p2align 5
.L\name\()_loop_128:
  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_INIT_{me} \aes256, 0, 512, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_HIGH_{me} \aes256, 0, 512, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_CONT_{me} \aes256, 512, 1024, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_HIGH_{me} \aes256, 512, 1024, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_CONT_{me} \aes256, 1024, 1536, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_HIGH_{me} \aes256, 1024, 1536, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_LOW_CONT_{me} \aes256, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_HIGH_{me} \aes256, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256
  cmp rcx, 2048
  jae .L\name\()_loop_128

.L\name\()_final_128:
  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_INIT_{me} \aes256, 0, 512, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_HIGH_{me} \aes256, 0, 512, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_CONT_{me} \aes256, 512, 1024, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_HIGH_{me} \aes256, 512, 1024, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_CONT_{me} \aes256, 1024, 1536, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GCM_COUNTERS_16_{me}

  AES_ENCRYPT_16_WITH_GHASH32_MEM_HIGH_{me} \aes256, 1024, 1536, zmm8, zmm9, zmm10, zmm11
  AES_GCM_STORE_Z_LOADED_{me} \open, zmm8, zmm9, zmm10, zmm11

  add rdx, 256
  GCM_ADVANCE_READ256_{me}
  sub rcx, 256
  add r10d, 16
  add r11, 256

  GHASH32_REG_MID_CONT_{me} zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11

  GCM_CLEAR_SCRATCH_{me} 2048
  mov rsp, QWORD PTR [rsp + 2048]
  vmovdqu64 XMMWORD PTR [r9], xmm30
  mov DWORD PTR [r9 + 16], r10d
  mov QWORD PTR [r9 + 24], r11
  vzeroupper
  pop r13
  pop r12
  mov QWORD PTR [rsp - 16], 0
  mov QWORD PTR [rsp - 8], 0
  ret
  GCM_CONSTANTS_{me}
.endm

.macro AES_GCMSIV_CTR_16X_FUNC_{me} name, aes256
  xor r11d, r11d
  cmp rcx, 256
  jb .L\name\()_done

  mov r10d, DWORD PTR [rsi]
  mov eax, 0x1111
  kmovw k1, eax

  .p2align 5
.L\name\()_loop:
  GCMSIV_COUNTERS_16_{me}

  vmovdqu64 zmm4, ZMMWORD PTR [rdx]
  vmovdqu64 zmm5, ZMMWORD PTR [rdx + 64]
  vmovdqu64 zmm6, ZMMWORD PTR [rdx + 128]
  vmovdqu64 zmm7, ZMMWORD PTR [rdx + 192]
  AES_ENCRYPT_16_{me} \aes256
  AES_GCM_STORE_Z_LOADED_{me} 0, zmm4, zmm5, zmm6, zmm7

  add rdx, 256
  add r11, 256
  sub rcx, 256
  add r10d, 16
  cmp rcx, 256
  jae .L\name\()_loop

.L\name\()_done:
  mov rax, r11
  vzeroupper
  ret
  GCMSIV_CONSTANTS_{me}
.endm

// The 64-byte constants that the AES-GCM kernels read.
.macro GCM_CONSTANTS_{me}
  .if {elf}
  .pushsection .rodata.cst64,"aM",@progbits,64
  .else
  .pushsection .rdata,"dr"
  .endif
.p2align 6
.Lrscrypto_x86_gcm_bswap_{me}:
  .byte 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
  .byte 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
  .byte 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
  .byte 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0

.p2align 6
.Lrscrypto_x86_dword_bswap_{me}:
  .byte 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12
  .byte 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12
  .byte 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12
  .byte 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12

.p2align 6
.Lrscrypto_x86_ctr_inc_z0_{me}:
  .long 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3
.Lrscrypto_x86_ctr_inc_z1_{me}:
  .long 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7
.Lrscrypto_x86_ctr_inc_z2_{me}:
  .long 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 0, 11
.Lrscrypto_x86_ctr_inc_z3_{me}:
  .long 0, 0, 0, 12, 0, 0, 0, 13, 0, 0, 0, 14, 0, 0, 0, 15

.p2align 6
.Lrscrypto_x86_ctr_incbe_z0_{me}:
  .long 0, 0, 0, 0x00000000, 0, 0, 0, 0x01000000, 0, 0, 0, 0x02000000, 0, 0, 0, 0x03000000
.Lrscrypto_x86_ctr_incbe_z1_{me}:
  .long 0, 0, 0, 0x04000000, 0, 0, 0, 0x05000000, 0, 0, 0, 0x06000000, 0, 0, 0, 0x07000000
.Lrscrypto_x86_ctr_incbe_z2_{me}:
  .long 0, 0, 0, 0x08000000, 0, 0, 0, 0x09000000, 0, 0, 0, 0x0a000000, 0, 0, 0, 0x0b000000
.Lrscrypto_x86_ctr_incbe_z3_{me}:
  .long 0, 0, 0, 0x0c000000, 0, 0, 0, 0x0d000000, 0, 0, 0, 0x0e000000, 0, 0, 0, 0x0f000000
  .popsection
.endm

// The 64-byte constants that the AES-GCM-SIV CTR kernel reads.
.macro GCMSIV_CONSTANTS_{me}
  .if {elf}
  .pushsection .rodata.cst64,"aM",@progbits,64
  .else
  .pushsection .rdata,"dr"
  .endif
.p2align 6
.Lrscrypto_x86_gcmsiv_ctr_inc_z0_{me}:
  .long 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0
.Lrscrypto_x86_gcmsiv_ctr_inc_z1_{me}:
  .long 4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7, 0, 0, 0
.Lrscrypto_x86_gcmsiv_ctr_inc_z2_{me}:
  .long 8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 0, 11, 0, 0, 0
.Lrscrypto_x86_gcmsiv_ctr_inc_z3_{me}:
  .long 12, 0, 0, 0, 13, 0, 0, 0, 14, 0, 0, 0, 15, 0, 0, 0
  .popsection
.endm
