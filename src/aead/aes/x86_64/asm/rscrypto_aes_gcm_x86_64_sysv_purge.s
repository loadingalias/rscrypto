// Copyright (c) 2026 rscrypto contributors
// SPDX-License-Identifier: Apache-2.0
//
// Each x86-64 AES-GCM naked body ends with these purges. They remove the macros of
// rscrypto_aes_gcm_x86_64_sysv.s from the shared assembler stream, so the next body
// can define them again.

.purgem GCM_COUNTERS_16_SLOW_{me}
.purgem GCM_COUNTERS_16_{me}
.purgem GCMSIV_COUNTERS_16_{me}
.purgem AES_ROUND_{me}
.purgem AES_START_{me}
.purgem AES_LAST_{me}
.purgem AES_ENCRYPT_16_{me}
.purgem GHASH_FOLD_{me}
.purgem GHASH_FOLD_MID_{me}
.purgem GHASH_FOLD_MID_MEM_{me}
.purgem GHASH_PREP_{me}
.purgem GHASH_REDUCE_ASSEMBLE_{me}
.purgem GHASH_REDUCE_COLLAPSE_{me}
.purgem GHASH_REDUCE_FOLD_LO_{me}
.purgem GHASH_REDUCE_RIGHT_{me}
.purgem GHASH_REDUCE_LEFT2_{me}
.purgem GHASH_REDUCE_STORE_{me}
.purgem GHASH_REDUCE_{me}
.purgem GHASH16_REG_{me}
.purgem GHASH16_REG_H_{me}
.purgem GHASH16_{me}
.purgem GHASH32_PREP_{me}
.purgem GHASH32_PREP_CONT_{me}
.purgem GHASH32_REG_{me}
.purgem GHASH32_REG_MID_{me}
.purgem GHASH32_REG_MID_CONT_{me}
.purgem GHASH32_PRECOMPUTE_MID_{me}
.purgem GHASH32_PRECOMPUTE_MID_H64_{me}
.purgem GHASH32_PRECOMPUTE_MID_MEM_{me}
.purgem GCM_LOAD_H64_FIRST_{me}
.purgem GCM_LOAD_H64_SECOND_{me}
.purgem GCM_LOAD_H128_LAST_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH32_LOW_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH32_HIGH_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH64_FIRST_LOW_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH64_FIRST_HIGH_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH32_LOW_CONT_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_INIT_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH32_MEM_LOW_CONT_{me}
.purgem AES_ENCRYPT_16_WITH_GHASH32_MEM_HIGH_{me}
.purgem GCM_CLEAR_SCRATCH_{me}
.purgem GCM_ADVANCE_READ256_{me}
.purgem AES_GCM_STORE_Z_{me}
.purgem AES_GCM_STORE_Z_LOADED_{me}
.purgem AES_GCM_16X_FUNC_{me}
.purgem AES_GCM_64X_FUNC_{me}
.purgem AES_GCM_128X_FUNC_{me}
.purgem AES_GCMSIV_CTR_16X_FUNC_{me}
.purgem GCM_CONSTANTS_{me}
.purgem GCMSIV_CONSTANTS_{me}
