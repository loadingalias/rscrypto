// Copyright (c) 2026 rscrypto contributors
// SPDX-License-Identifier: Apache-2.0
//
// Each AArch64 AES-GCM naked body ends with these purges. They remove the macros of
// rscrypto_aes_gcm_aarch64_apple_darwin.s from the shared assembler stream, so the next
// body can define them again.

    .purgem LOAD_COUNTER_BASE_{me}
    .purgem BUILD_COUNTER8_SCALAR_{me}
    .purgem BUILD_COUNTER8_VECTOR_{me}
    .purgem BUILD_COUNTER8_{me}
    .purgem PREP_NEXT_COUNTER8_{me}
    .purgem AES_ROUND8_{me}
    .purgem AES_FINAL8_{me}
    .purgem AES_FINAL8_RAW_{me}
    .purgem AES_ENCRYPT8_{me}
    .purgem AES_ENCRYPT8_RAW_{me}
    .purgem OPEN_GHASH_ONLY_{me}
    .purgem LOAD_OPEN_CT8_{me}
    .purgem AES_ENCRYPT8_GHASH_OPEN_{me}
    .purgem AES_ENCRYPT8_GHASH_OPEN_REG_{me}
    .purgem AES_ENCRYPT8_GHASH_PREV_{me}
    .purgem GHASH_ZERO_PRODUCTS_{me}
    .purgem AES_ENCRYPT8_GHASH_OPEN_REG_ACCUM_EOR3_{me}
    .purgem AES_ENCRYPT8_GHASH_PREV_ACCUM_EOR3_{me}
    .purgem AES_ENCRYPT8_GHASH_REG_INIT_EOR3_{me}
    .purgem GHASH_FOLD_INTO_{me}
    .purgem GHASH_FOLD_INTO_PREMID_{me}
    .purgem GHASH_LOAD_PREMID_{me}
    .purgem GHASH_LOAD_PREMID_PAIR_{me}
    .purgem GHASH_FOLD_INTO_PREMID_LOADED_{me}
    .purgem GHASH_FOLD2_INTO_PREMID_LOADED_{me}
    .purgem GHASH_FOLD2_SET_PREMID_LOADED_{me}
    .purgem GHASH_FOLD_{me}
    .purgem GHASH_COMBINE_REDUCE_{me}
    .purgem GHASH_REDUCE_{me}
    .purgem GHASH_COMBINE_REDUCE_EOR3_{me}
    .purgem GHASH_REDUCE_EOR3_{me}
    .purgem SEAL_XOR_STORE_{me}
    .purgem SEAL_XOR_STORE_TO_PREV_{me}
    .purgem SEAL_EOR3_STORE_TO_PREV_{me}
    .purgem SEAL_XOR_STORE_TO_PREV_BUILD_NEXT_{me}
    .purgem SEAL_EOR3_STORE_TO_PREV_BUILD_NEXT_{me}
    .purgem GHASH_PREV_8_{me}
    .purgem GHASH_PREV_8_ACCUM_EOR3_{me}
    .purgem COPY_CURRENT_TO_PREV_{me}
    .purgem OPEN_STORE_REG_{me}
    .purgem OPEN_STORE_REG8_{me}
    .purgem OPEN_STORE_REG8_EOR3_{me}
    .purgem OPEN_STORE_REG8_BUILD_NEXT_{me}
    .purgem OPEN_STORE_REG8_EOR3_BUILD_NEXT_{me}
    .purgem ADVANCE_GCM_READ128_{me}
    .purgem DEFINE_SEAL_{me}
    .purgem DEFINE_OPEN_{me}
    .purgem DEFINE_SEAL16_EOR3_{me}
    .purgem DEFINE_OPEN16_EOR3_{me}
