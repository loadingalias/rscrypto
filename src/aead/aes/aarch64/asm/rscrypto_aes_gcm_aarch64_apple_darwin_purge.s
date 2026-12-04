// Copyright (c) 2026 rscrypto contributors
// SPDX-License-Identifier: Apache-2.0
//
// Each AArch64 AES-GCM naked body ends with these purges. They remove the macros of
// rscrypto_aes_gcm_aarch64_apple_darwin.s from the shared assembler stream, so the next
// body can define them again.

    .purgem LOAD_COUNTER_BASE
    .purgem BUILD_COUNTER8_SCALAR
    .purgem BUILD_COUNTER8_VECTOR
    .purgem BUILD_COUNTER8
    .purgem PREP_NEXT_COUNTER8
    .purgem AES_ROUND8
    .purgem AES_FINAL8
    .purgem AES_FINAL8_RAW
    .purgem AES_ENCRYPT8
    .purgem AES_ENCRYPT8_RAW
    .purgem OPEN_GHASH_ONLY
    .purgem LOAD_OPEN_CT8
    .purgem AES_ENCRYPT8_GHASH_OPEN
    .purgem AES_ENCRYPT8_GHASH_OPEN_REG
    .purgem AES_ENCRYPT8_GHASH_PREV
    .purgem GHASH_ZERO_PRODUCTS
    .purgem AES_ENCRYPT8_GHASH_OPEN_REG_ACCUM_EOR3
    .purgem AES_ENCRYPT8_GHASH_PREV_ACCUM_EOR3
    .purgem AES_ENCRYPT8_GHASH_REG_INIT_EOR3
    .purgem GHASH_FOLD_INTO
    .purgem GHASH_FOLD_INTO_PREMID
    .purgem GHASH_LOAD_PREMID
    .purgem GHASH_LOAD_PREMID_PAIR
    .purgem GHASH_FOLD_INTO_PREMID_LOADED
    .purgem GHASH_FOLD2_INTO_PREMID_LOADED
    .purgem GHASH_FOLD2_SET_PREMID_LOADED
    .purgem GHASH_FOLD
    .purgem GHASH_COMBINE_REDUCE
    .purgem GHASH_REDUCE
    .purgem GHASH_COMBINE_REDUCE_EOR3
    .purgem GHASH_REDUCE_EOR3
    .purgem SEAL_XOR_STORE
    .purgem SEAL_XOR_STORE_TO_PREV
    .purgem SEAL_EOR3_STORE_TO_PREV
    .purgem SEAL_XOR_STORE_TO_PREV_BUILD_NEXT
    .purgem SEAL_EOR3_STORE_TO_PREV_BUILD_NEXT
    .purgem GHASH_PREV_8
    .purgem GHASH_PREV_8_ACCUM_EOR3
    .purgem COPY_CURRENT_TO_PREV
    .purgem OPEN_STORE_REG
    .purgem OPEN_STORE_REG8
    .purgem OPEN_STORE_REG8_EOR3
    .purgem OPEN_STORE_REG8_BUILD_NEXT
    .purgem OPEN_STORE_REG8_EOR3_BUILD_NEXT
    .purgem ADVANCE_GCM_READ128
    .purgem DEFINE_SEAL
    .purgem DEFINE_OPEN
    .purgem DEFINE_SEAL16_EOR3
    .purgem DEFINE_OPEN16_EOR3
