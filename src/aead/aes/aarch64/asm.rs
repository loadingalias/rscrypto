//! AArch64 rscrypto-owned AES-GCM assembly kernels.
//!
//! The 16-block ABI borrows 16 raw powers, 16 contiguous 64-bit middle halves,
//! and eight pairs of low/high vectors. The middle pointer is a read-only suffix
//! of the 24-word pair allocation. The kernels load at most 256 raw bytes,
//! 128 middle bytes, and 256 low/high bytes; these ARM targets are little-endian.

use core::arch::naked_asm;

/// Expands to the body of kernel `$me`: the shared macro file, one kernel macro call, and the
/// purges that remove the shared macros from the assembler stream before the next body.
/// `$me` gives the body's macro names a stem that is unique to each crate instance.
macro_rules! kernel_body {
  ($me:ident, $call:literal) => {
    naked_asm!(
      include_str!("asm/rscrypto_aes_gcm_aarch64_apple_darwin.s"),
      $call,
      include_str!("asm/rscrypto_aes_gcm_aarch64_apple_darwin_purge.s"),
      me = sym $me,
    )
  };
}

#[repr(C)]
pub(super) struct AesGcmAarch64State {
  acc_lo: u64,
  acc_hi: u64,
  pub(super) ctr: u32,
  _pad: u32,
  pub(super) processed: usize,
  input: *const u8,
  input_spans: *const *const u8,
}

const _: () = {
  assert!(core::mem::offset_of!(AesGcmAarch64State, acc_lo) == 0);
  assert!(core::mem::offset_of!(AesGcmAarch64State, ctr) == 16);
  assert!(core::mem::offset_of!(AesGcmAarch64State, processed) == 24);
  assert!(core::mem::offset_of!(AesGcmAarch64State, input) == 32);
  assert!(core::mem::offset_of!(AesGcmAarch64State, input_spans) == 40);
};

impl AesGcmAarch64State {
  #[inline]
  pub(super) fn new(acc: u128, ctr: u32, input: *const u8) -> Self {
    Self {
      acc_lo: u64::try_from(acc & u128::from(u64::MAX)).expect("masked accumulator half fits u64"),
      acc_hi: u64::try_from(acc >> 64).expect("shifted accumulator half fits u64"),
      ctr,
      _pad: 0,
      processed: 0,
      input,
      input_spans: core::ptr::null(),
    }
  }

  #[inline]
  pub(super) fn new_gather(acc: u128, ctr: u32, input: *const u8, input_spans: *const *const u8) -> Self {
    let mut state = Self::new(acc, ctr, input);
    state.input_spans = input_spans;
    state
  }

  #[inline]
  pub(super) fn acc(&self) -> u128 {
    (self.acc_lo as u128) | ((self.acc_hi as u128) << 64)
  }
}

impl Drop for AesGcmAarch64State {
  fn drop(&mut self) {
    crate::traits::ct::zeroize_words_no_fence(core::slice::from_mut(&mut self.acc_lo));
    crate::traits::ct::zeroize_words(core::slice::from_mut(&mut self.acc_hi));
  }
}

/// Defines one eight-block AES-GCM seal or open kernel over whole 128-byte batches.
macro_rules! gcm8_kernel {
  ($name:ident, $call:literal) => {
    /// # Safety
    /// The CPU must support AES and PMULL. `round_keys` holds the key size's AES-CE schedule,
    /// `iv_prefix` 12 readable bytes, and `h_powers_rev_8` eight reversed GHASH powers. `data` is
    /// writable for `len` bytes. `state` is a valid exclusive state whose input cursor reads
    /// `len` bytes that are equal to or disjoint from `data`.
    #[unsafe(naked)]
    pub(super) unsafe extern "C" fn $name(
      round_keys: *const u8,
      iv_prefix: *const u8,
      data: *mut u8,
      len: usize,
      h_powers_rev_8: *const u128,
      state: *mut AesGcmAarch64State,
    ) {
      kernel_body!($name, $call)
    }
  };
}

/// Defines one 16-block AES-GCM seal or open kernel over whole 128-byte batches.
macro_rules! gcm16_kernel {
  ($name:ident, $call:literal) => {
    /// # Safety
    /// The CPU must support AES, PMULL, and SHA3 (EOR3). `round_keys` holds the key size's AES-CE
    /// schedule and `iv_prefix` 12 readable bytes. The three H-power pointers hold the tables
    /// that the module documentation sizes. `data` is writable for `len` bytes. `state` is a
    /// valid exclusive state whose input cursor reads `len` bytes that are equal to or disjoint
    /// from `data`.
    #[unsafe(naked)]
    pub(super) unsafe extern "C" fn $name(
      round_keys: *const u8,
      iv_prefix: *const u8,
      data: *mut u8,
      len: usize,
      h_powers_rev_16: *const u128,
      h_powers_rev_16_mid: *const u64,
      h_powers_rev_16_pair: *const u128,
      state: *mut AesGcmAarch64State,
    ) {
      kernel_body!($name, $call)
    }
  };
}

gcm8_kernel!(rscrypto_aes128_gcm_seal_8x_aarch64, "DEFINE_SEAL_{me} 10");
gcm8_kernel!(rscrypto_aes128_gcm_open_8x_aarch64, "DEFINE_OPEN_{me} 10");
gcm8_kernel!(rscrypto_aes256_gcm_seal_8x_aarch64, "DEFINE_SEAL_{me} 14");
gcm8_kernel!(rscrypto_aes256_gcm_open_8x_aarch64, "DEFINE_OPEN_{me} 14");
gcm16_kernel!(rscrypto_aes128_gcm_seal_16x_eor3_aarch64, "DEFINE_SEAL16_EOR3_{me} 10");
gcm16_kernel!(rscrypto_aes128_gcm_open_16x_eor3_aarch64, "DEFINE_OPEN16_EOR3_{me} 10");
gcm16_kernel!(rscrypto_aes256_gcm_seal_16x_eor3_aarch64, "DEFINE_SEAL16_EOR3_{me} 14");
gcm16_kernel!(rscrypto_aes256_gcm_open_16x_eor3_aarch64, "DEFINE_OPEN16_EOR3_{me} 14");
