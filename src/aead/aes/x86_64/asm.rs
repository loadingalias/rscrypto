//! System V x86-64 rscrypto-owned AES-GCM assembly kernels.
//!
//! Linux and Windows call them through `extern "sysv64"`, so one body serves both.

use core::arch::naked_asm;

/// `1` when the System V body assembles as ELF, which puts its constants in a mergeable
/// section; `0` puts them in the Windows COFF `.rdata` section.
const ELF: u8 = cfg!(not(target_os = "windows")) as u8;

/// Expands to the body of kernel `$me`: the shared macro file, one kernel macro call, and the
/// purges that remove the shared macros from the assembler stream before the next body.
/// `$me` gives the body's macros, labels, and constants a stem that is unique to each crate
/// instance.
macro_rules! kernel_body {
  ($me:ident, $call:literal) => {
    naked_asm!(
      include_str!("asm/rscrypto_aes_gcm_x86_64_sysv.s"),
      $call,
      include_str!("asm/rscrypto_aes_gcm_x86_64_sysv_purge.s"),
      elf = const ELF,
      me = sym $me,
    )
  };
}

#[repr(C)]
#[cfg(feature = "aes-gcm")]
pub(super) struct AesGcmX86State {
  acc_lo: u64,
  acc_hi: u64,
  pub(super) ctr: u32,
  _pad: u32,
  pub(super) processed: usize,
  // Read pointer can alias the output for the existing in-place caller.
  input: *const u8,
  input_spans: *const *const u8,
}

#[cfg(feature = "aes-gcm")]
const _: () = {
  assert!(core::mem::offset_of!(AesGcmX86State, acc_lo) == 0);
  assert!(core::mem::offset_of!(AesGcmX86State, ctr) == 16);
  assert!(core::mem::offset_of!(AesGcmX86State, processed) == 24);
  assert!(core::mem::offset_of!(AesGcmX86State, input) == 32);
  assert!(core::mem::offset_of!(AesGcmX86State, input_spans) == 40);
};

#[cfg(feature = "aes-gcm")]
impl Drop for AesGcmX86State {
  fn drop(&mut self) {
    crate::traits::ct::zeroize_words_no_fence(core::slice::from_mut(&mut self.acc_lo));
    crate::traits::ct::zeroize_words(core::slice::from_mut(&mut self.acc_hi));
  }
}

#[cfg(feature = "aes-gcm")]
impl AesGcmX86State {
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

/// Defines one AES-GCM seal or open kernel over whole 256-byte batches.
macro_rules! gcm_kernel {
  ($name:ident, $h_powers:ident, $call:literal) => {
    /// # Safety
    /// The CPU must support AVX-512F/VL/BW/DQ, VAES, and VPCLMULQDQ. `round_keys` holds the key
    /// size's AES-NI schedule and `initial_counter` 16 readable bytes. The H-power argument holds
    /// as many reversed GHASH powers as its name states. `data` is writable for `len` bytes.
    /// `state` is a valid exclusive state whose input cursor reads `len` bytes that are equal to
    /// or disjoint from `data`. The message's block counters fit in 32 bits.
    #[cfg(feature = "aes-gcm")]
    #[unsafe(naked)]
    pub(super) unsafe extern "sysv64" fn $name(
      round_keys: *const u8,
      initial_counter: *const u8,
      data: *mut u8,
      len: usize,
      $h_powers: *const u128,
      state: *mut AesGcmX86State,
    ) {
      kernel_body!($name, $call)
    }
  };
}

/// Defines one AES-GCM-SIV CTR kernel over whole 256-byte batches.
macro_rules! gcmsiv_kernel {
  ($name:ident, $call:literal) => {
    /// # Safety
    /// The CPU must support AVX-512F and VAES. `round_keys` holds the key size's AES-NI schedule
    /// and `initial_counter` 16 readable bytes. `data` is readable and writable for `len` bytes.
    /// The kernel XORs the keystream into each whole 256-byte batch and returns the bytes that
    /// it processed.
    #[cfg(feature = "aes-gcm-siv")]
    #[unsafe(naked)]
    pub(super) unsafe extern "sysv64" fn $name(
      round_keys: *const u8,
      initial_counter: *const u8,
      data: *mut u8,
      len: usize,
    ) -> usize {
      kernel_body!($name, $call)
    }
  };
}

gcm_kernel!(
  rscrypto_aes128_gcm_seal_16x_vaes512_x86_64_sysv,
  h_powers_rev_32,
  "AES_GCM_16X_FUNC_{me} {me}, 0, 0"
);
gcm_kernel!(
  rscrypto_aes128_gcm_open_16x_vaes512_x86_64_sysv,
  h_powers_rev_32,
  "AES_GCM_16X_FUNC_{me} {me}, 0, 1"
);
gcm_kernel!(
  rscrypto_aes128_gcm_seal_64x_vaes512_x86_64_sysv,
  h_powers_rev_64,
  "AES_GCM_64X_FUNC_{me} {me}, 0, 0"
);
gcm_kernel!(
  rscrypto_aes128_gcm_open_64x_vaes512_x86_64_sysv,
  h_powers_rev_64,
  "AES_GCM_64X_FUNC_{me} {me}, 0, 1"
);
gcm_kernel!(
  rscrypto_aes128_gcm_seal_128x_vaes512_x86_64_sysv,
  h_powers_rev_128,
  "AES_GCM_128X_FUNC_{me} {me}, 0, 0"
);
gcm_kernel!(
  rscrypto_aes128_gcm_open_128x_vaes512_x86_64_sysv,
  h_powers_rev_128,
  "AES_GCM_128X_FUNC_{me} {me}, 0, 1"
);
gcm_kernel!(
  rscrypto_aes256_gcm_seal_16x_vaes512_x86_64_sysv,
  h_powers_rev_32,
  "AES_GCM_16X_FUNC_{me} {me}, 1, 0"
);
gcm_kernel!(
  rscrypto_aes256_gcm_open_16x_vaes512_x86_64_sysv,
  h_powers_rev_32,
  "AES_GCM_16X_FUNC_{me} {me}, 1, 1"
);
gcm_kernel!(
  rscrypto_aes256_gcm_seal_64x_vaes512_x86_64_sysv,
  h_powers_rev_64,
  "AES_GCM_64X_FUNC_{me} {me}, 1, 0"
);
gcm_kernel!(
  rscrypto_aes256_gcm_open_64x_vaes512_x86_64_sysv,
  h_powers_rev_64,
  "AES_GCM_64X_FUNC_{me} {me}, 1, 1"
);
gcm_kernel!(
  rscrypto_aes256_gcm_seal_128x_vaes512_x86_64_sysv,
  h_powers_rev_128,
  "AES_GCM_128X_FUNC_{me} {me}, 1, 0"
);
gcm_kernel!(
  rscrypto_aes256_gcm_open_128x_vaes512_x86_64_sysv,
  h_powers_rev_128,
  "AES_GCM_128X_FUNC_{me} {me}, 1, 1"
);
gcmsiv_kernel!(
  rscrypto_aes128_gcmsiv_ctr_16x_vaes512_x86_64_sysv,
  "AES_GCMSIV_CTR_16X_FUNC_{me} {me}, 0"
);
gcmsiv_kernel!(
  rscrypto_aes256_gcmsiv_ctr_16x_vaes512_x86_64_sysv,
  "AES_GCMSIV_CTR_16X_FUNC_{me} {me}, 1"
);
