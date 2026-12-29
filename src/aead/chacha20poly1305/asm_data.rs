//! The AArch64 and x86-64 kernels write the tag over the first half of the key.

use core::mem;

use super::KEY_SIZE;
use crate::{backend::nonce_block, traits::ct};

#[repr(C, align(16))]
pub(super) struct OpenData {
  key: [u8; KEY_SIZE],
  counter_and_nonce: [u8; 16],
}

#[repr(C)]
pub(super) struct SealData<'a> {
  input: OpenData,
  extra_ciphertext: *const u8,
  extra_ciphertext_len: usize,
  borrow: core::marker::PhantomData<&'a [u8]>,
}

const _: () = {
  assert!(mem::size_of::<OpenData>() == 48);
  assert!(mem::align_of::<OpenData>() == 16);
  assert!(mem::offset_of!(OpenData, counter_and_nonce) == 32);
  assert!(mem::size_of::<SealData<'_>>() == 64);
  assert!(mem::align_of::<SealData<'_>>() == 16);
  assert!(mem::offset_of!(SealData<'_>, extra_ciphertext) == 48);
  assert!(mem::offset_of!(SealData<'_>, extra_ciphertext_len) == 56);
};

impl OpenData {
  #[inline(always)]
  pub(super) fn new(key: &[u8; KEY_SIZE], nonce: &[u8; 12]) -> Self {
    Self {
      key: *key,
      counter_and_nonce: (nonce_block(nonce, 0) << 32).to_le_bytes(),
    }
  }

  /// After open, clear both the remaining key and the computed tag, including on rejection.
  #[inline(always)]
  pub(super) fn finish(&mut self) -> [u8; 16] {
    let tag = *self.key.first_chunk().expect("the tag fits the key");
    ct::zeroize(&mut self.key);
    tag
  }
}

impl<'a> SealData<'a> {
  #[inline(always)]
  pub(super) fn new(key: &[u8; KEY_SIZE], nonce: &[u8; 12], extra: &'a [u8]) -> Self {
    Self {
      input: OpenData::new(key, nonce),
      extra_ciphertext: extra.as_ptr(),
      extra_ciphertext_len: extra.len(),
      borrow: core::marker::PhantomData,
    }
  }

  /// After seal, only the second half still contains key bytes.
  #[inline(always)]
  pub(super) fn finish(&mut self) -> [u8; 16] {
    let (tag, rest) = self.input.key.split_first_chunk_mut().expect("the tag fits the key");
    ct::zeroize(rest);
    *tag
  }
}
