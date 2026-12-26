//! x86_64 Linux integrated ChaCha20-Poly1305 seal/open assembly.
//!
//! The embedded assembly is adapted from the generated AWS-LC/BoringSSL x86_64
//! ChaCha20-Poly1305 assembly. This Rust module owns the ABI boundary and
//! keeps runtime feature dispatch in the parent AEAD implementation.

use core::{arch::naked_asm, mem};

use super::KEY_SIZE;
use crate::aead::segments::Span;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct SealDataIn {
  key: [u8; KEY_SIZE],
  counter: u32,
  nonce: [u8; 12],
  extra_ciphertext: *const u8,
  extra_ciphertext_len: usize,
}

#[repr(C)]
union SealData {
  input: SealDataIn,
  out: TagOut,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct OpenDataIn {
  key: [u8; KEY_SIZE],
  counter: u32,
  nonce: [u8; 12],
}

#[repr(C)]
union OpenData {
  input: OpenDataIn,
  out: TagOut,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct TagOut {
  tag: [u8; 16],
}

const _: () = assert!(mem::size_of::<OpenData>() == 48);
const _: () = assert!(mem::align_of::<OpenData>() == 16);
const _: () = assert!(mem::size_of::<SealData>() == 64);
const _: () = assert!(mem::align_of::<SealData>() == 16);

/// Poly1305 AAD absorption shared by the seal and open bodies.
///
/// The bodies call it with `call`; it is not a C ABI function. It absorbs `r8` bytes at `rcx` into a new
/// accumulator `r10:r11:r12`, with the clamped `r` at `0(%rbp)`.
///
/// # Safety
///
/// Only the seal and open bodies call it. Rust code must not call it.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_chacha20_poly1305_poly_hash_ad_internal_x86_64() {
  naked_asm!(
    include_str!("asm/rscrypto_chacha20_poly1305_poly_hash_ad_x86_64_linux.s"),
    me = sym rscrypto_chacha20_poly1305_poly_hash_ad_internal_x86_64,
    options(att_syntax)
  );
}

/// Open body shared by the open entries.
///
/// An entry keeps the C arguments and sets `rax` to the input span list, or to zero for contiguous input.
///
/// # Safety
///
/// Only the open entries jump to it. Rust code must not call it.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_chacha20_poly1305_open_body_x86_64() {
  naked_asm!(
    include_str!("asm/rscrypto_chacha20_poly1305_open_x86_64_linux.s"),
    me = sym rscrypto_chacha20_poly1305_open_body_x86_64,
    hash = sym rscrypto_chacha20_poly1305_poly_hash_ad_internal_x86_64,
    options(att_syntax)
  );
}

/// Open the in-place ciphertext of the ordered spans and write the computed tag over `data`.
///
/// # Safety
///
/// The CPU must support AVX2 and BMI2. `out_spans` and `in_spans` must be the same list of nonempty, writable spans
/// that total `len` bytes, and `len` must be above 320. `aad` must be valid for `aad_len` bytes. `data` must point
/// to an aligned `OpenData` input. The message must fit ChaCha20's 2³²-block limit.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_chacha20_poly1305_open_scatter_x86_64(
  out_spans: *const Span,
  in_spans: *const Span,
  len: usize,
  aad: *const u8,
  aad_len: usize,
  data: *mut OpenData,
) {
  naked_asm!(
    "movq %rsi,%rax",
    "jmp {body}",
    body = sym rscrypto_chacha20_poly1305_open_body_x86_64,
    options(att_syntax)
  );
}

/// Open `plaintext_len` bytes into `out_plaintext` and write the computed tag over `data`.
///
/// # Safety
///
/// The CPU must support AVX2 and BMI2. `ciphertext` and `out_plaintext` must be valid for `plaintext_len` bytes;
/// they can be equal. `aad` must be valid for `aad_len` bytes. `data` must point to an aligned `OpenData` input.
/// The message must be nonempty and fit ChaCha20's 2³²-block limit.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_chacha20_poly1305_open_x86_64(
  out_plaintext: *mut u8,
  ciphertext: *const u8,
  plaintext_len: usize,
  aad: *const u8,
  aad_len: usize,
  data: *mut OpenData,
) {
  naked_asm!(
    "xorl %eax,%eax",
    "jmp {body}",
    body = sym rscrypto_chacha20_poly1305_open_body_x86_64,
    options(att_syntax)
  );
}

/// Seal `plaintext_len` bytes into `out_ciphertext` and write the tag over `data`.
///
/// # Safety
///
/// The CPU must support AVX2 and BMI2. `plaintext` and `out_ciphertext` must be valid for `plaintext_len` bytes;
/// they can be equal. `aad` must be valid for `aad_len` bytes. `data` must point to an aligned `SealData` input whose
/// extra ciphertext is valid. The message must be nonempty and fit ChaCha20's 2³²-block limit.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_chacha20_poly1305_seal_x86_64(
  out_ciphertext: *mut u8,
  plaintext: *const u8,
  plaintext_len: usize,
  aad: *const u8,
  aad_len: usize,
  data: *mut SealData,
) {
  naked_asm!(
    include_str!("asm/rscrypto_chacha20_poly1305_seal_x86_64_linux.s"),
    me = sym rscrypto_chacha20_poly1305_seal_x86_64,
    hash = sym rscrypto_chacha20_poly1305_poly_hash_ad_internal_x86_64,
    options(att_syntax)
  );
}

/// Seal one nonempty buffer with the integrated x86-64 assembly kernel.
///
/// # Safety
///
/// The caller must ensure that AVX2 and BMI2 are available and that `buffer` is nonempty and within ChaCha20's
/// 2³²-block limit.
#[inline]
pub(super) unsafe fn seal_in_place(key: &[u8; KEY_SIZE], nonce: &[u8; 12], aad: &[u8], buffer: &mut [u8]) -> [u8; 16] {
  debug_assert!(!buffer.is_empty());

  let extra_ciphertext = [0u8; 16];
  let mut data = SealData {
    input: SealDataIn {
      key: *key,
      counter: 0,
      nonce: *nonce,
      extra_ciphertext: extra_ciphertext.as_ptr(),
      extra_ciphertext_len: 0,
    },
  };

  // SAFETY: integrated x86_64 Linux seal call because:
  // 1. The caller gates this function on AVX2 and BMI2 before crossing the assembly ABI boundary.
  // 2. `buffer.as_ptr()` and `buffer.as_mut_ptr()` are valid for `buffer.len()` bytes and may alias;
  //    the assembly routine supports in-place seal, matching the AWS-LC ABI.
  // 3. `aad.as_ptr()` is valid for `aad.len()` bytes, including the conventional dangling pointer for
  //    empty slices because the length is zero.
  // 4. `extra_ciphertext` points at 16 initialized bytes and `extra_ciphertext_len` is zero, matching
  //    the AWS-LC seal ABI for callers without extra trailing ciphertext.
  // 5. `data` is 16-byte aligned and matches the assembly input/output union layout; `from_mut` preserves that
  //    allocation's provenance and exclusive writability for the call, which initializes all 16 tag bytes before
  //    the union output is read.
  // 6. The tag replaces the first 16 copied key bytes; the second half remains initialized key material and is
  //    cleared before the stack allocation expires.
  unsafe {
    rscrypto_chacha20_poly1305_seal_x86_64(
      buffer.as_mut_ptr(),
      buffer.as_ptr(),
      buffer.len(),
      aad.as_ptr(),
      aad.len(),
      core::ptr::from_mut(&mut data),
    );
    crate::traits::ct::zeroize(&mut data.input.key[16..]);
    data.out.tag
  }
}

/// Seal a nonempty plaintext span into separate output, then authenticate
/// `extra_ciphertext` as the message bytes that follow it.
///
/// The kernel reads `plaintext` directly and writes only `out`. Returns the tag
/// and the initialized ciphertext covering `out`.
///
/// # Safety
///
/// The caller must ensure that AVX2 and BMI2 are available, that `plaintext` is nonempty, and that the complete
/// message, including `extra_ciphertext`, is within ChaCha20's 2³²-block limit. `extra_ciphertext` must already be
/// the ChaCha20 ciphertext of the message bytes at offset `plaintext.len()` under the same key and nonce.
#[cfg(all(not(debug_assertions), not(feature = "portable-only")))]
#[inline]
pub(super) unsafe fn seal_with_extra<'out>(
  key: &[u8; KEY_SIZE],
  nonce: &[u8; 12],
  aad: &[u8],
  plaintext: &[u8],
  out: &'out mut [mem::MaybeUninit<u8>],
  extra_ciphertext: &[u8],
) -> ([u8; 16], &'out mut [u8]) {
  assert_eq!(plaintext.len(), out.len());

  let mut data = SealData {
    input: SealDataIn {
      key: *key,
      counter: 0,
      nonce: *nonce,
      extra_ciphertext: extra_ciphertext.as_ptr(),
      extra_ciphertext_len: extra_ciphertext.len(),
    },
  };

  // SAFETY: integrated x86_64 Linux seal call because:
  // 1. The caller gates this function on AVX2 and BMI2 before crossing the assembly ABI boundary.
  // 2. `plaintext` is valid for reads of `plaintext.len()` bytes. `out` is an exclusive borrow of the same length, so
  //    it cannot overlap the shared plaintext or extra-ciphertext borrows. The AWS-LC seal ABI accepts separate
  //    input and output; the kernel writes each ciphertext byte before reading it back for Poly1305.
  // 3. `aad` is valid for `aad.len()` bytes, including the conventional dangling pointer for an empty slice.
  // 4. `extra_ciphertext` is initialized for its length. The kernel only reads it, after the main ciphertext, and
  //    advances only the copied pointer and length inside `data`. A zero length is never dereferenced.
  // 5. `data` is 16-byte aligned and matches the assembly input/output union layout; `from_mut` preserves that
  //    allocation's provenance and exclusive writability for the call, which initializes all 16 tag bytes before
  //    the union output is read.
  // 6. The tag replaces the first 16 copied key bytes; the second half remains initialized key material and is
  //    cleared before the stack allocation expires.
  unsafe {
    rscrypto_chacha20_poly1305_seal_x86_64(
      out.as_mut_ptr().cast::<u8>(),
      plaintext.as_ptr(),
      plaintext.len(),
      aad.as_ptr(),
      aad.len(),
      core::ptr::from_mut(&mut data),
    );
    crate::traits::ct::zeroize(&mut data.input.key[16..]);
  }
  // SAFETY: the completed seal call wrote all `out.len()` ciphertext bytes, so
  // the exclusive output borrow is initialized for exactly its original range.
  let ciphertext = unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len()) };
  // SAFETY: the seal call initialized the tag variant of this union.
  (unsafe { data.out.tag }, ciphertext)
}

/// Open one nonempty buffer with the integrated x86-64 assembly kernel.
///
/// # Safety
///
/// The caller must ensure that AVX2 and BMI2 are available and that `buffer` is nonempty and within ChaCha20's
/// 2³²-block limit.
#[inline]
pub(super) unsafe fn open_in_place(key: &[u8; KEY_SIZE], nonce: &[u8; 12], aad: &[u8], buffer: &mut [u8]) -> [u8; 16] {
  debug_assert!(!buffer.is_empty());

  let mut data = OpenData {
    input: OpenDataIn {
      key: *key,
      counter: 0,
      nonce: *nonce,
    },
  };

  // SAFETY: integrated x86_64 Linux open call because:
  // 1. The caller gates this function on AVX2 and BMI2 before crossing the assembly ABI boundary.
  // 2. `buffer.as_ptr()` and `buffer.as_mut_ptr()` are valid for `buffer.len()` bytes and may alias;
  //    the assembly routine supports in-place open, matching the AWS-LC ABI.
  // 3. `aad.as_ptr()` is valid for `aad.len()` bytes, including the conventional dangling pointer for
  //    empty slices because the length is zero.
  // 4. `data` is 16-byte aligned and matches the assembly input/output union layout; `from_mut` preserves that
  //    allocation's provenance and exclusive writability for the call, which initializes all 16 tag bytes before
  //    the union output is read.
  // 5. The tag replaces the first 16 copied key bytes; the second half remains initialized key material and is
  //    cleared before the stack allocation expires.
  unsafe {
    rscrypto_chacha20_poly1305_open_x86_64(
      buffer.as_mut_ptr(),
      buffer.as_ptr(),
      buffer.len(),
      aad.as_ptr(),
      aad.len(),
      core::ptr::from_mut(&mut data),
    );
    let tag = data.out.tag;
    // The key half and the computed tag, which is the valid tag of a rejected message.
    crate::traits::ct::zeroize(&mut data.input.key);
    tag
  }
}

/// Open the ciphertext of `spans` in place, in order, and return the computed
/// tag. The caller compares it, and on a mismatch clears every span.
///
/// # Safety
///
/// The caller must ensure that AVX2 and BMI2 are available and that the spans
/// hold more than 320 bytes within ChaCha20's 2³²-block limit.
pub(super) unsafe fn open_scatter(key: &[u8; KEY_SIZE], nonce: &[u8; 12], aad: &[u8], spans: &[Span]) -> [u8; 16] {
  let len = spans.iter().fold(0usize, |len, span| len.strict_add(span.len()));
  assert!(len > 320);
  let mut data = OpenData {
    input: OpenDataIn {
      key: *key,
      counter: 0,
      nonce: *nonce,
    },
  };
  // SAFETY: integrated x86_64 Linux span open because:
  // 1. The caller establishes AVX2 and BMI2, and the length exceeds the short
  //    paths, which the span regions do not cover.
  // 2. Each repr(C) span holds the pointer and length of a nonempty segment
  //    borrowed exclusively for this call; the spans do not overlap, and their
  //    checked total is `len`. Each region runs on the span that holds it or on
  //    the frame stage, which the assembly scatters back and clears.
  // 3. `aad` is valid for `aad.len()` bytes; `data` has the aligned union
  //    layout of `open_in_place`, and the assembly writes all 16 tag bytes.
  // 4. The tag overwrites the first half of the copied key; the second half
  //    is cleared before the stack slot expires.
  unsafe {
    rscrypto_chacha20_poly1305_open_scatter_x86_64(
      spans.as_ptr(),
      spans.as_ptr(),
      len,
      aad.as_ptr(),
      aad.len(),
      core::ptr::from_mut(&mut data),
    );
    let tag = data.out.tag;
    // The key half and the computed tag, which is the valid tag of a rejected message.
    crate::traits::ct::zeroize(&mut data.input.key);
    tag
  }
}
