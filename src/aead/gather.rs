//! Seal one message from ordered plaintext slices.
//!
//! Short slices are copied into the output, and the cipher's in-place kernels seal them there. A long
//! slice goes straight to the kernel. Slice lengths and boundaries are public and select only the
//! control flow. [`Output`] clears every slot on each exit that returns no ciphertext.
//!
//! A driver returns `None` when the slices do not fill the output exactly, or when a kernel did not
//! run. In a `Result`, the error shares a byte with the tag. The compiler then moves the tag in
//! overlapping parts, and each reload waits for all earlier stores.

use core::mem::{ManuallyDrop, MaybeUninit};

/// The exclusive output of one seal, whose first `written` slots are initialized.
struct Output<'a> {
  storage: &'a mut [MaybeUninit<u8>],
  written: usize,
}

impl<'a> Output<'a> {
  fn new(storage: &'a mut [MaybeUninit<u8>]) -> Self {
    Self { storage, written: 0 }
  }

  /// Append a copy of `plaintext`, which must fit.
  // The drivers are generic, so another crate compiles them. Without the hint, it calls this function for each slice.
  #[inline]
  fn copy(&mut self, plaintext: &[u8]) -> Option<()> {
    self.storage[self.written..]
      .get_mut(..plaintext.len())?
      .write_copy_of_slice(plaintext);
    self.written = self.written.strict_add(plaintext.len());
    Some(())
  }

  /// The complete output, once the slices filled it exactly.
  fn filled(&mut self) -> Option<&mut [u8]> {
    // SAFETY: the first `written` slots are initialized, and these are all slots.
    (self.written == self.storage.len()).then(|| unsafe { self.storage.assume_init_mut() })
  }

  /// Hand the complete output to the caller.
  fn finish(mut self) -> Option<&'a mut [u8]> {
    self.filled()?;
    // SAFETY: `filled` checked that every slot is initialized.
    Some(unsafe { self.release().assume_init_mut() })
  }

  /// End the guard without its drop. The drop of an emptied guard stores zero bytes at a dangling
  /// address, and an AVX-512 `memset` spends more than 200 cycles on that.
  fn release(self) -> &'a mut [MaybeUninit<u8>] {
    core::mem::take(&mut ManuallyDrop::new(self).storage)
  }
}

impl Drop for Output<'_> {
  fn drop(&mut self) {
    crate::traits::ct::zeroize_uninit(self.storage);
  }
}

/// Copy the `plaintext` slices into `out` and seal them there with the cipher's in-place `seal`.
pub(super) fn seal_copied<'input, 'output, Tag>(
  plaintext: impl IntoIterator<Item = &'input [u8]>,
  out: &'output mut [MaybeUninit<u8>],
  seal: impl FnOnce(&mut [u8]) -> Option<Tag>,
) -> Option<(Tag, &'output mut [u8])> {
  let mut output = Output::new(out);
  plaintext.into_iter().try_for_each(|slice| output.copy(slice))?;
  let tag = seal(output.filled()?)?;
  Some((tag, output.finish()?))
}

/// An additional kernel call costs about as much as a copy of this many batches.
#[cfg(all(
  feature = "aes-gcm",
  any(
    all(
      target_arch = "x86_64",
      target_feature = "sse2",
      any(target_os = "linux", target_os = "windows")
    ),
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
  )
))]
pub(super) const CALL: usize = 16;

/// Seal the `plaintext` slices into `out`: `body` seals whole `BATCH`-byte batches, and `finish`
/// seals the rest in place and returns the tag.
///
/// Slices are copied into `out` and sealed there, except for a run of batches that is long enough
/// to pay for its additional kernel calls. That run goes to `body` from its slice.
///
/// `body` receives an input pointer, an output pointer, and a length in whole batches. The input is
/// readable and the output is writable for that length, and the two are equal or disjoint. It
/// returns the length that it sealed from the start. While a kernel is not ready, that can be less
/// than the whole length, and `finish` receives the difference.
#[cfg(all(
  feature = "aes-gcm",
  any(
    all(
      target_arch = "x86_64",
      target_feature = "sse2",
      any(target_os = "linux", target_os = "windows")
    ),
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
  )
))]
pub(super) fn seal<'input, 'output, const BATCH: usize, S, Tag>(
  plaintext: impl IntoIterator<Item = &'input [u8]>,
  out: &'output mut [MaybeUninit<u8>],
  mut state: S,
  mut body: impl FnMut(&mut S, *const u8, *mut u8, usize) -> usize,
  finish: impl FnOnce(S, &mut [u8]) -> Option<Tag>,
) -> Option<(Tag, &'output mut [u8])> {
  // The shortest run that goes to `body`, in batches.
  const RUN: usize = 2;

  let mut output = Output::new(out);
  // The output holds ciphertext up to `sealed`, then copied plaintext up to `written`.
  let mut sealed = 0usize;
  for mut slice in plaintext {
    // After copied plaintext, a run needs at least one additional call.
    if slice.len() >= BATCH.strict_mul(RUN) && (output.written == sealed || slice.len() >= BATCH.strict_mul(CALL)) {
      let copied = output.written.strict_sub(sealed);
      let (head, tail) = slice.split_at(copied.next_multiple_of(BATCH).strict_sub(copied));
      let run = tail.len().strict_sub(tail.len().strict_rem(BATCH));
      let rest = output
        .storage
        .len()
        .checked_sub(output.written.strict_add(head.len()).strict_add(run))?;
      let calls = usize::from(copied != 0).strict_add(usize::from(rest >= BATCH));
      if run >= BATCH.strict_mul(calls.strict_mul(CALL).max(RUN)) {
        output.copy(head)?;
        slice = tail;
        if copied != 0 {
          let at = output.storage[sealed..].as_mut_ptr().cast::<u8>();
          sealed = sealed.strict_add(body(&mut state, at, at, output.written.strict_sub(sealed)));
        }
        if sealed == output.written {
          let at = output.storage[sealed..].as_mut_ptr().cast::<u8>();
          let done = body(&mut state, slice.as_ptr(), at, run);
          sealed = sealed.strict_add(done);
          output.written = sealed;
          slice = &slice[done..];
        }
      }
    }
    output.copy(slice)?;
  }
  let tag = finish(state, &mut output.filled()?[sealed..])?;
  Some((tag, output.finish()?))
}

/// Borrowed input span passed to the integrated AArch64 seal boundary.
#[cfg(all(
  target_arch = "aarch64",
  target_endian = "little",
  any(target_os = "macos", target_os = "linux"),
  feature = "chacha20poly1305",
  any(not(debug_assertions), all(test, miri)),
  not(feature = "portable-only")
))]
#[repr(C)]
pub(super) struct Slice<'input> {
  pointer: *const u8,
  len: usize,
  borrow: core::marker::PhantomData<&'input [u8]>,
}

#[cfg(all(
  target_arch = "aarch64",
  target_endian = "little",
  any(target_os = "macos", target_os = "linux"),
  feature = "chacha20poly1305",
  any(not(debug_assertions), all(test, miri)),
  not(feature = "portable-only")
))]
impl<'input> Slice<'input> {
  pub(super) fn as_slice(&self) -> &'input [u8] {
    // SAFETY: construction retains the original shared input lifetime. The
    // pointer and length are copied together and never changed by the kernel.
    unsafe { core::slice::from_raw_parts(self.pointer, self.len) }
  }
}

/// Collect public span metadata for one integrated call, with bounded stack use.
/// A longer iterator continues through `fallback` with the collected spans first.
#[cfg(all(
  target_arch = "aarch64",
  target_endian = "little",
  any(target_os = "macos", target_os = "linux"),
  feature = "chacha20poly1305",
  any(not(debug_assertions), all(test, miri)),
  not(feature = "portable-only")
))]
pub(super) fn slices<'input, 'output, I, Tag>(
  plaintext: I,
  out: &'output mut [MaybeUninit<u8>],
  native: impl for<'a> FnOnce(&[Slice<'input>], &'a mut [MaybeUninit<u8>]) -> (Tag, &'a mut [u8]),
  fallback: impl FnOnce(&[Slice<'input>], I::IntoIter, &'output mut [MaybeUninit<u8>]) -> Option<(Tag, &'output mut [u8])>,
) -> Option<(Tag, &'output mut [u8])>
where
  I: IntoIterator<Item = &'input [u8]>,
{
  const CAPACITY: usize = 128;
  let mut output = Output::new(out);
  let mut spans: [MaybeUninit<Slice<'input>>; CAPACITY] = [const { MaybeUninit::uninit() }; CAPACITY];
  let mut count = 0;
  let mut total = 0usize;
  let mut chunks = plaintext.into_iter();
  let complete = loop {
    if count == CAPACITY {
      break false;
    }
    let Some(chunk) = chunks.next() else {
      break true;
    };
    if chunk.len() > output.storage.len().strict_sub(total) {
      return None;
    }
    if chunk.is_empty() {
      continue;
    }
    spans[count].write(Slice {
      pointer: chunk.as_ptr(),
      len: chunk.len(),
      borrow: core::marker::PhantomData,
    });
    count = count.strict_add(1);
    total = total.strict_add(chunk.len());
  };
  // SAFETY: only the written prefix is exposed. Every span borrows initialized
  // input disjoint from the exclusive output, and metadata lives through the call.
  let spans = unsafe { core::slice::from_raw_parts(spans.as_ptr().cast::<Slice<'input>>(), count) };
  if !complete {
    // The fallback owns its own guard for the untouched output.
    return fallback(spans, chunks, output.release());
  }
  let pointer = output.storage.as_mut_ptr().cast::<u8>();
  let len = output.storage.len();
  if total != len {
    return None;
  }
  let (tag, ciphertext) = native(spans, output.storage);
  if ciphertext.as_mut_ptr() != pointer || ciphertext.len() != len {
    return None;
  }
  output.written = len;
  Some((tag, output.finish()?))
}

/// Pass the block-aligned prefix of the first nonempty span directly to an
/// integrated kernel, after `encrypt` ran in place over a copy of the remaining
/// at most `BLOCK` bytes in their output range. The kernel writes the prefix
/// ciphertext and authenticates the remainder's ciphertext after it.
/// Other shapes continue through `fallback` with the consumed span first.
/// The output guard clears every slot on any failure.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  target_os = "linux",
  feature = "chacha20poly1305",
  not(debug_assertions),
  not(miri),
  not(feature = "portable-only")
))]
pub(super) fn head_tail<'input, 'output, I, Tag, const BLOCK: usize>(
  plaintext: I,
  out: &'output mut [MaybeUninit<u8>],
  initial_counter: u32,
  encrypt: impl FnOnce(u32, &mut [u8]) -> Option<()>,
  native: impl for<'a> FnOnce(&'input [u8], &'a mut [MaybeUninit<u8>], &[u8]) -> (Tag, &'a mut [u8]),
  fallback: impl FnOnce(
    core::iter::Chain<core::iter::Once<&'input [u8]>, I::IntoIter>,
    &'output mut [MaybeUninit<u8>],
  ) -> Option<(Tag, &'output mut [u8])>,
) -> Option<(Tag, &'output mut [u8])>
where
  I: IntoIterator<Item = &'input [u8]>,
{
  let mut output = Output::new(out);
  let len = output.storage.len();
  let mut chunks = plaintext.into_iter();
  let first = chunks.find(|chunk| !chunk.is_empty()).unwrap_or_default();
  let head_len = first.len().strict_sub(first.len().strict_rem(BLOCK));
  let tag = match len.checked_sub(head_len) {
    Some(tail_len) if head_len != 0 && first.len() <= len && tail_len <= BLOCK => {
      let (head, rest) = first.split_at(head_len);
      let (head_out, tail_out) = output.storage.split_at_mut(head_len);
      let counter = u32::try_from(head_len.strict_div(BLOCK))
        .ok()
        .and_then(|blocks| initial_counter.checked_add(blocks))?;
      // The tail checks the remaining slice sum against its exact range.
      let tail = core::iter::once(rest).chain(chunks);
      let ((), tail) = seal_copied(tail, tail_out, |tail| encrypt(counter, tail))?;
      let head_pointer = head_out.as_mut_ptr().cast::<u8>();
      let (tag, ciphertext) = native(head, head_out, tail);
      if ciphertext.as_mut_ptr() != head_pointer || ciphertext.len() != head_len {
        return None;
      }
      tag
    }
    // The fallback owns its own guard for the untouched output.
    _ => {
      return fallback(core::iter::once(first).chain(chunks), output.release());
    }
  };
  output.written = len;
  Some((tag, output.finish()?))
}

/// Seal a message whose first nonempty slice is followed by at most 16 bytes, such as a TLS record's
/// payload and content type.
///
/// `native` receives that slice, a copy of the rest, and the output address, and must initialize the
/// whole output. Other shapes continue through `fallback`. Only slice lengths, which are public,
/// select the path. The output guard clears every slot on a length mismatch, a native failure, or an
/// unwind.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(
    feature = "aes-gcm",
    all(feature = "chacha20poly1305", not(feature = "portable-only"))
  )
))]
pub(super) fn short_tail<'input, 'output, I, Tag>(
  plaintext: I,
  out: &'output mut [MaybeUninit<u8>],
  native: impl FnOnce(&'input [u8], &[u8], *mut u8) -> Option<Tag>,
  fallback: impl FnOnce(
    core::iter::Chain<core::iter::Once<&'input [u8]>, I::IntoIter>,
    &'output mut [MaybeUninit<u8>],
  ) -> Option<(Tag, &'output mut [u8])>,
) -> Option<(Tag, &'output mut [u8])>
where
  I: IntoIterator<Item = &'input [u8]>,
{
  let mut output = Output::new(out);
  let mut slices = plaintext.into_iter();
  // With no nonempty slice, the message is empty, and so is `head`.
  let head = slices.find(|slice| !slice.is_empty()).unwrap_or_default();
  let mut tail = crate::secret::ZeroizingBytes::<16>::zeroed();
  let len = output.storage.len();
  let Some(tail) = len
    .checked_sub(head.len())
    .and_then(|len| tail.as_mut_array().get_mut(..len))
  else {
    // The fallback owns its own guard for the untouched output.
    return fallback(core::iter::once(head).chain(slices), output.release());
  };
  let mut slots = tail.iter_mut();
  for byte in slices.flatten() {
    *slots.next()? = *byte;
  }
  if slots.next().is_some() {
    return None;
  }
  let tag = native(head, tail, output.storage.as_mut_ptr().cast())?;
  output.written = len;
  Some((tag, output.finish()?))
}

/// Consume one mask batch across all input spans.
#[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "aes-gcm"))]
#[inline(always)]
pub(super) fn xor_keystream<'input, 'output>(
  plaintext: impl IntoIterator<Item = &'input [u8]>,
  out: &'output mut [MaybeUninit<u8>],
  mask: &[u8],
) -> Option<&'output mut [u8]> {
  let mut output = Output::new(out);
  let mut mask = mask.get(..output.storage.len())?;
  for span in plaintext {
    let (prefix, rest) = mask.split_at_checked(span.len())?;
    let end = output.written.strict_add(span.len());
    for ((out, plain), mask) in output.storage[output.written..end].iter_mut().zip(span).zip(prefix) {
      out.write(plain ^ mask);
    }
    output.written = end;
    mask = rest;
  }
  output.finish()
}

#[cfg(all(
  test,
  feature = "aes-gcm",
  any(
    all(
      target_arch = "x86_64",
      target_feature = "sse2",
      any(target_os = "linux", target_os = "windows")
    ),
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))
  )
))]
mod driver_tests {
  use super::*;

  /// A stand-in for the cipher: the mask of a byte depends only on its message offset.
  fn mask(offset: usize) -> u8 {
    offset.wrapping_mul(167).to_le_bytes()[0] ^ 0x5c
  }

  /// The AES-GCM kernels stop early while another thread computes a new key's power table.
  /// The driver must still seal each byte once, in order.
  #[test]
  fn batches_that_a_kernel_leaves_are_sealed_by_the_finish() {
    let plaintext: [u8; 2049] = core::array::from_fn(|i| i.to_le_bytes()[0]);
    let expected: [u8; 2049] = core::array::from_fn(|i| plaintext[i] ^ mask(i));
    for limit in [0, 16, usize::MAX] {
      for cuts in [[0, 0], [700, 701], [1024, 1100], [5, 900], [5, 2048]] {
        let [first, second] = cuts;
        let slices = [&plaintext[..first], &plaintext[first..second], &plaintext[second..]];
        let mut storage = [MaybeUninit::uninit(); 2049];
        let (sealed, ciphertext) = seal::<16, _, _>(
          slices,
          &mut storage,
          0usize,
          |offset, input, output, len| {
            let done = len.min(limit);
            for i in 0..done {
              // SAFETY: the driver passes ranges that are valid for `len` bytes.
              unsafe { output.add(i).write(input.add(i).read() ^ mask(offset.strict_add(i))) };
            }
            *offset = offset.strict_add(done);
            done
          },
          |offset, rest| {
            for (byte, i) in rest.iter_mut().zip(offset..) {
              *byte ^= mask(i);
            }
            Some(offset.strict_add(rest.len()))
          },
        )
        .expect("the slices fill the output");
        assert_eq!(sealed, plaintext.len(), "limit {limit}, cuts {cuts:?}");
        assert_eq!(ciphertext, expected, "limit {limit}, cuts {cuts:?}");
      }
    }
  }
}

#[cfg(all(test, miri))]
mod tests {
  use super::*;
  use crate::{
    AeadGather,
    aead::{Nonce96, expert::AeadWithNonce},
  };

  fn initialized<C: AeadGather<Nonce = Nonce96>>(cipher: C) {
    let plaintext = [0x31; 17];
    let chunks = [&plaintext[..1], &[], &plaintext[1..16], &plaintext[16..]];
    let nonce = Nonce96::from_bytes([0x42; 12]);
    let mut expected = plaintext;
    let expected_tag = cipher
      .encrypt_in_place(&nonce, b"aad", &mut expected)
      .expect("portable control");
    let mut storage = [MaybeUninit::uninit(); 17];
    let (tag, out) = cipher
      .encrypt_gather_uninit(&nonce, b"aad", chunks, &mut storage)
      .expect("initialize complete ciphertext");
    assert_eq!(out, expected);
    assert_eq!(tag.as_ref(), expected_tag.as_ref());

    let mut appended = alloc::vec![9, 7];
    let tag = cipher
      .encrypt_gather_append(&nonce, b"aad", chunks, 17, &mut appended)
      .expect("initialize vector spare capacity");
    assert_eq!(&appended[..2], &[9, 7]);
    assert_eq!(&appended[2..], expected);
    assert_eq!(tag.as_ref(), expected_tag.as_ref());

    let mut short = [MaybeUninit::uninit(); 16];
    assert!(
      cipher
        .encrypt_gather_uninit(&nonce, b"aad", chunks, &mut short)
        .is_err()
    );
    for byte in short {
      // SAFETY: the error contract initializes every supplied output slot to
      // zero on a chunk-length mismatch. Miri checks this production obligation.
      assert_eq!(unsafe { byte.assume_init() }, 0);
    }
  }

  fn unwind<C: AeadGather<Nonce = Nonce96>>(cipher: C) {
    let mut storage = [MaybeUninit::uninit(); 17];
    let chunks = core::iter::once(b"a".as_slice()).chain(core::iter::from_fn(|| -> Option<&[u8]> {
      panic!("iterator stops after one write")
    }));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let _ = cipher.encrypt_gather_uninit(&Nonce96::from_bytes([0x42; 12]), b"", chunks, &mut storage);
    }));
    assert!(result.is_err());
    for byte in storage {
      // SAFETY: the output owner initializes and clears all slots while
      // unwinding; Miri reports UB if any unwritten slot escapes that cleanup.
      assert_eq!(unsafe { byte.assume_init() }, 0);
    }
  }

  #[test]
  fn miri_gather_initialization_and_length_failure() {
    #[cfg(all(
      target_arch = "aarch64",
      target_endian = "little",
      any(target_os = "macos", target_os = "linux"),
      not(feature = "portable-only")
    ))]
    {
      let cipher = crate::ChaCha20Poly1305::new(&crate::ChaCha20Poly1305Key::from_bytes([0x43; 32]));
      let nonce = Nonce96::from_bytes([0x27; 12]);
      let plain = [0x71; 129];
      let mut expected = plain;
      let expected_tag = cipher
        .encrypt_in_place(&nonce, b"span metadata", &mut expected)
        .unwrap();
      for width in [1, 65] {
        let mut storage = [MaybeUninit::uninit(); 129];
        let (tag, bytes) = slices(
          plain.chunks(width),
          &mut storage,
          |prefix, output| {
            cipher
              .encrypt_gather_uninit(&nonce, b"span metadata", prefix.iter().map(Slice::as_slice), output)
              .unwrap()
          },
          |prefix, rest, output| {
            cipher
              .encrypt_gather_uninit(
                &nonce,
                b"span metadata",
                prefix.iter().map(Slice::as_slice).chain(rest),
                output,
              )
              .ok()
          },
        )
        .unwrap();
        assert_eq!(tag.as_ref(), expected_tag.as_ref());
        assert_eq!(bytes, expected);
      }
      let mut storage = [MaybeUninit::uninit(); 128];
      assert!(
        slices(
          plain.chunks(65),
          &mut storage,
          |prefix, output| cipher
            .encrypt_gather_uninit(&nonce, b"", prefix.iter().map(Slice::as_slice), output)
            .unwrap(),
          |prefix, rest, output| cipher
            .encrypt_gather_uninit(&nonce, b"", prefix.iter().map(Slice::as_slice).chain(rest), output)
            .ok(),
        )
        .is_none()
      );
      for byte in storage {
        // SAFETY: the production output guard initializes every slot on error.
        assert_eq!(unsafe { byte.assume_init() }, 0);
      }
    }
    initialized(crate::Aes128Gcm::new(&crate::Aes128GcmKey::from_bytes([0x11; 16])));
    initialized(crate::Aes256Gcm::new(&crate::Aes256GcmKey::from_bytes([0x11; 32])));
    initialized(crate::ChaCha20Poly1305::new(&crate::ChaCha20Poly1305Key::from_bytes(
      [0x11; 32],
    )));
  }

  #[test]
  fn miri_gather_unwind_initializes_and_clears_output() {
    unwind(crate::Aes128Gcm::new(&crate::Aes128GcmKey::from_bytes([0x11; 16])));
    unwind(crate::Aes256Gcm::new(&crate::Aes256GcmKey::from_bytes([0x11; 32])));
    unwind(crate::ChaCha20Poly1305::new(&crate::ChaCha20Poly1305Key::from_bytes(
      [0x11; 32],
    )));
  }
}
