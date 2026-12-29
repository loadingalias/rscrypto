//! Gather encryption and segmented decryption preserve one message across arbitrary slice boundaries.

#![cfg(any(feature = "aes-gcm", feature = "chacha20poly1305"))]

use aes_gcm::aead::{KeyInit, Payload, array::Array};
use proptest::prelude::*;
use rscrypto::{
  AeadGather,
  aead::{Nonce96, OpenError, SealError, expert::AeadWithNonce},
};

fn check<C: AeadGather<Nonce = Nonce96>>(
  cipher: &C,
  nonce: [u8; 12],
  aad: &[u8],
  plaintext: &[u8],
  cuts: &[usize],
  expected: &[u8],
) {
  let mut offsets: Vec<_> = cuts
    .iter()
    .map(|cut| cut.rem_euclid(plaintext.len().strict_add(1)))
    .collect();
  offsets.extend([0, plaintext.len()]);
  offsets.sort_unstable();
  // Guards and independent allocations prevent a native gather kernel from
  // accidentally treating adjacent logical slices as one physical input range.
  let storage: Vec<_> = offsets
    .windows(2)
    .map(|ends| {
      let mut bytes = vec![0xa5];
      bytes.extend_from_slice(&plaintext[ends[0]..ends[1]]);
      bytes.push(0x5a);
      bytes
    })
    .collect();
  let chunks: Vec<_> = storage
    .iter()
    .map(|bytes| &bytes[1..bytes.len().strict_sub(1)])
    .collect();
  check_chunks(cipher, nonce, aad, plaintext, &chunks, expected);
}

fn check_chunks<C: AeadGather<Nonce = Nonce96>>(
  cipher: &C,
  nonce: [u8; 12],
  aad: &[u8],
  plaintext: &[u8],
  chunks: &[&[u8]],
  expected: &[u8],
) {
  let nonce = Nonce96::from_bytes(nonce);
  let (expected_text, expected_tag) = expected.split_at(plaintext.len());

  let mut inplace = plaintext.to_vec();
  let tag = cipher
    .encrypt_in_place(&nonce, aad, &mut inplace)
    .expect("valid in-place fixture");
  assert_eq!(inplace, expected_text);
  assert_eq!(tag.as_ref(), expected_tag);

  let mut initialized = vec![0xa5; plaintext.len().strict_add(2)];
  let end = plaintext.len().strict_add(1);
  let tag = cipher
    .encrypt_gather(&nonce, aad, chunks.iter().copied(), &mut initialized[1..end])
    .expect("valid gather message");
  assert_eq!(&initialized[1..end], expected_text);
  assert_eq!(tag.as_ref(), expected_tag);
  assert_eq!((initialized[0], initialized[end]), (0xa5, 0xa5));

  let mut output = Vec::with_capacity(plaintext.len().strict_add(2));
  output.extend_from_slice(&[0xa5, 0x5a]);
  let (tag, ciphertext) = cipher
    .encrypt_gather_uninit(
      &nonce,
      aad,
      chunks.iter().copied(),
      &mut output.spare_capacity_mut()[..plaintext.len()],
    )
    .expect("valid uninitialized gather output");
  assert_eq!(ciphertext, expected_text);
  assert_eq!(tag.as_ref(), expected_tag);
  assert_eq!(output, [0xa5, 0x5a]);

  #[cfg(feature = "alloc")]
  {
    let mut appended = vec![0xa5, 0x5a];
    let tag = cipher
      .encrypt_gather_append(&nonce, aad, chunks.iter().copied(), plaintext.len(), &mut appended)
      .expect("append gathered ciphertext");
    assert_eq!(&appended[..2], &[0xa5, 0x5a]);
    assert_eq!(&appended[2..], expected_text);
    assert_eq!(tag.as_ref(), expected_tag);
  }

  if plaintext.is_empty() {
    let tag = cipher
      .encrypt_gather(&nonce, aad, core::iter::empty(), &mut [])
      .expect("empty iterator is an empty message");
    assert_eq!(tag.as_ref(), expected_tag);
  }

  // The oracle ciphertext opens in place across the same partition. Guarded
  // independent allocations keep each segment a separate physical range.
  let mut start = 0usize;
  let mut storage: Vec<_> = chunks
    .iter()
    .map(|chunk| {
      let end = start.strict_add(chunk.len());
      let mut bytes = vec![0xa5];
      bytes.extend_from_slice(&expected_text[start..end]);
      bytes.push(0x5a);
      start = end;
      bytes
    })
    .collect();
  let mut segments: Vec<_> = storage
    .iter_mut()
    .map(|bytes| {
      let end = bytes.len().strict_sub(1);
      &mut bytes[1..end]
    })
    .collect();
  let tag = C::tag_from_slice(expected_tag).expect("oracle tag");
  cipher
    .decrypt_in_place_segments(&nonce, aad, &mut segments, &tag)
    .expect("authentic segmented ciphertext");
  for (bytes, chunk) in storage.iter().zip(chunks) {
    let end = bytes.len().strict_sub(1);
    assert_eq!(&bytes[1..end], *chunk);
    assert_eq!((bytes[0], bytes[end]), (0xa5, 0x5a));
  }
}

fn oracle<O>(oracle: &O, nonce: &[u8; 12], aad: &[u8], plaintext: &[u8]) -> Vec<u8>
where
  O: aes_gcm::aead::Aead<NonceSize = aes_gcm::aead::consts::U12>,
{
  oracle
    .encrypt(&Array(*nonce), Payload { msg: plaintext, aad })
    .expect("independent valid fixture")
}

proptest! {
  #![proptest_config(ProptestConfig {
    cases: 64,
    rng_seed: proptest::test_runner::RngSeed::Fixed(0x54a9_3c2e_10b7_8f61),
    ..ProptestConfig::default()
  })]

  #[test]
  #[cfg(feature = "aes-gcm")]
  fn aes128_partitions_match_rustcrypto(
    key in any::<[u8; 16]>(), nonce in any::<[u8; 12]>(),
    aad in prop::collection::vec(any::<u8>(), 0..80),
    plaintext in prop::collection::vec(any::<u8>(), 0..2049),
    cuts in prop::collection::vec(0usize..4097, 0..65),
  ) {
    let cipher = rscrypto::Aes128Gcm::new(&rscrypto::Aes128GcmKey::from_bytes(key));
    let expected = oracle(&aes_gcm::Aes128Gcm::new(&Array(key)), &nonce, &aad, &plaintext);
    check(&cipher, nonce, &aad, &plaintext, &cuts, &expected);
  }

  #[test]
  #[cfg(feature = "aes-gcm")]
  fn aes256_partitions_match_rustcrypto(
    key in any::<[u8; 32]>(), nonce in any::<[u8; 12]>(),
    aad in prop::collection::vec(any::<u8>(), 0..80),
    plaintext in prop::collection::vec(any::<u8>(), 0..2049),
    cuts in prop::collection::vec(0usize..4097, 0..65),
  ) {
    let cipher = rscrypto::Aes256Gcm::new(&rscrypto::Aes256GcmKey::from_bytes(key));
    let expected = oracle(&aes_gcm::Aes256Gcm::new(&Array(key)), &nonce, &aad, &plaintext);
    check(&cipher, nonce, &aad, &plaintext, &cuts, &expected);
  }

  #[test]
  #[cfg(feature = "chacha20poly1305")]
  fn chacha_partitions_match_rustcrypto(
    key in any::<[u8; 32]>(), nonce in any::<[u8; 12]>(),
    aad in prop::collection::vec(any::<u8>(), 0..80),
    plaintext in prop::collection::vec(any::<u8>(), 0..2049),
    cuts in prop::collection::vec(0usize..4097, 0..65),
  ) {
    let cipher = rscrypto::ChaCha20Poly1305::new(&rscrypto::ChaCha20Poly1305Key::from_bytes(key));
    let expected = oracle(&chacha20poly1305::ChaCha20Poly1305::new(&Array(key)), &nonce, &aad, &plaintext);
    check(&cipher, nonce, &aad, &plaintext, &cuts, &expected);
  }
}

fn boundaries<C: AeadGather<Nonce = Nonce96>, O>(cipher: &C, oracle_cipher: &O)
where
  O: aes_gcm::aead::Aead + aes_gcm::aead::AeadCore<NonceSize = aes_gcm::aead::consts::U12>,
{
  for len in (0usize..=129).chain([255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 16_384]) {
    let plaintext: Vec<_> = (0..len).map(|i| i.to_le_bytes()[0]).collect();
    let cuts: Vec<_> = (0..=len).collect();
    let nonce = [0x3a; 12];
    let expected = oracle(oracle_cipher, &nonce, b"record header", &plaintext);
    check(cipher, nonce, b"record header", &plaintext, &cuts, &expected);
  }
  // Contiguous prefixes enter native whole-block kernels. Seams immediately
  // around their boundaries must preserve one counter stream and one GHASH or
  // Poly1305 message, including the TLS content-type byte after a full record.
  for len in [
    255usize, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 16_384, 16_385, 32_768, 32_769, 65_537,
  ] {
    let plaintext: Vec<_> = (0..len).map(|i| i.to_le_bytes()[0]).collect();
    let nonce = [0x3a; 12];
    let expected = oracle(oracle_cipher, &nonce, b"record header", &plaintext);
    for cuts in [
      vec![],
      vec![1, 15, 16, 17, 63, 64, 65, 255, 256, 257],
      (1usize..64).map(|i| len.strict_mul(i).strict_div(64)).collect(),
      vec![len.strict_sub(1)],
      // Long slices at the start, middle, and end, each at another batch offset.
      vec![len.strict_div(8).strict_add(1), len.strict_mul(3).strict_div(4)],
    ] {
      check(cipher, nonce, b"record header", &plaintext, &cuts, &expected);
    }
  }
}

#[test]
fn byte_chunks_cross_cipher_and_batch_boundaries() {
  #[cfg(feature = "aes-gcm")]
  {
    boundaries(
      &rscrypto::Aes128Gcm::new(&rscrypto::Aes128GcmKey::from_bytes([0x42; 16])),
      &aes_gcm::Aes128Gcm::new(&Array([0x42; 16])),
    );
    boundaries(
      &rscrypto::Aes256Gcm::new(&rscrypto::Aes256GcmKey::from_bytes([0x42; 32])),
      &aes_gcm::Aes256Gcm::new(&Array([0x42; 32])),
    );
  }
  #[cfg(feature = "chacha20poly1305")]
  boundaries(
    &rscrypto::ChaCha20Poly1305::new(&rscrypto::ChaCha20Poly1305Key::from_bytes([0x42; 32])),
    &chacha20poly1305::ChaCha20Poly1305::new(&Array([0x42; 32])),
  );
}

/// Threads that start the first long messages of one new key at the same time each produce the
/// oracle's bytes. On x86-64 with AVX-512, the first long message computes the key's wide GHASH
/// windows while the other threads take narrower ones.
#[test]
#[cfg(feature = "aes-gcm")]
fn threads_share_a_new_gcm_key_for_its_first_long_messages() {
  use core::sync::atomic::{AtomicBool, Ordering};

  let messages: Vec<_> = [600usize, 1536, 4096, 8192]
    .into_iter()
    .zip(0u8..)
    .map(|(len, thread)| {
      let plaintext: Vec<_> = (0..len).map(|i| i.to_le_bytes()[0] ^ thread).collect();
      ([thread; 12], plaintext)
    })
    .collect();
  for round in 0u8..128 {
    let key = [round; 32];
    let cipher = rscrypto::Aes256Gcm::new(&rscrypto::Aes256GcmKey::from_bytes(key));
    let reference = aes_gcm::Aes256Gcm::new(&Array(key));
    let start = AtomicBool::new(false);
    std::thread::scope(|scope| {
      for (nonce, plaintext) in &messages {
        let (cipher, start) = (&cipher, &start);
        let expected = oracle(&reference, nonce, b"record header", plaintext);
        scope.spawn(move || {
          while !start.load(Ordering::Acquire) {
            core::hint::spin_loop();
          }
          check(
            cipher,
            *nonce,
            b"record header",
            plaintext,
            &[plaintext.len().strict_div(2)],
            &expected,
          );
        });
      }
      start.store(true, Ordering::Release);
    });
  }
}

#[test]
#[cfg(feature = "aes-gcm")]
fn short_gcm_gathers_pad_aad_and_ciphertext_separately() {
  let key = [0x6d; 16];
  let nonce = [0x24; 12];
  let cipher = rscrypto::Aes128Gcm::new(&rscrypto::Aes128GcmKey::from_bytes(key));
  let reference = aes_gcm::Aes128Gcm::new(&Array(key));
  let input: [u8; 129] = core::array::from_fn(|i| i.to_le_bytes()[0]);
  for aad_len in [0, 1, 5, 15, 16, 17] {
    let aad = &input[..aad_len];
    for len in [
      0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97, 111, 112, 113, 127, 128, 129,
    ] {
      let plaintext = &input[..len];
      let expected = oracle(&reference, &nonce, aad, plaintext);
      check(&cipher, nonce, aad, plaintext, &[0, 1, 15, 16, 39, 64], &expected);
    }
  }
}

fn leading_span_and_short_tail<C: AeadGather<Nonce = Nonce96>, O>(cipher: &C, oracle_cipher: &O, every_through: usize)
where
  O: aes_gcm::aead::Aead + aes_gcm::aead::AeadCore<NonceSize = aes_gcm::aead::consts::U12>,
{
  // TLS records gather one payload span and the content-type byte. Integrated
  // kernels may take the span directly and authenticate a short remainder as
  // trailing ciphertext; other shapes are copied first. Every length
  // through `every_through` takes the TLS shape and one rotating remainder.
  // Lengths next to 64-byte multiples through 1100 bytes and next to wider
  // length policies take every remainder around one and two blocks. AAD
  // rotates through the TLS 1.3 and 1.2 lengths.
  let aads: [&[u8]; 4] = [b"", b"\x17\x03\x03\x00\x41", b"thirteen-byte", b"seventeen-byte-ad"];
  let tails = [0usize, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129];
  let nonce = [0x6d; 12];
  let lengths = (0usize..=1100).filter(|len| *len <= every_through || matches!(len.strict_rem(64), 0 | 1 | 63));
  for len in lengths.chain([1535, 1536, 1537, 2047, 2048, 2049, 4095, 4096, 4097]) {
    let plaintext: Vec<_> = (0..len).map(|i| (i.wrapping_mul(7) ^ 0x5c).to_le_bytes()[0]).collect();
    let aad = aads[len.strict_rem(aads.len())];
    let expected = oracle(oracle_cipher, &nonce, aad, &plaintext);
    let boundary = len > 1100 || matches!(len.strict_rem(64), 0 | 1 | 63);
    let rotating = [1, tails[len.strict_rem(tails.len())]];
    let selected = if boundary { &tails[..] } else { &rotating[..] };
    for &tail in selected.iter().chain(boundary.then_some(&1)) {
      if let Some(head) = len.checked_sub(tail) {
        check(cipher, nonce, aad, &plaintext, &[head], &expected);
      }
    }
    if boundary && len >= 2 {
      // A short middle span and a one-byte final span after the leading span.
      check(
        cipher,
        nonce,
        aad,
        &plaintext,
        &[len.strict_div(2), len.strict_sub(1)],
        &expected,
      );
    }
    if len >= 6 {
      // Four one-byte tail spans fit a short-message kernel; a fifth does not.
      for spans in [4usize, 5] {
        let cuts: Vec<_> = (1..=spans).map(|back| len.strict_sub(back)).collect();
        check(cipher, nonce, aad, &plaintext, &cuts, &expected);
      }
    }
  }
}

#[test]
fn leading_spans_with_short_remainders_match_one_message() {
  #[cfg(feature = "aes-gcm")]
  {
    // The x86 short kernel has internal length paths through its 512-byte bound.
    leading_span_and_short_tail(
      &rscrypto::Aes128Gcm::new(&rscrypto::Aes128GcmKey::from_bytes([0x24; 16])),
      &aes_gcm::Aes128Gcm::new(&Array([0x24; 16])),
      576,
    );
    leading_span_and_short_tail(
      &rscrypto::Aes256Gcm::new(&rscrypto::Aes256GcmKey::from_bytes([0x24; 32])),
      &aes_gcm::Aes256Gcm::new(&Array([0x24; 32])),
      576,
    );
  }
  // The integrated x86 kernel has internal length paths through its bound.
  #[cfg(feature = "chacha20poly1305")]
  leading_span_and_short_tail(
    &rscrypto::ChaCha20Poly1305::new(&rscrypto::ChaCha20Poly1305Key::from_bytes([0x24; 32])),
    &chacha20poly1305::ChaCha20Poly1305::new(&Array([0x24; 32])),
    1100,
  );
}

fn separate_chunks<C: AeadGather<Nonce = Nonce96>, O>(cipher: &C, oracle_cipher: &O)
where
  O: aes_gcm::aead::Aead + aes_gcm::aead::AeadCore<NonceSize = aes_gcm::aead::consts::U12>,
{
  let storage: Vec<Vec<u8>> = (0u8..131)
    .map(|i| (0u16..256).map(|j| i ^ j.to_le_bytes()[0]).collect())
    .collect();
  let mut chunks: Vec<_> = storage.iter().rev().map(Vec::as_slice).collect();
  chunks.insert(1, &[]);
  chunks.push(&storage[130]);
  chunks.push(&[]);
  chunks.push(&storage[0][..1]);
  let plaintext = chunks.concat();
  let nonce = [0x3a; 12];
  let expected = oracle(oracle_cipher, &nonce, b"record header", &plaintext);
  check_chunks(cipher, nonce, b"record header", &plaintext, &chunks, &expected);

  // Input and output can share an allocation when their exclusive ranges do
  // not overlap; a kernel that reads the slice itself must preserve it.
  let mut allocation = plaintext.clone();
  allocation.resize(plaintext.len().strict_mul(2), 0xa5);
  let (input, output) = allocation.split_at_mut(plaintext.len());
  let tag = cipher
    .encrypt_gather(&Nonce96::from_bytes(nonce), b"record header", [&*input], output)
    .expect("disjoint ranges in the same allocation");
  assert_eq!(input, plaintext);
  assert_eq!(output, &expected[..plaintext.len()]);
  assert_eq!(tag.as_ref(), &expected[plaintext.len()..]);
}

#[test]
fn disjoint_reordered_and_repeated_chunks_match_one_message() {
  #[cfg(feature = "aes-gcm")]
  {
    separate_chunks(
      &rscrypto::Aes128Gcm::new(&rscrypto::Aes128GcmKey::from_bytes([0x42; 16])),
      &aes_gcm::Aes128Gcm::new(&Array([0x42; 16])),
    );
    separate_chunks(
      &rscrypto::Aes256Gcm::new(&rscrypto::Aes256GcmKey::from_bytes([0x42; 32])),
      &aes_gcm::Aes256Gcm::new(&Array([0x42; 32])),
    );
  }
  #[cfg(feature = "chacha20poly1305")]
  separate_chunks(
    &rscrypto::ChaCha20Poly1305::new(&rscrypto::ChaCha20Poly1305Key::from_bytes([0x42; 32])),
    &chacha20poly1305::ChaCha20Poly1305::new(&Array([0x42; 32])),
  );
}

#[expect(clippy::panic, reason = "panicking input iterators must exercise output cleanup")]
fn failure_cleanup<C: AeadGather<Nonce = Nonce96>>(cipher: &C) {
  let nonce = Nonce96::from_bytes([0x44; 12]);
  #[cfg(feature = "alloc")]
  {
    let mut out = Vec::new();
    let error = cipher.encrypt_gather_append(&nonce, b"", core::iter::empty(), usize::MAX, &mut out);
    assert_eq!(
      error.expect_err("unrepresentable allocation rejects before allocation"),
      SealError::buffer()
    );
    assert_eq!((out.len(), out.capacity()), (0, 0));
    #[cfg(target_pointer_width = "64")]
    {
      let too_large = usize::try_from(1u64 << 40).expect("length fits this target's usize");
      let error = cipher.encrypt_gather_append(&nonce, b"", core::iter::empty(), too_large, &mut out);
      assert_eq!(
        error.expect_err("algorithm length rejects before allocation"),
        SealError::too_large()
      );
      assert_eq!((out.len(), out.capacity()), (0, 0));
    }
    out.extend_from_slice(&[0xa5, 0x5a]);
    let error = cipher.encrypt_gather_append(&nonce, b"", core::iter::empty(), usize::MAX, &mut out);
    assert_eq!(
      error.expect_err("append length overflows before allocation"),
      SealError::buffer()
    );
    assert_eq!(out, [0xa5, 0x5a]);
  }
  for length in [3usize, 5] {
    let mut out = vec![0xa5; length.strict_add(2)];
    let end = length.strict_add(1);
    let error = cipher.encrypt_gather(&nonce, b"", [b"ab".as_slice(), b"cd".as_slice()], &mut out[1..end]);
    assert_eq!(
      error.expect_err("chunk sum differs from output length"),
      SealError::buffer()
    );
    assert_eq!(&out[1..end], vec![0; length]);
    assert_eq!((out[0], out[end]), (0xa5, 0xa5));
    #[cfg(feature = "alloc")]
    {
      let mut appended = vec![0xa5, 0x5a];
      let error =
        cipher.encrypt_gather_append(&nonce, b"", [b"ab".as_slice(), b"cd".as_slice()], length, &mut appended);
      assert_eq!(
        error.expect_err("declared length differs from slice sum"),
        SealError::buffer()
      );
      assert_eq!(appended, [0xa5, 0x5a]);
    }
  }
  let mut out = [0xa5; 4];
  let chunks =
    core::iter::once(b"ab".as_slice()).chain(core::iter::from_fn(|| -> Option<&[u8]> { panic!("iterator failure") }));
  let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
    let _result = cipher.encrypt_gather(&nonce, b"", chunks, &mut out);
  }));
  assert!(result.is_err());
  assert_eq!(out, [0; 4]);

  // An exhausted iterator can still unwind when the driver drops it.
  struct PanicOnDrop;
  impl Drop for PanicOnDrop {
    fn drop(&mut self) {
      panic!("iterator drop");
    }
  }
  let guard = PanicOnDrop;
  let chunks = core::iter::once(b"abcd".as_slice()).inspect(move |_| {
    let _ = &guard;
  });
  let mut storage = [core::mem::MaybeUninit::new(0xa5); 4];
  let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
    let _result = cipher.encrypt_gather_uninit(&nonce, b"", chunks, &mut storage);
  }));
  assert!(result.is_err());
  // SAFETY: the initialized sentinel, ciphertext and cleanup writes all contain initialized bytes.
  assert_eq!(unsafe { storage.assume_init_ref() }, &[0; 4]);

  // The first slice is sealed and the second one is copied before the failure.
  let slices = [&[0x31; 8192][..], &[0x32; 300]];
  let mut out = [0xa5; 8493];
  let chunks = slices.into_iter().chain(core::iter::from_fn(|| -> Option<&[u8]> {
    panic!("iterator failure after a native prefix")
  }));
  let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
    let _result = cipher.encrypt_gather(&nonce, b"", chunks, &mut out);
  }));
  assert!(result.is_err());
  assert_eq!(out, [0; 8493]);

  out.fill(0xa5);
  let error = cipher.encrypt_gather(&nonce, b"", slices, &mut out);
  assert_eq!(
    error.expect_err("missing byte after a native prefix"),
    SealError::buffer()
  );
  assert_eq!(out, [0; 8493]);
}

#[test]
fn mismatched_lengths_and_iterator_unwind_clear_output() {
  #[cfg(feature = "aes-gcm")]
  {
    failure_cleanup(&rscrypto::Aes128Gcm::new(&rscrypto::Aes128GcmKey::from_bytes(
      [0x42; 16],
    )));
    failure_cleanup(&rscrypto::Aes256Gcm::new(&rscrypto::Aes256GcmKey::from_bytes(
      [0x42; 32],
    )));
  }
  #[cfg(feature = "chacha20poly1305")]
  failure_cleanup(&rscrypto::ChaCha20Poly1305::new(
    &rscrypto::ChaCha20Poly1305Key::from_bytes([0x42; 32]),
  ));
}

/// A changed bit in any segment, the AAD, or the tag fails the open, and then
/// no segment keeps unauthenticated plaintext.
fn rejection_zeroes_every_segment<C: AeadGather<Nonce = Nonce96>>(cipher: &C) {
  let nonce = Nonce96::from_bytes([0x5c; 12]);
  let aad = [0x17; 13];
  for len in [2usize, 300, 2049] {
    let mut sealed: Vec<_> = (0..len).map(|i| i.to_le_bytes()[0]).collect();
    let tag = cipher
      .encrypt_in_place(&nonce, &aad, &mut sealed)
      .expect("seal fixture");
    for cut in [1, 16, 17, 64, 65, len.strict_sub(1)]
      .into_iter()
      .filter(|cut| *cut < len)
    {
      for flip in [0, cut.strict_sub(1), cut, len.strict_sub(1), len, len.strict_add(1)] {
        let mut ciphertext = sealed.clone();
        let mut aad = aad;
        let mut tag_bytes = tag.as_ref().to_vec();
        match flip.cmp(&len) {
          core::cmp::Ordering::Less => ciphertext[flip] ^= 0x80,
          core::cmp::Ordering::Equal => aad[5] ^= 0x01,
          core::cmp::Ordering::Greater => tag_bytes[15] ^= 0x40,
        }
        let tag = C::tag_from_slice(&tag_bytes).expect("16-byte tag");
        let (first, second) = ciphertext.split_at_mut(cut);
        let result = cipher.decrypt_in_place_segments(&nonce, &aad, &mut [first, &mut [], second], &tag);
        assert_eq!(
          result,
          Err(OpenError::verification()),
          "len {len}, cut {cut}, flip {flip}"
        );
        assert!(
          ciphertext.iter().all(|byte| *byte == 0),
          "len {len}, cut {cut}, flip {flip}"
        );
      }
    }
  }
}

#[test]
fn segmented_open_rejects_any_changed_bit_and_zeroes_every_segment() {
  #[cfg(feature = "aes-gcm")]
  {
    rejection_zeroes_every_segment(&rscrypto::Aes128Gcm::new(&rscrypto::Aes128GcmKey::from_bytes(
      [0x42; 16],
    )));
    rejection_zeroes_every_segment(&rscrypto::Aes256Gcm::new(&rscrypto::Aes256GcmKey::from_bytes(
      [0x42; 32],
    )));
  }
  #[cfg(feature = "chacha20poly1305")]
  rejection_zeroes_every_segment(&rscrypto::ChaCha20Poly1305::new(
    &rscrypto::ChaCha20Poly1305Key::from_bytes([0x42; 32]),
  ));
}

#[cfg(feature = "aes-gcm")]
#[test]
fn gather_nonce_counters_consume_a_nonce_when_slice_lengths_are_wrong() {
  macro_rules! check_counter {
    ($cipher:ty, $key:ty) => {{
      let cipher = <$cipher>::new(&<$key>::from_bytes([0x11; <$cipher>::KEY_SIZE]));
      let mut counter = rscrypto::aead::NonceCounter::<$cipher>::new(*b"test");
      let mut out = [0xa5; 2];
      let error = counter.encrypt_gather(&cipher, b"aad", [b"x".as_slice()], &mut out);
      assert_eq!(
        error.expect_err("wrong slice sum"),
        rscrypto::aead::NonceCounterSealError::Seal(SealError::buffer())
      );
      assert_eq!(counter.next_counter(), 1);
      assert_eq!(out, [0; 2]);
      let (nonce, tag) = counter
        .encrypt_gather(&cipher, b"aad", [b"ok".as_slice()], &mut out)
        .expect("next nonce seals the next message");
      assert_eq!(nonce.as_bytes(), b"test\0\0\0\0\0\0\0\x01");
      assert_eq!(counter.next_counter(), 2);
      cipher
        .decrypt_in_place(&nonce, b"aad", &mut out, &tag)
        .expect("next message authenticates");
      assert_eq!(&out, b"ok");
    }};
  }
  check_counter!(rscrypto::Aes128Gcm, rscrypto::Aes128GcmKey);
  check_counter!(rscrypto::Aes256Gcm, rscrypto::Aes256GcmKey);
}
