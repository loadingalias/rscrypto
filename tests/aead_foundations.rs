#[cfg(feature = "aead")]
use rscrypto::aead::expert::AeadWithNonce;
#[cfg(all(feature = "aead", feature = "os-entropy"))]
use rscrypto::aead::{RandomSealError, SealError};
#[cfg(feature = "aead")]
use rscrypto::{
  Aead, Aegis256, Aegis256Key, Aegis256Tag, Aes128Gcm, Aes128GcmKey, Aes128GcmSiv, Aes128GcmSivKey, Aes128GcmSivTag,
  Aes128GcmTag, Aes256Gcm, Aes256GcmKey, Aes256GcmSiv, Aes256GcmSivKey, Aes256GcmSivTag, Aes256GcmTag, AsconAead128,
  AsconAead128Key, AsconAead128Tag, ChaCha20Poly1305, ChaCha20Poly1305Key, ChaCha20Poly1305Tag, XChaCha20Poly1305,
  XChaCha20Poly1305Key, XChaCha20Poly1305Tag,
  aead::{AeadBufferError, Nonce96, Nonce128, Nonce192, Nonce256, OpenError},
};

#[cfg(feature = "aead")]
fn fixture_cipher() -> ChaCha20Poly1305 {
  ChaCha20Poly1305::new(&ChaCha20Poly1305Key::from_bytes([0x11; ChaCha20Poly1305::KEY_SIZE]))
}

#[cfg(all(feature = "aead", feature = "os-entropy"))]
fn random_nonce_cipher() -> XChaCha20Poly1305 {
  XChaCha20Poly1305::new(&XChaCha20Poly1305Key::from_bytes([0x11; XChaCha20Poly1305::KEY_SIZE]))
}

#[cfg(feature = "aead")]
struct DirtyRejectingAead;

#[cfg(feature = "aead")]
impl Aead for DirtyRejectingAead {
  const KEY_SIZE: usize = 0;
  const NONCE_SIZE: usize = Nonce96::LENGTH;
  const TAG_SIZE: usize = 16;

  type Key = ();
  type Nonce = Nonce96;
  type Tag = [u8; Self::TAG_SIZE];

  fn new(_: &Self::Key) -> Self {
    Self
  }

  fn tag_from_slice(bytes: &[u8]) -> Result<Self::Tag, AeadBufferError> {
    bytes.try_into().map_err(|_| AeadBufferError::new())
  }

  #[expect(
    clippy::panic,
    reason = "exercise owned-output cleanup when an external implementation unwinds"
  )]
  fn __encrypt_in_place_with_nonce(
    &self,
    nonce: &Self::Nonce,
    _: &[u8],
    buffer: &mut [u8],
    _: rscrypto::aead::__SealToken,
  ) -> Result<Self::Tag, rscrypto::aead::SealError> {
    if nonce.as_bytes()[0] == 2 {
      buffer.fill(0xa5);
      #[cfg(feature = "alloc")]
      unwind_cleanup::watch(buffer);
      panic!("external implementation panics while the buffer holds plaintext");
    }
    Err(rscrypto::aead::SealError::buffer())
  }

  #[expect(
    clippy::panic,
    reason = "exercise owned-output cleanup when an external implementation unwinds"
  )]
  fn decrypt_in_place(&self, nonce: &Self::Nonce, _: &[u8], buffer: &mut [u8], _: &Self::Tag) -> Result<(), OpenError> {
    buffer.fill(0xA5);
    if nonce.as_bytes()[0] == 2 {
      #[cfg(feature = "alloc")]
      unwind_cleanup::watch(buffer);
      panic!("external implementation panics after it writes plaintext");
    }
    Err(OpenError::verification())
  }
}

#[cfg(feature = "aead")]
impl rscrypto::AeadGather for DirtyRejectingAead {
  fn __validate_gather_lengths(_: usize, _: usize) -> Result<(), rscrypto::aead::SealError> {
    Ok(())
  }

  #[expect(
    clippy::panic,
    reason = "exercise adapter cleanup when an external implementation unwinds"
  )]
  fn __encrypt_gather_with_nonce<'input, 'output>(
    &self,
    nonce: &Self::Nonce,
    _: &[u8],
    _: impl IntoIterator<Item = &'input [u8]>,
    out: &'output mut [core::mem::MaybeUninit<u8>],
    _: rscrypto::aead::__SealToken,
  ) -> Option<(Self::Tag, &'output mut [u8])> {
    // Safe external implementations can deinitialize every supplied slot and
    // return unrelated storage, an error, or a panic. Adapters must remain sound.
    out.fill(core::mem::MaybeUninit::uninit());
    match nonce.as_bytes()[0] {
      1 => return None,
      2 => panic!("external implementation panics after deinitializing output"),
      _ => {}
    }
    Some(([0; 16], &mut []))
  }

  fn decrypt_in_place_segments(
    &self,
    _: &Self::Nonce,
    _: &[u8],
    _: &mut [&mut [u8]],
    _: &Self::Tag,
  ) -> Result<(), OpenError> {
    Err(OpenError::verification())
  }
}

#[cfg(feature = "aead")]
#[test]
fn gather_initialized_adapter_reinitializes_after_an_external_implementation() {
  for mode in [1u8, 0, 2] {
    let mut bytes = [0xa5; 8];
    let mut nonce = [0u8; 12];
    nonce[0] = mode;
    let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
      DirtyRejectingAead.encrypt_gather(&Nonce96::from_bytes(nonce), b"", [b"payload!".as_slice()], &mut bytes)
    }));
    if mode == 2 {
      assert!(result.is_err());
    } else {
      assert_eq!(
        result.expect("returned without panic"),
        Err(rscrypto::aead::SealError::buffer())
      );
    }
    assert_eq!(bytes, [0; 8]);
  }
}

/// Owned-output cleanup when an external implementation unwinds, observed at deallocation.
#[cfg(all(feature = "aead", feature = "alloc"))]
mod unwind_cleanup {
  use core::{
    alloc::{GlobalAlloc, Layout},
    cell::Cell,
  };
  use std::alloc::System;

  use super::{Aead, AeadWithNonce, DirtyRejectingAead, Nonce96};

  thread_local! {
    static WATCH: Cell<Option<(*const u8, usize)>> = const { Cell::new(None) };
    static CLEARED: Cell<bool> = const { Cell::new(false) };
  }

  pub(super) fn watch(bytes: &[u8]) {
    WATCH.set(Some((bytes.as_ptr(), bytes.len())));
  }

  struct FreedOutputCheck;

  // SAFETY: every call forwards to `System` with its original layout.
  unsafe impl GlobalAlloc for FreedOutputCheck {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
      // SAFETY: the caller's layout is forwarded unchanged.
      unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
      if let Some((watched, len)) = WATCH.get()
        && watched == pointer.cast_const()
        && len <= layout.size()
      {
        WATCH.set(None);
        // SAFETY: the watched slice identifies an initialized prefix of this still-live byte allocation.
        let bytes = unsafe { core::slice::from_raw_parts(pointer, len) };
        CLEARED.set(bytes.iter().all(|&byte| byte == 0));
      }
      // SAFETY: `pointer` and `layout` identify a block from `System.alloc`.
      unsafe { System.dealloc(pointer, layout) }
    }
  }

  #[global_allocator]
  static ALLOCATOR: FreedOutputCheck = FreedOutputCheck;

  #[test]
  fn allocating_helpers_clear_output_when_an_external_implementation_unwinds() {
    let nonce = Nonce96::from_bytes([2; Nonce96::LENGTH]);
    let plaintext = [0xA5; 1031 - DirtyRejectingAead::TAG_SIZE];
    let ciphertext_and_tag = [0x11; 1031 + DirtyRejectingAead::TAG_SIZE];
    let seal = std::panic::catch_unwind(|| DirtyRejectingAead.encrypt_to_vec(&nonce, b"", &plaintext));
    assert!(
      seal.is_err() && CLEARED.take(),
      "seal must clear the allocation before freeing it"
    );
    let open = std::panic::catch_unwind(|| DirtyRejectingAead.decrypt_to_vec(&nonce, b"", &ciphertext_and_tag));
    assert!(
      open.is_err() && CLEARED.take(),
      "open must clear the allocation before freeing it"
    );
  }

  #[test]
  fn secret_vec_clears_partial_fills_before_free() {
    for unwind in [false, true] {
      let result = std::panic::catch_unwind(|| {
        rscrypto::SecretVec::try_fill_with(1031, |bytes| {
          bytes[..513].fill(0xa5);
          watch(bytes);
          if unwind {
            std::panic::resume_unwind(Box::new("partial fill"));
          }
          Err(17)
        })
      });
      if unwind {
        assert!(result.is_err());
      } else {
        assert!(matches!(
          result,
          Ok(Err(rscrypto::SecretVecConstructionError::Fill(17)))
        ));
      }
      assert!(
        CLEARED.take(),
        "the failed fill must clear the allocation before freeing it"
      );
    }
  }
}

#[cfg(all(feature = "aead", feature = "alloc"))]
#[test]
fn gather_append_rejects_an_external_implementation_that_does_not_initialize_its_output() {
  let mut out = vec![0xa5, 0x5a];
  let result =
    DirtyRejectingAead.encrypt_gather_append(&Nonce96::from_bytes([0; 12]), b"", [b"data".as_slice()], 4, &mut out);
  assert_eq!(
    result.expect_err("foreign output cannot extend the vector"),
    rscrypto::aead::SealError::buffer()
  );
  assert_eq!(out, [0xa5, 0x5a]);
}

#[test]
#[cfg(all(feature = "aead", feature = "os-entropy"))]
fn aead_seal_random_issues_fresh_nonces_and_round_trips() {
  let aad = b"header";
  let aead = random_nonce_cipher();

  let mut sealed_a = [0u8; 12 + XChaCha20Poly1305::TAG_SIZE];
  let nonce_a = aead
    .seal_random(aad, b"hello world!", &mut sealed_a)
    .expect("first random-nonce AEAD seal must succeed");

  let mut sealed_b = [0u8; 12 + XChaCha20Poly1305::TAG_SIZE];
  let nonce_b = aead
    .seal_random(aad, b"hello world!", &mut sealed_b)
    .expect("second random-nonce AEAD seal must succeed");

  assert_ne!(nonce_a, nonce_b, "successive random seals must not reuse a nonce");

  let mut opened = [0u8; 12];
  aead
    .decrypt(&nonce_a, aad, &sealed_a, &mut opened)
    .expect("fresh random-nonce AEAD ciphertext must authenticate");
  assert_eq!(&opened, b"hello world!");
}

#[test]
#[cfg(all(feature = "aead", feature = "os-entropy"))]
fn aead_seal_random_in_place_returns_nonce_and_tag_for_open() {
  let aad = b"header";
  let aead = random_nonce_cipher();
  let mut buffer = *b"detached";

  let (nonce, tag) = aead
    .seal_random_in_place(aad, &mut buffer)
    .expect("random-nonce detached AEAD seal must succeed");
  assert_ne!(&buffer, b"detached");

  aead
    .decrypt_in_place(&nonce, aad, &mut buffer, &tag)
    .expect("fresh random-nonce detached ciphertext must authenticate");
  assert_eq!(&buffer, b"detached");
}

#[test]
#[cfg(all(feature = "aead", feature = "os-entropy"))]
fn aead_seal_random_maps_buffer_errors_without_mutating_output() {
  let aead = random_nonce_cipher();
  let mut out = [0xA5; 3];

  let err = aead
    .seal_random(b"", b"data", &mut out)
    .expect_err("undersized random-nonce AEAD output must be rejected");

  assert_eq!(err, RandomSealError::seal(SealError::buffer()));
  assert_eq!(
    out, [0xA5; 3],
    "combined random seal must preserve encrypt() buffer-shape failure behavior"
  );
}

#[test]
#[cfg(feature = "aead")]
fn detached_aliases_match_core_behavior() {
  let nonce = Nonce96::from_bytes([0x55; Nonce96::LENGTH]);
  let aad = b"aad";
  let aead = fixture_cipher();

  let mut left = *b"detached";
  let mut right = left;

  let tag_left = aead
    .encrypt_in_place(&nonce, aad, &mut left)
    .expect("core detached AEAD seal must succeed");
  let tag_right = aead
    .encrypt_in_place_detached(&nonce, aad, &mut right)
    .expect("detached AEAD alias must seal the same input");

  assert_eq!(left, right);
  assert!(tag_left.ct_eq(&tag_right).declassify());

  aead
    .decrypt_in_place_detached(&nonce, aad, &mut right, &tag_right)
    .expect("detached AEAD alias must open its fresh ciphertext");
  assert_eq!(right, *b"detached");
}

#[test]
#[cfg(feature = "aead")]
fn aead_open_reports_buffer_and_verification_failures() {
  let nonce = Nonce96::from_bytes([0x88; Nonce96::LENGTH]);
  let aead = fixture_cipher();

  let mut sealed = [0u8; 4 + ChaCha20Poly1305::TAG_SIZE];
  aead
    .encrypt(&nonce, b"aad", b"data", &mut sealed)
    .expect("AEAD error fixture seal buffer must fit plaintext and tag");

  let mut short_out = [0u8; 3];
  assert_eq!(
    aead.decrypt(&nonce, b"aad", &sealed, &mut short_out),
    Err(OpenError::buffer())
  );

  sealed[0] ^= 1;
  let mut opened = [0xA5; 4];
  assert_eq!(
    aead.decrypt(&nonce, b"aad", &sealed, &mut opened),
    Err(OpenError::verification())
  );
  assert_eq!(
    opened, [0u8; 4],
    "combined decrypt must clear output on verification failure"
  );
}

#[test]
#[cfg(feature = "aead")]
fn aead_combined_open_accepts_empty_plaintext() {
  let nonce = Nonce96::from_bytes([0x89; Nonce96::LENGTH]);
  let aead = fixture_cipher();
  let mut sealed = [0u8; ChaCha20Poly1305::TAG_SIZE];
  let mut opened = [0u8; 0];

  aead
    .encrypt(&nonce, b"aad", b"", &mut sealed)
    .expect("AEAD must seal an empty plaintext");
  aead
    .decrypt(&nonce, b"aad", &sealed, &mut opened)
    .expect("AEAD must open its empty-plaintext ciphertext");
}

#[test]
#[cfg(feature = "aead")]
fn aead_combined_open_clears_output_after_dirty_rejection() {
  let nonce = Nonce96::from_bytes([0x8A; Nonce96::LENGTH]);
  let ciphertext_and_tag = [0x11; 4 + DirtyRejectingAead::TAG_SIZE];
  let mut opened = [0xCC; 4];

  assert_eq!(
    DirtyRejectingAead.decrypt(&nonce, b"aad", &ciphertext_and_tag, &mut opened),
    Err(OpenError::verification())
  );
  assert_eq!(opened, [0u8; 4], "combined decrypt must clear dirty rejected output");
}

#[test]
#[cfg(feature = "aead")]
fn all_aeads_clear_in_place_buffer_on_verification_failure() {
  macro_rules! assert_clears {
    ($name:literal, $cipher:expr, $nonce:expr, $tag:ty) => {{
      let cipher = $cipher;
      let nonce = $nonce;
      let mut buffer = *b"failed-open-clear";
      let tag = cipher
        .encrypt_in_place(&nonce, b"aad", &mut buffer)
        .expect(concat!($name, " failed-open fixture must seal"));
      let mut bad_tag = tag.to_bytes();
      bad_tag[0] ^= 0x80;
      let bad_tag = <$tag>::from_bytes(bad_tag);

      assert_eq!(
        cipher.decrypt_in_place(&nonce, b"aad", &mut buffer, &bad_tag),
        Err(OpenError::verification()),
        "{} must reject a forged tag",
        $name
      );
      assert!(
        buffer.iter().all(|&byte| byte == 0),
        "{} must clear the caller buffer on failed open",
        $name
      );
    }};
  }

  assert_clears!(
    "ChaCha20-Poly1305",
    ChaCha20Poly1305::new(&ChaCha20Poly1305Key::from_bytes([0x11; ChaCha20Poly1305::KEY_SIZE])),
    Nonce96::from_bytes([0x21; Nonce96::LENGTH]),
    ChaCha20Poly1305Tag
  );
  assert_clears!(
    "XChaCha20-Poly1305",
    XChaCha20Poly1305::new(&XChaCha20Poly1305Key::from_bytes([0x12; XChaCha20Poly1305::KEY_SIZE])),
    Nonce192::from_bytes([0x22; Nonce192::LENGTH]),
    XChaCha20Poly1305Tag
  );
  assert_clears!(
    "AES-128-GCM",
    Aes128Gcm::new(&Aes128GcmKey::from_bytes([0x13; Aes128Gcm::KEY_SIZE])),
    Nonce96::from_bytes([0x23; Nonce96::LENGTH]),
    Aes128GcmTag
  );
  assert_clears!(
    "AES-256-GCM",
    Aes256Gcm::new(&Aes256GcmKey::from_bytes([0x14; Aes256Gcm::KEY_SIZE])),
    Nonce96::from_bytes([0x24; Nonce96::LENGTH]),
    Aes256GcmTag
  );
  assert_clears!(
    "AES-128-GCM-SIV",
    Aes128GcmSiv::new(&Aes128GcmSivKey::from_bytes([0x15; Aes128GcmSiv::KEY_SIZE])),
    Nonce96::from_bytes([0x25; Nonce96::LENGTH]),
    Aes128GcmSivTag
  );
  assert_clears!(
    "AES-256-GCM-SIV",
    Aes256GcmSiv::new(&Aes256GcmSivKey::from_bytes([0x16; Aes256GcmSiv::KEY_SIZE])),
    Nonce96::from_bytes([0x26; Nonce96::LENGTH]),
    Aes256GcmSivTag
  );
  assert_clears!(
    "AEGIS-256",
    Aegis256::new(&Aegis256Key::from_bytes([0x17; Aegis256::KEY_SIZE])),
    Nonce256::from_bytes([0x27; Nonce256::LENGTH]),
    Aegis256Tag
  );
  assert_clears!(
    "Ascon-AEAD128",
    AsconAead128::new(&AsconAead128Key::from_bytes([0x18; AsconAead128::KEY_SIZE])),
    Nonce128::from_bytes([0x28; Nonce128::LENGTH]),
    AsconAead128Tag
  );
}

#[test]
#[cfg(feature = "aead")]
fn aead_length_helpers_reject_invalid_sizes() {
  assert_eq!(
    ChaCha20Poly1305::ciphertext_len(5).expect("five-byte plaintext length must fit ChaCha20-Poly1305"),
    21
  );
  assert_eq!(
    ChaCha20Poly1305::plaintext_len(21).expect("21-byte ciphertext length must include a full tag"),
    5
  );
  assert_eq!(ChaCha20Poly1305::plaintext_len(15), Err(AeadBufferError::new()));
  // `Vec<u8>` and `[u8]` hold at most `isize::MAX` bytes, so the allocating seal helpers
  // must reject a larger output instead of panicking in the allocation (32-bit targets).
  let largest = isize::MAX.cast_unsigned();
  let fits = largest.strict_sub(ChaCha20Poly1305::TAG_SIZE);
  assert_eq!(ChaCha20Poly1305::ciphertext_len(fits), Ok(largest));
  assert_eq!(
    ChaCha20Poly1305::ciphertext_len(fits.strict_add(1)),
    Err(AeadBufferError::new())
  );
}
