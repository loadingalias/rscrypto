//! Authenticated encryption with associated data traits.
//!
//! The core contract mirrors the rest of rscrypto:
//! explicit typed construction, byte-slice inputs, caller-provided output
//! buffers, and opaque verification failures.

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};
use core::{
  fmt::Debug,
  mem::{DropGuard, MaybeUninit},
};

#[cfg(feature = "os-entropy")]
use crate::aead::RandomSealError;
use crate::aead::{AeadBufferError, AeadNonce, OpenError, SealError};

/// Zero-sized capability proving that a call came through a crate-owned nonce
/// issuer or the explicit expert extension.
#[doc(hidden)]
#[derive(Debug)]
pub struct SealToken(());

impl SealToken {
  const fn new() -> Self {
    Self(())
  }
}

/// An AEAD whose nonce policy permits independent, uniformly random nonces.
///
/// Implement this trait only if the algorithm permits random nonces within its documented per-key limits.
/// The `os-entropy` feature enables the random sealing methods.
#[diagnostic::on_unimplemented(
  message = "`{Self}` does not support random-nonce sealing",
  note = "Use `ChaCha20Poly1305SealingKey` for ChaCha20-Poly1305 or `XChaCha20Poly1305` for random nonces."
)]
pub trait RandomNonceAead: Aead {}

/// Authenticated encryption with associated data.
///
/// The in-place methods mutate the payload buffer and return or consume the tag
/// separately. Combined ciphertext-plus-tag helpers are layered on top through
/// caller-provided output buffers so the trait remains `no_std` and `no_alloc`
/// friendly.
///
/// # Examples
///
/// ```
/// # #[cfg(all(feature = "xchacha20poly1305", feature = "os-entropy"))]
/// # {
/// use rscrypto::{Aead, XChaCha20Poly1305, XChaCha20Poly1305Key};
///
/// let key = XChaCha20Poly1305Key::try_random()?;
/// let cipher = XChaCha20Poly1305::new(&key);
///
/// // In-place encrypt with a fresh nonce and detached tag.
/// let mut buf = *b"hello";
/// let (nonce, tag) = cipher.seal_random_in_place(b"aad", &mut buf)?;
///
/// // In-place decrypt.
/// cipher.decrypt_in_place(&nonce, b"aad", &mut buf, &tag)?;
/// assert_eq!(&buf, b"hello");
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait Aead {
  /// Key size in bytes.
  const KEY_SIZE: usize;

  /// Nonce size in bytes.
  const NONCE_SIZE: usize;

  /// Authentication tag size in bytes.
  const TAG_SIZE: usize;

  /// Algorithm-specific key wrapper.
  type Key;

  /// Algorithm-specific nonce wrapper.
  type Nonce: AeadNonce;

  /// Algorithm-specific tag wrapper.
  type Tag: Copy + Debug + AsRef<[u8]>;

  /// Construct a new AEAD instance from `key`.
  #[must_use]
  fn new(key: &Self::Key) -> Self;

  /// Rebuild a typed tag from raw tag bytes.
  ///
  /// Implementations must reject slices whose length is not exactly
  /// [`TAG_SIZE`](Self::TAG_SIZE).
  fn tag_from_slice(bytes: &[u8]) -> Result<Self::Tag, AeadBufferError>;

  /// Internal sealing primitive used by fresh-nonce and expert APIs.
  #[doc(hidden)]
  fn __encrypt_in_place_with_nonce(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffer: &mut [u8],
    token: SealToken,
  ) -> Result<Self::Tag, SealError>;

  /// Encrypt `plaintext` into `out` as `ciphertext || tag` with a fresh random nonce.
  ///
  /// Observe the algorithm's per-key limit for random nonces.
  /// Store or transmit the returned nonce with the ciphertext for [`decrypt`](Self::decrypt).
  ///
  /// # Example
  ///
  /// ```
  /// # #[cfg(feature = "xchacha20poly1305")]
  /// # {
  /// use rscrypto::{Aead, XChaCha20Poly1305, XChaCha20Poly1305Key};
  ///
  /// let key = XChaCha20Poly1305Key::try_random()?;
  /// let cipher = XChaCha20Poly1305::new(&key);
  /// let mut sealed = [0u8; 4 + XChaCha20Poly1305::TAG_SIZE];
  /// let nonce = cipher.seal_random(b"header", b"data", &mut sealed)?;
  /// let mut opened = [0u8; 4];
  /// cipher.decrypt(&nonce, b"header", &sealed, &mut opened)?;
  /// assert_eq!(&opened, b"data");
  /// # }
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  ///
  /// # Errors
  ///
  /// Returns [`RandomSealError`] if the operating-system entropy source fails,
  /// `out.len()` does not match `plaintext.len() + TAG_SIZE`, that addition
  /// overflows, or the input exceeds the algorithm's supported length bound.
  #[cfg(feature = "os-entropy")]
  #[cfg_attr(docsrs, doc(cfg(feature = "os-entropy")))]
  #[inline]
  fn seal_random(&self, aad: &[u8], plaintext: &[u8], out: &mut [u8]) -> Result<Self::Nonce, RandomSealError>
  where
    Self: RandomNonceAead,
  {
    let nonce = Self::Nonce::try_random()?;
    AeadWithNonce::encrypt(self, &nonce, aad, plaintext, out)?;
    Ok(nonce)
  }

  /// Allocate `ciphertext || tag`, encrypt `plaintext` into it with a fresh random nonce, and
  /// return both values.
  ///
  /// Prefer the caller-buffer [`seal_random`](Self::seal_random) API for
  /// allocation-free paths. This helper exists for application layers that
  /// already own an allocator and want the common AEAD one-shot shape.
  ///
  /// # Errors
  ///
  /// Returns [`RandomSealError`] if nonce generation fails, the output length
  /// exceeds `isize::MAX`, or sealing fails.
  #[cfg(all(feature = "alloc", feature = "os-entropy"))]
  #[cfg_attr(docsrs, doc(cfg(all(feature = "alloc", feature = "os-entropy"))))]
  #[inline]
  fn seal_random_to_vec(&self, aad: &[u8], plaintext: &[u8]) -> Result<(Self::Nonce, Vec<u8>), RandomSealError>
  where
    Self: RandomNonceAead,
  {
    let len = Self::ciphertext_len(plaintext.len()).map_err(SealError::from)?;
    let mut out = DropGuard::new(vec![0u8; len], |mut out| super::ct::zeroize(&mut out));
    let nonce = self.seal_random(aad, plaintext, &mut out)?;
    Ok((nonce, DropGuard::dismiss(out)))
  }

  /// Encrypt `buffer` in place with a fresh random nonce and return the nonce and detached tag.
  ///
  /// The returned nonce must be stored or transmitted alongside the ciphertext
  /// and supplied to [`decrypt_in_place`](Self::decrypt_in_place).
  ///
  /// # Errors
  ///
  /// Returns [`RandomSealError`] if the operating-system entropy source fails
  /// or the input exceeds the algorithm's supported length bound.
  #[cfg(feature = "os-entropy")]
  #[cfg_attr(docsrs, doc(cfg(feature = "os-entropy")))]
  #[inline]
  fn seal_random_in_place(&self, aad: &[u8], buffer: &mut [u8]) -> Result<(Self::Nonce, Self::Tag), RandomSealError>
  where
    Self: RandomNonceAead,
  {
    let nonce = Self::Nonce::try_random()?;
    let tag = self.__encrypt_in_place_with_nonce(&nonce, aad, buffer, SealToken::new())?;
    Ok((nonce, tag))
  }

  /// Decrypt `buffer` in place and verify the detached authentication tag.
  ///
  /// # Errors
  ///
  /// Returns [`OpenError`] when authentication fails or the input exceeds the
  /// algorithm's supported length bound.
  fn decrypt_in_place(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffer: &mut [u8],
    tag: &Self::Tag,
  ) -> Result<(), OpenError>;

  /// Alias for [`decrypt_in_place`](Self::decrypt_in_place).
  #[inline]
  fn decrypt_in_place_detached(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffer: &mut [u8],
    tag: &Self::Tag,
  ) -> Result<(), OpenError> {
    self.decrypt_in_place(nonce, aad, buffer, tag)
  }

  /// Return the required combined ciphertext-plus-tag length.
  ///
  /// # Errors
  ///
  /// Returns [`AeadBufferError`] if the length exceeds `isize::MAX`, the
  /// largest length that a byte buffer can have.
  #[inline]
  fn ciphertext_len(plaintext_len: usize) -> Result<usize, AeadBufferError> {
    plaintext_len
      .checked_add(Self::TAG_SIZE)
      .filter(|len| *len <= isize::MAX.cast_unsigned())
      .ok_or_else(AeadBufferError::new)
  }

  /// Return the plaintext length contained in a combined ciphertext-plus-tag.
  ///
  /// # Errors
  ///
  /// Returns [`AeadBufferError`] if `ciphertext_and_tag_len` is smaller than
  /// [`TAG_SIZE`](Self::TAG_SIZE).
  #[inline]
  fn plaintext_len(ciphertext_and_tag_len: usize) -> Result<usize, AeadBufferError> {
    if ciphertext_and_tag_len < Self::TAG_SIZE {
      return Err(AeadBufferError::new());
    }

    Ok(ciphertext_and_tag_len.strict_sub(Self::TAG_SIZE))
  }

  /// Decrypt a combined `ciphertext || tag` into `out`.
  ///
  /// # Errors
  ///
  /// Returns [`OpenError`] if the input is malformed, `out` has the wrong
  /// length, or authentication fails.
  #[inline]
  fn decrypt(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    ciphertext_and_tag: &[u8],
    out: &mut [u8],
  ) -> Result<(), OpenError> {
    let plaintext_len = Self::plaintext_len(ciphertext_and_tag.len())?;
    if out.len() != plaintext_len {
      return Err(OpenError::buffer());
    }

    let (ciphertext, tag_bytes) = ciphertext_and_tag.split_at(plaintext_len);
    out.copy_from_slice(ciphertext);
    let tag = Self::tag_from_slice(tag_bytes)?;
    if let Err(e) = self.decrypt_in_place(nonce, aad, out, &tag) {
      super::ct::zeroize(out);
      return Err(e);
    }
    Ok(())
  }

  /// Allocate plaintext output and decrypt a combined `ciphertext || tag`.
  ///
  /// # Errors
  ///
  /// Returns [`OpenError`] if the input is malformed or authentication fails.
  /// The allocated plaintext buffer is cleared on error or unwind.
  #[cfg(feature = "alloc")]
  #[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
  #[inline]
  fn decrypt_to_vec(&self, nonce: &Self::Nonce, aad: &[u8], ciphertext_and_tag: &[u8]) -> Result<Vec<u8>, OpenError> {
    let len = Self::plaintext_len(ciphertext_and_tag.len())?;
    let mut out = DropGuard::new(vec![0u8; len], |mut out| super::ct::zeroize(&mut out));
    self.decrypt(nonce, aad, ciphertext_and_tag, &mut out)?;
    Ok(DropGuard::dismiss(out))
  }
}

/// A validated, disjoint source and destination for a crate-owned direct transform.
/// Only the public seal and authenticated-open methods construct this capability.
pub struct DirectBuffers<'input, 'out> {
  pub(crate) input: &'input [u8],
  pub(crate) out: &'out mut [MaybeUninit<u8>],
}

impl Debug for DirectBuffers<'_, '_> {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("DirectBuffers")
      .field("input_len", &self.input.len())
      .field("output_len", &self.out.len())
      .finish()
  }
}

/// Private implementation contract for direct output.
///
/// # Safety
///
/// A transform must initialize every output byte before it returns. It must never
/// deinitialize any byte, including on unwind. It must authenticate the same payload it transforms.
pub unsafe trait DirectKernel: Aead {
  fn valid_direct_lengths(aad_len: usize, text_len: usize) -> bool;
  fn direct_tags_equal(computed: &Self::Tag, supplied: &Self::Tag) -> super::ct::CtDecision;
  fn transform_direct<const OPEN: bool>(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffers: DirectBuffers<'_, '_>,
  ) -> Self::Tag;
}

/// Authenticated encryption from one immutable slice into a separate, equally sized destination.
///
/// AEGIS-256 and XChaCha20-Poly1305 support this capability without allocation.
/// Use [`AeadWithNonce::encrypt_into`] to seal with a protocol-defined unique nonce.
/// Both directions take associated data and keep the tag separate from the payload.
///
/// ```
/// # #[cfg(feature = "aegis256")]
/// # {
/// use core::mem::MaybeUninit;
/// use rscrypto::{AeadDirect, Aegis256, Aegis256Key, aead::{Nonce256, expert::AeadWithNonce}};
///
/// let cipher = Aegis256::new(&Aegis256Key::from_bytes([0x42; 32]));
/// // The protocol uses this nonce once under this key.
/// let nonce = Nonce256::from_bytes([0x19; 32]);
/// let plaintext = b"record";
/// let mut ciphertext = [MaybeUninit::uninit(); 6];
/// let (tag, sealed) = cipher.encrypt_into_uninit(&nonce, b"header", plaintext, &mut ciphertext)?;
/// let mut destination = [MaybeUninit::uninit(); 6];
/// let opened = cipher.decrypt_into_uninit(&nonce, b"header", sealed, &tag, &mut destination)?;
/// assert_eq!(opened, plaintext);
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait AeadDirect: Aead + DirectKernel {
  /// Open immutable ciphertext directly into initialized storage.
  ///
  /// # Errors
  ///
  /// A public length error leaves `out` untouched. Authentication failure clears all of `out`.
  #[inline]
  fn decrypt_into(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    ciphertext: &[u8],
    tag: &Self::Tag,
    out: &mut [u8],
  ) -> Result<(), OpenError> {
    // SAFETY: only crate-owned direct kernels can run here. They never deinitialize bytes.
    self
      .decrypt_into_uninit(nonce, aad, ciphertext, tag, unsafe { as_uninit(out) })
      .map(|_| ())
  }

  /// Open directly into spare capacity. The returned plaintext borrows the complete destination.
  ///
  /// # Errors
  ///
  /// A public length error leaves storage untouched. Authentication failure clears provisional plaintext.
  #[inline]
  fn decrypt_into_uninit<'out>(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    ciphertext: &[u8],
    tag: &Self::Tag,
    out: &'out mut [MaybeUninit<u8>],
  ) -> Result<&'out mut [u8], OpenError> {
    if out.len() != ciphertext.len() {
      return Err(OpenError::buffer());
    }
    if !Self::valid_direct_lengths(aad.len(), ciphertext.len()) {
      return Err(OpenError::too_large());
    }
    super::ct::with_data_independent_timing(|| {
      let mut guard = DropGuard::new(out, super::ct::zeroize_uninit);
      let expected = self.transform_direct::<true>(
        nonce,
        aad,
        DirectBuffers {
          input: ciphertext,
          out: &mut guard,
        },
      );
      if !Self::direct_tags_equal(&expected, tag).declassify() {
        return Err(OpenError::verification());
      }
      // SAFETY: DirectKernel initialized the entire destination and its tag matched.
      Ok(unsafe { DropGuard::dismiss(guard).assume_init_mut() })
    })
  }
}

impl<T: DirectKernel> AeadDirect for T {}

/// # Safety
///
/// The caller must keep every byte initialized for the duration of this reborrow, including on unwind.
#[inline]
unsafe fn as_uninit(out: &mut [u8]) -> &mut [MaybeUninit<u8>] {
  // SAFETY: MaybeUninit<u8> has the same layout as u8. The reborrow keeps the allocation and length.
  unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len()) }
}

/// AEAD over one message held in ordered slices: gather encryption from plaintext
/// slices, and in-place decryption across ciphertext segments.
///
/// Slice boundaries do not change the message, counter sequence, padding, or tag.
/// AES-128-GCM, AES-256-GCM, and ChaCha20-Poly1305 implement this capability.
/// Encryption can copy plaintext into the output and encrypt it there, so the
/// output can hold plaintext until the call returns. A failed seal leaves none
/// of it there. The core operations need no allocation.
///
/// ```
/// # #[cfg(feature = "aes-gcm")]
/// # {
/// use rscrypto::{AeadGather, Aes128Gcm, Aes128GcmKey, aead::NonceCounter};
///
/// let cipher = Aes128Gcm::new(&Aes128GcmKey::from_bytes([0x42; 16]));
/// let mut nonces = NonceCounter::<Aes128Gcm>::new(*b"sess");
/// let mut ciphertext = [0; 5];
/// let (nonce, tag) = nonces.encrypt_gather(
///     &cipher, b"header", [b"he".as_slice(), b"llo".as_slice()], &mut ciphertext,
/// )?;
/// let (first, second) = ciphertext.split_at_mut(3);
/// cipher.decrypt_in_place_segments(&nonce, b"header", &mut [first, second], &tag)?;
/// assert_eq!(&ciphertext, b"hello");
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait AeadGather: Aead {
  /// Internal public-length validation before output allocation or mutation.
  #[doc(hidden)]
  fn __validate_gather_lengths(aad_len: usize, plaintext_len: usize) -> Result<(), SealError>;

  /// Internal gather encryption used by fresh-nonce and expert APIs.
  #[doc(hidden)]
  fn __encrypt_gather_with_nonce<'input, 'output>(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    plaintext: impl IntoIterator<Item = &'input [u8]>,
    out: &'output mut [MaybeUninit<u8>],
    token: SealToken,
  ) -> Result<(Self::Tag, &'output mut [u8]), SealError>;

  /// Internal segmented decryption behind [`decrypt_in_place_segments`](Self::decrypt_in_place_segments).
  #[doc(hidden)]
  fn __decrypt_segments_in_place(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    segments: &mut [&mut [u8]],
    tag: &Self::Tag,
  ) -> Result<(), OpenError>;

  /// Decrypt one ciphertext in place across ordered segments and verify its detached tag.
  ///
  /// The ciphertext is the concatenation of `segments`, and each segment receives
  /// its own plaintext. Segment boundaries do not change the message, counter
  /// sequence, padding, or tag. Empty segments are allowed. Like gather
  /// encryption, the call runs inside one data-independent-timing scope.
  ///
  /// # Errors
  ///
  /// Returns [`OpenError`] when authentication fails or the total length exceeds
  /// the algorithm's supported bound. A failed tag check zeroes every segment.
  /// Length rejection leaves every segment unchanged.
  #[inline]
  fn decrypt_in_place_segments(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    segments: &mut [&mut [u8]],
    tag: &Self::Tag,
  ) -> Result<(), OpenError> {
    super::ct::with_data_independent_timing(|| self.__decrypt_segments_in_place(nonce, aad, segments, tag))
  }

  /// Encrypt ordered plaintext slices with a fresh random nonce.
  ///
  /// `out` holds ciphertext only. Its length must equal the sum of the slice
  /// lengths. The returned nonce and detached tag must accompany the ciphertext.
  /// Empty slices are allowed, including an empty iterator for an empty message.
  ///
  /// # Errors
  ///
  /// Returns [`RandomSealError`] if nonce generation fails, an input length is
  /// unsupported, or the output length differs from the plaintext length.
  /// Entropy or input-limit rejection leaves `out` unchanged. A slice-length
  /// mismatch clears `out`, including any ciphertext already written.
  #[cfg(feature = "os-entropy")]
  #[cfg_attr(docsrs, doc(cfg(feature = "os-entropy")))]
  #[inline]
  fn seal_random_gather<'input>(
    &self,
    aad: &[u8],
    plaintext: impl IntoIterator<Item = &'input [u8]>,
    out: &mut [u8],
  ) -> Result<(Self::Nonce, Self::Tag), RandomSealError>
  where
    Self: RandomNonceAead,
  {
    let nonce = Self::Nonce::try_random()?;
    let tag = AeadWithNonce::encrypt_gather(self, &nonce, aad, plaintext, out)?;
    Ok((nonce, tag))
  }
}

struct InitializedGatherOutput<'a> {
  storage: &'a mut [MaybeUninit<u8>],
  complete: bool,
}

impl Drop for InitializedGatherOutput<'_> {
  fn drop(&mut self) {
    if !self.complete {
      super::ct::zeroize_uninit(self.storage);
    }
  }
}

/// Expert extension for protocols that define their own nonce derivation.
///
/// Import this trait explicitly from `rscrypto::aead::expert` only when the
/// protocol, persistent state, or test vector guarantees nonce uniqueness.
/// Reusing a nonce with the same key can destroy confidentiality and
/// authenticity.
pub trait AeadWithNonce: Aead {
  /// Seal an immutable plaintext directly into `out` and return its detached tag.
  /// The caller must supply a unique nonce for this key.
  ///
  /// # Errors
  ///
  /// A length mismatch or algorithm limit error leaves the destination untouched.
  #[inline]
  fn encrypt_into(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    plaintext: &[u8],
    out: &mut [u8],
  ) -> Result<Self::Tag, SealError>
  where
    Self: AeadDirect,
  {
    // SAFETY: only crate-owned direct kernels can run here. They never deinitialize bytes.
    self
      .encrypt_into_uninit(nonce, aad, plaintext, unsafe { as_uninit(out) })
      .map(|(tag, _)| tag)
  }

  /// Seal directly into spare capacity and return the detached tag and initialized ciphertext.
  /// The caller must supply a unique nonce for this key.
  ///
  /// # Errors
  ///
  /// A length mismatch or algorithm limit error leaves the destination untouched.
  #[inline]
  fn encrypt_into_uninit<'out>(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    plaintext: &[u8],
    out: &'out mut [MaybeUninit<u8>],
  ) -> Result<(Self::Tag, &'out mut [u8]), SealError>
  where
    Self: AeadDirect,
  {
    if out.len() != plaintext.len() {
      return Err(SealError::buffer());
    }
    if !Self::valid_direct_lengths(aad.len(), plaintext.len()) {
      return Err(SealError::too_large());
    }
    let tag = super::ct::with_data_independent_timing(|| {
      self.transform_direct::<false>(nonce, aad, DirectBuffers { input: plaintext, out })
    });
    // SAFETY: DirectKernel initialized the entire destination.
    Ok((tag, unsafe { out.assume_init_mut() }))
  }

  /// Encrypt ordered plaintext slices with a caller-supplied nonce.
  ///
  /// `out` holds ciphertext only; the tag is returned separately. The complete
  /// plaintext is the concatenation of the slices, including empty slices.
  /// A partial cipher block carries across slice boundaries without padding.
  ///
  /// # Errors
  ///
  /// Returns [`SealError`] if an input length is unsupported or `out.len()`
  /// differs from the sum of the slice lengths. Input-limit rejection leaves
  /// `out` unchanged. A slice-length mismatch clears the complete output.
  #[inline]
  fn encrypt_gather<'input>(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    plaintext: impl IntoIterator<Item = &'input [u8]>,
    out: &mut [u8],
  ) -> Result<Self::Tag, SealError>
  where
    Self: AeadGather,
  {
    Self::__validate_gather_lengths(aad.len(), out.len())?;
    let ptr = out.as_mut_ptr();
    let len = out.len();
    // SAFETY: MaybeUninit<u8> has the size and alignment of u8. The exclusive
    // borrow covers the same allocation. The guard restores initialization on
    // error or unwind even if a safe external implementation deinitializes it.
    // Success requires a valid initialized slice covering this exact allocation.
    let storage = unsafe { core::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), len) };
    let mut output = InitializedGatherOutput {
      storage,
      complete: false,
    };
    let (tag, initialized) = self.encrypt_gather_uninit(nonce, aad, plaintext, output.storage)?;
    if initialized.as_mut_ptr() != ptr || initialized.len() != len {
      return Err(SealError::buffer());
    }
    output.complete = true;
    Ok(tag)
  }

  /// Encrypt ordered plaintext slices into possibly uninitialized storage.
  ///
  /// This supports caller-owned storage such as `Vec::spare_capacity_mut()`
  /// without first initializing it. On success the returned slice covers the
  /// complete initialized ciphertext; the detached tag is returned separately.
  /// The storage length must equal the plaintext length.
  /// The caller must still guarantee nonce uniqueness for the key.
  ///
  /// # Errors
  ///
  /// Returns [`SealError`] for the same conditions as [`encrypt_gather`](Self::encrypt_gather).
  /// Input-limit rejection leaves storage unchanged. A slice-length mismatch
  /// initializes the complete output to zero before returning an error.
  #[inline]
  fn encrypt_gather_uninit<'input, 'output>(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    plaintext: impl IntoIterator<Item = &'input [u8]>,
    out: &'output mut [MaybeUninit<u8>],
  ) -> Result<(Self::Tag, &'output mut [u8]), SealError>
  where
    Self: AeadGather,
  {
    super::ct::with_data_independent_timing(|| {
      self.__encrypt_gather_with_nonce(nonce, aad, plaintext, out, SealToken::new())
    })
  }

  /// Append gathered ciphertext to `out` and return its detached tag.
  ///
  /// `plaintext_len` is the sum of the input slice lengths. Existing output
  /// bytes are preserved. New ciphertext is written directly into spare capacity.
  /// The vector grows only after the complete ciphertext is initialized.
  ///
  /// # Errors
  ///
  /// Returns [`SealError`] if the resulting vector length exceeds `isize::MAX`, the input exceeds its
  /// supported bound, or the slice lengths differ from `plaintext_len`.
  /// On error the vector keeps its original length and existing bytes.
  #[cfg(feature = "alloc")]
  #[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
  #[inline]
  fn encrypt_gather_append<'input>(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    plaintext: impl IntoIterator<Item = &'input [u8]>,
    plaintext_len: usize,
    out: &mut Vec<u8>,
  ) -> Result<Self::Tag, SealError>
  where
    Self: AeadGather,
  {
    let end = out
      .len()
      .checked_add(plaintext_len)
      .filter(|end| *end <= isize::MAX.cast_unsigned())
      .ok_or_else(SealError::buffer)?;
    Self::__validate_gather_lengths(aad.len(), plaintext_len)?;
    out.reserve(plaintext_len);
    let spare = &mut out.spare_capacity_mut()[..plaintext_len];
    let expected = spare.as_ptr().cast::<u8>();
    let (tag, initialized) = self.encrypt_gather_uninit(nonce, aad, plaintext, spare)?;
    // A third-party implementation of this safe trait can return another slice.
    // Establish the initialized allocation and full length before extending Vec.
    if initialized.as_ptr() != expected || initialized.len() != plaintext_len {
      return Err(SealError::buffer());
    }
    // SAFETY: the returned initialized slice covers exactly the reserved tail
    // of this vector, as checked above. Existing bytes and allocation are intact.
    unsafe { out.set_len(end) };
    Ok(tag)
  }

  /// Encrypt `buffer` in place with a caller-supplied nonce.
  ///
  /// # Errors
  ///
  /// Returns [`SealError`] if the input exceeds the algorithm's supported
  /// length bound.
  #[inline]
  fn encrypt_in_place(&self, nonce: &Self::Nonce, aad: &[u8], buffer: &mut [u8]) -> Result<Self::Tag, SealError> {
    self.__encrypt_in_place_with_nonce(nonce, aad, buffer, SealToken::new())
  }

  /// Alias for [`encrypt_in_place`](Self::encrypt_in_place).
  #[inline]
  fn encrypt_in_place_detached(
    &self,
    nonce: &Self::Nonce,
    aad: &[u8],
    buffer: &mut [u8],
  ) -> Result<Self::Tag, SealError> {
    self.encrypt_in_place(nonce, aad, buffer)
  }

  /// Encrypt `plaintext` into `out` as `ciphertext || tag` with a caller-supplied nonce.
  ///
  /// # Errors
  ///
  /// Returns [`SealError`] if `out.len()` does not match `plaintext.len() +
  /// TAG_SIZE`, that addition overflows, or the input exceeds the algorithm's
  /// supported length bound.
  #[inline]
  fn encrypt(&self, nonce: &Self::Nonce, aad: &[u8], plaintext: &[u8], out: &mut [u8]) -> Result<(), SealError> {
    let expected = Self::ciphertext_len(plaintext.len()).map_err(SealError::from)?;
    if out.len() != expected {
      return Err(SealError::buffer());
    }

    let (ciphertext, tag_out) = out.split_at_mut(plaintext.len());
    ciphertext.copy_from_slice(plaintext);
    let tag = match self.encrypt_in_place(nonce, aad, ciphertext) {
      Ok(tag) => tag,
      Err(err) => {
        super::ct::zeroize(out);
        return Err(err);
      }
    };
    tag_out.copy_from_slice(tag.as_ref());
    Ok(())
  }

  /// Allocate `ciphertext || tag` and encrypt with a caller-supplied nonce.
  ///
  /// # Errors
  ///
  /// Returns [`SealError`] if length calculation fails or encryption fails.
  #[cfg(feature = "alloc")]
  #[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
  #[inline]
  fn encrypt_to_vec(&self, nonce: &Self::Nonce, aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, SealError> {
    let len = Self::ciphertext_len(plaintext.len()).map_err(SealError::from)?;
    let mut out = DropGuard::new(vec![0u8; len], |mut out| super::ct::zeroize(&mut out));
    self.encrypt(nonce, aad, plaintext, &mut out)?;
    Ok(DropGuard::dismiss(out))
  }
}

impl<T: Aead + ?Sized> AeadWithNonce for T {}
