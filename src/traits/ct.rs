//! Secret-handling utilities for cryptographic operations.

/// Opaque result of a content-independent cryptographic comparison.
///
/// Safe code can obtain a decision only from a semantic owner such as a key,
/// shared secret, or authentication tag. The private representation prevents
/// implicit conversion or inspection; [`declassify`](Self::declassify) is the
/// single explicit boundary that exposes the equality result as a `bool`.
///
/// `CtDecision` preserves the source-level comparison structure. Constant-time
/// claims still depend on the exact compiler, target, features, and generated
/// binary covered by the release evidence in `ct.toml`.
#[must_use = "a cryptographic comparison decision must be composed or explicitly declassified"]
pub struct CtDecision {
  mask: u8,
}

impl core::fmt::Debug for CtDecision {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.write_str("CtDecision(..)")
  }
}

impl CtDecision {
  const TRUE_MASK: u8 = u8::MAX;

  #[cfg(any(
    test,
    feature = "aegis256",
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "argon2",
    feature = "ascon-aead",
    feature = "blake3",
    feature = "chacha20poly1305",
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    feature = "ed25519",
    feature = "hmac",
    feature = "hmac-sha3",
    feature = "kmac",
    feature = "ml-dsa",
    feature = "ml-kem",
    feature = "p256-ecdh",
    feature = "p384-ecdh",
    feature = "poly1305",
    feature = "rsa",
    feature = "scrypt",
    feature = "x25519",
    feature = "xchacha20poly1305"
  ))]
  #[inline(always)]
  const fn from_difference(difference: u64) -> Self {
    let nonzero = ((difference | difference.wrapping_neg()) >> 63) as u8;
    Self {
      mask: nonzero.wrapping_sub(1),
    }
  }

  /// Expose the comparison result as a branchable boolean.
  ///
  /// Call this only at the semantic boundary where revealing equality is
  /// intended. Declassification consumes the decision so the opaque value
  /// cannot accidentally be reused after that boundary.
  #[inline(always)]
  #[must_use]
  pub const fn declassify(self) -> bool {
    self.mask == Self::TRUE_MASK
  }

  #[cfg(any(feature = "ed25519", feature = "kmac", feature = "rsa"))]
  #[inline(always)]
  pub(crate) const fn into_u8(self) -> u8 {
    self.mask & 1
  }

  #[cfg(feature = "ml-kem")]
  #[inline(always)]
  pub(crate) const fn into_mask(self) -> u8 {
    self.mask
  }
}

impl core::ops::BitAnd for CtDecision {
  type Output = Self;

  #[inline(always)]
  fn bitand(self, rhs: Self) -> Self::Output {
    Self {
      mask: self.mask & rhs.mask,
    }
  }
}

impl core::ops::BitOr for CtDecision {
  type Output = Self;

  #[inline(always)]
  fn bitor(self, rhs: Self) -> Self::Output {
    Self {
      mask: self.mask | rhs.mask,
    }
  }
}

impl core::ops::Not for CtDecision {
  type Output = Self;

  #[inline(always)]
  fn not(self) -> Self::Output {
    Self {
      mask: self.mask ^ Self::TRUE_MASK,
    }
  }
}

#[cfg(any(
  test,
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "argon2",
  feature = "ascon-aead",
  feature = "blake3",
  feature = "chacha20poly1305",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "hmac",
  feature = "hmac-sha3",
  feature = "kmac",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  feature = "rsa",
  feature = "scrypt",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
mod barrier {
  /// A machine word that [`opaque`] can hold in a register.
  pub(crate) trait Word: Copy + core::ops::BitAnd<Output = Self> + core::ops::BitXor<Output = Self> {
    /// See [`opaque`].
    fn opaque(self) -> Self;
  }

  /// Hold `$value` in one register through an empty `asm!`. A target without stable `asm!` uses
  /// `black_box`, and Miri, which runs no `asm!`, passes the value through.
  macro_rules! register_barrier {
    ($value:expr, $x86_class:ident $x86:literal, $aarch64:literal) => {
      cfg_select! {
        miri => $value,
        not(any(
          target_arch = "x86_64",
          target_arch = "aarch64",
          target_arch = "arm",
          target_arch = "riscv32",
          target_arch = "riscv64",
          target_arch = "powerpc64",
          target_arch = "s390x"
        )) => core::hint::black_box($value),
        _ => {{
          let mut value = $value;
          // SAFETY: the assembly is a comment that names one register. It leaves the register and the
          // flags unchanged, touches no memory or stack, and needs no CPU extension.
          unsafe {
            cfg_select! {
              target_arch = "x86_64" => {
                core::arch::asm!($x86, inout($x86_class) value, options(pure, nomem, nostack, preserves_flags))
              }
              target_arch = "aarch64" => {
                core::arch::asm!($aarch64, inout(reg) value, options(pure, nomem, nostack, preserves_flags))
              }
              _ => core::arch::asm!("/* {0} */", inout(reg) value, options(pure, nomem, nostack, preserves_flags)),
            }
          }
          value
        }}
      }
    };
  }

  impl Word for u8 {
    #[inline(always)]
    fn opaque(self) -> Self {
      register_barrier!(self, reg_byte "/* {0} */", "/* {0:w} */")
    }
  }

  impl Word for u32 {
    #[inline(always)]
    fn opaque(self) -> Self {
      register_barrier!(self, reg "/* {0:e} */", "/* {0:w} */")
    }
  }

  impl Word for u64 {
    #[inline(always)]
    fn opaque(self) -> Self {
      cfg_select! {
        all(any(target_arch = "arm", target_arch = "riscv32"), not(miri)) => {{
          // A 32-bit register holds each half.
          let [b0, b1, b2, b3, b4, b5, b6, b7] = self.to_le_bytes();
          let low = u32::from_le_bytes([b0, b1, b2, b3]).opaque();
          let high = u32::from_le_bytes([b4, b5, b6, b7]).opaque();
          u64::from(low) | (u64::from(high) << 32)
        }}
        _ => register_barrier!(self, reg "/* {0} */", "/* {0} */"),
      }
    }
  }

  impl Word for usize {
    #[inline(always)]
    fn opaque(self) -> Self {
      register_barrier!(self, reg "/* {0} */", "/* {0} */")
    }
  }

  /// Return `value` unchanged, but opaque to the optimizer.
  ///
  /// An empty `asm!` holds the value in a register, so LLVM cannot relate the output to the input. A
  /// mask that passes through it stays bitwise arithmetic: LLVM cannot turn it into a branch, a
  /// conditional load, or an early exit, and the value does not pass through memory as it does with
  /// `black_box`. WASM has no stable `asm!` and uses `black_box`, which stores the value in linear
  /// memory (owner decision, 2026-12-02). Miri passes the value through. Source shape is not a
  /// constant-time guarantee: `ct.toml` owns each claim and its binary evidence.
  #[inline(always)]
  pub(crate) fn opaque<T: Word>(value: T) -> T {
    value.opaque()
  }

  /// Return `right` when `mask` is all ones and `left` when it is zero.
  #[cfg(any(
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    all(
      feature = "p256-ecdh",
      any(
        test,
        feature = "portable-only",
        miri,
        not(any(
          all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
          all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows"))
        ))
      )
    ),
    feature = "ml-dsa",
    feature = "ml-kem",
    feature = "rsa"
  ))]
  #[inline(always)]
  pub(crate) fn select_word<T: Word>(left: T, right: T, mask: T) -> T {
    left ^ (opaque(mask) & (left ^ right))
  }

  /// Return `right` when `mask` is all ones and `left` when it is zero, word by word.
  #[cfg(any(
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    feature = "p256-ecdh",
    feature = "p384-ecdh",
    feature = "ed25519",
    all(
      feature = "x25519",
      any(
        test,
        miri,
        not(any(
          all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux"),
            not(feature = "portable-only")
          ),
          all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows"),
            not(feature = "portable-only")
          )
        ))
      )
    )
  ))]
  #[inline(always)]
  pub(crate) fn select<T: Word, const N: usize>(left: [T; N], right: [T; N], mask: T) -> [T; N] {
    let mask = opaque(mask);
    core::array::from_fn(|i| left[i] ^ (mask & (left[i] ^ right[i])))
  }
}
#[cfg(any(
  test,
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "argon2",
  feature = "ascon-aead",
  feature = "blake3",
  feature = "chacha20poly1305",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "hmac",
  feature = "hmac-sha3",
  feature = "kmac",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  feature = "rsa",
  feature = "scrypt",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
pub(crate) use barrier::opaque;
#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "ed25519",
  all(
    feature = "x25519",
    any(
      test,
      miri,
      not(any(
        all(
          target_arch = "aarch64",
          any(target_os = "macos", target_os = "linux"),
          not(feature = "portable-only")
        ),
        all(
          target_arch = "x86_64",
          any(target_os = "linux", target_os = "windows"),
          not(feature = "portable-only")
        )
      ))
    )
  )
))]
pub(crate) use barrier::select;
#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  all(
    feature = "p256-ecdh",
    any(
      test,
      feature = "portable-only",
      miri,
      not(any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows"))
      ))
    )
  ),
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "rsa"
))]
pub(crate) use barrier::select_word;

#[cfg(any(
  test,
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "argon2",
  feature = "ascon-aead",
  feature = "blake3",
  feature = "chacha20poly1305",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "hmac",
  feature = "hmac-sha3",
  feature = "kmac",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  feature = "rsa",
  feature = "scrypt",
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
#[inline(always)]
fn byte_difference(left: &[u8], right: &[u8]) -> u64 {
  let mut difference = 0u64;
  let (left_chunks, left_remainder) = left.as_chunks::<8>();
  let (right_chunks, right_remainder) = right.as_chunks::<8>();

  for (left_chunk, right_chunk) in left_chunks.iter().zip(right_chunks) {
    difference |= u64::from_ne_bytes(*left_chunk) ^ u64::from_ne_bytes(*right_chunk);
  }

  let mut remainder = 0u8;
  for (left_byte, right_byte) in left_remainder.iter().zip(right_remainder) {
    remainder |= left_byte ^ right_byte;
  }
  difference | u64::from(remainder)
}

/// Compare two fixed-size byte arrays with work independent of their contents.
///
/// This is crate-private by design. Public comparison policy belongs to the
/// concrete cryptographic type that owns the bytes. Optimized machine-code
/// evidence is tracked separately in `ct.toml`; source structure is not a
/// universal constant-time guarantee.
#[cfg(any(
  test,
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  all(feature = "argon2", feature = "phc-strings"),
  feature = "ascon-aead",
  feature = "blake3",
  feature = "chacha20poly1305",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "hmac",
  feature = "hmac-sha3",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  all(feature = "scrypt", feature = "phc-strings"),
  feature = "x25519",
  feature = "xchacha20poly1305"
))]
#[inline(always)]
pub(crate) fn fixed_eq<const N: usize>(left: &[u8; N], right: &[u8; N]) -> CtDecision {
  // SECURITY: Keep the accumulated word opaque before declassification. LLVM can otherwise fold
  // equality into target-specific vector reductions or an early exit; exact binary evidence still
  // owns the constant-time claim.
  CtDecision::from_difference(opaque(byte_difference(left, right)))
}

/// Compare two byte slices whose lengths are public protocol inputs.
///
/// Length mismatch is intentionally observable. Equal-length contents are
/// traversed without content-dependent exits. Keep callers individually
/// classified in `ct.toml`; fixed-shape owner types must use [`fixed_eq`].
#[cfg(any(
  test,
  feature = "argon2",
  feature = "kmac",
  feature = "ml-kem",
  feature = "rsa",
  feature = "scrypt"
))]
#[inline]
pub(crate) fn public_len_eq(left: &[u8], right: &[u8]) -> CtDecision {
  if left.len() != right.len() {
    return CtDecision::from_difference(1);
  }
  // SECURITY: as in `fixed_eq`. Without the barrier, LLVM lowered ML-KEM's `into_mask() == 0xff`
  // to an early-exit word compare on x86-64 and RISC-V.
  CtDecision::from_difference(opaque(byte_difference(left, right)))
}

/// Clear storage without reading it or emitting the caller's final compiler fence.
///
/// # Safety
///
/// The pointer must be valid for an exclusive slice of `len` bytes, even for an empty slice.
/// Zero must be a valid representation for the entire range.
#[inline(always)]
unsafe fn clear(ptr: *mut u8, len: usize) {
  cfg_select! {
    all(
      not(miri),
      any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv32",
        target_arch = "riscv64",
        target_arch = "powerpc64",
        target_arch = "s390x"
      )
    ) => {{
      // SAFETY: The caller supplies the writable range. Byte stores need no extra alignment.
      // The assembly names the pointer in a comment and changes no memory, flags or stack.
      // The compiler must keep the stores because the assembly can read through the pointer.
      unsafe {
        core::ptr::write_bytes(ptr, 0, len);
        core::arch::asm!("/* {0} */", in(reg) ptr, options(readonly, nostack, preserves_flags));
      }
    }}
    _ => {
      use core::mem::MaybeUninit;
      // SAFETY: The range is exclusive. MaybeUninit accepts any prior contents.
      // The split gives disjoint end bytes and aligned whole words within that range.
      let (prefix, words, suffix) = unsafe {
        core::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), len).align_to_mut::<MaybeUninit<u64>>()
      };
      for byte in prefix.iter_mut().chain(suffix) {
        // SAFETY: The slot is writable and a volatile store reads no prior contents.
        unsafe { core::ptr::write_volatile(byte.as_mut_ptr(), 0) };
      }
      for word in words {
        // SAFETY: Each slot holds one aligned, writable word.
        unsafe { core::ptr::write_volatile(word.as_mut_ptr(), 0) };
      }
    }
  }
}

/// Clear a byte slice. The caller fences once after clearing all related buffers.
#[inline(always)]
pub(crate) fn zeroize_no_fence(buf: &mut [u8]) {
  // SAFETY: The slice owns the range and every byte can hold zero.
  unsafe { clear(buf.as_mut_ptr(), buf.len()) };
}

/// Clears storage that a value has moved out of, or an output slot, without reading it.
#[cfg(any(
  all(target_arch = "aarch64", not(miri)),
  all(feature = "blake3", any(target_endian = "little", feature = "parallel")),
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "chacha20poly1305",
  feature = "xchacha20poly1305",
  feature = "aegis256",
  feature = "ascon-aead"
))]
#[inline]
pub(crate) fn zeroize_uninit(buf: &mut [core::mem::MaybeUninit<u8>]) {
  // SAFETY: Each exclusive slot can hold a zero byte regardless of its prior state.
  unsafe { clear(buf.as_mut_ptr().cast(), buf.len()) };
  core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Overwrite a byte slice with zeros and emit a compiler fence.
///
/// On supported native targets, a compiler barrier can read the cleared bytes.
/// Other targets and Miri use volatile stores. Both prevent dead-store elimination.
/// This clears the given slice. It cannot clear copies elsewhere.
///
/// # Examples
///
/// ```
/// use rscrypto::traits::ct::zeroize;
///
/// let mut buf = [0xFFu8; 16];
/// zeroize(&mut buf);
/// assert_eq!(buf, [0u8; 16]);
/// ```
#[inline(always)]
pub fn zeroize(buf: &mut [u8]) {
  zeroize_no_fence(buf);
  core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[cfg(any(
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  all(feature = "aegis256", test),
  feature = "ascon-aead",
  feature = "blake2b",
  feature = "blake2s",
  feature = "blake3",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "hmac",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  feature = "rsa",
  feature = "sha3",
  feature = "siphash",
  feature = "xchacha20poly1305"
))]
mod word_zero_sealed {
  /// An integer scratch word that can be cleared one byte at a time.
  ///
  /// # Safety
  ///
  /// All-zero bytes must represent zero. The type must have no padding.
  pub(crate) unsafe trait WordZero: Copy {}

  // SAFETY: Unsigned primitives have no padding and all-zero bytes represent zero.
  unsafe impl WordZero for u8 {}
  // SAFETY: As for u8.
  unsafe impl WordZero for u16 {}
  // SAFETY: As for u8.
  unsafe impl WordZero for u32 {}
  // SAFETY: As for u8.
  unsafe impl WordZero for u64 {}
  // SAFETY: As for u8.
  unsafe impl WordZero for u128 {}
  // SAFETY: As for u8.
  unsafe impl WordZero for usize {}
}

#[cfg(any(
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  all(feature = "aegis256", test),
  feature = "ascon-aead",
  feature = "blake2b",
  feature = "blake2s",
  feature = "blake3",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "hmac",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  feature = "rsa",
  feature = "sha3",
  feature = "siphash",
  feature = "xchacha20poly1305"
))]
pub(crate) use word_zero_sealed::WordZero;

/// Clear integer scratch. The caller fences after clearing all related buffers.
#[cfg(any(
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  all(feature = "aegis256", test),
  feature = "ascon-aead",
  feature = "blake2b",
  feature = "blake2s",
  feature = "blake3",
  feature = "chacha20poly1305",
  feature = "ed25519",
  feature = "hmac",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  feature = "rsa",
  feature = "sha3",
  feature = "siphash",
  feature = "xchacha20poly1305"
))]
#[inline(always)]
pub(crate) fn zeroize_words_no_fence<T: WordZero>(words: &mut [T]) {
  // SAFETY: The slice supplies the whole writable range. WordZero permits a zero byte fill.
  unsafe { clear(words.as_mut_ptr().cast(), core::mem::size_of_val(words)) };
}

/// Prevent the compiler from moving memory operations across a cleanup boundary.
#[cfg(feature = "blake3")]
#[inline(always)]
pub(crate) fn zeroize_fence() {
  cfg_select! {
    target_arch = "powerpc64" => {{
      // SAFETY: the empty template has no operands, instructions, registers, stack
      // use, or unwind path. Omitting `nomem` gives it the compiler memory clobber
      // required here; the empty template deliberately emits no hardware fence.
      unsafe {
        core::arch::asm!("", options(nostack, preserves_flags));
      }
    }}
    _ => {
      core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
  }
}

/// Clear integer scratch and emit a compiler fence.
#[cfg(any(
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  all(feature = "aegis256", test),
  feature = "ascon-aead",
  feature = "blake3",
  feature = "hmac",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "rsa",
  feature = "sha3",
  feature = "siphash",
  feature = "xchacha20poly1305"
))]
#[inline(always)]
pub(crate) fn zeroize_words<T: WordZero>(words: &mut [T]) {
  zeroize_words_no_fence(words);
  core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Run `f` with Arm data-independent timing (`PSTATE.DIT`) set for the calling thread.
///
/// On AArch64 cores with `FEAT_DIT`, the architecture guarantees data-independent
/// timing for its listed instructions only while `PSTATE.DIT` is set. rscrypto sets
/// it inside its asymmetric, post-quantum, and password operations, where the toggle
/// costs well under 1% at realistic parameters. Short symmetric operations such as MACs, AEADs, and
/// fixed-size comparisons do not toggle it per call, because a toggle costs about
/// 30 ns on Apple Silicon. Wrap that work, or a whole worker loop, in this function
/// to cover it for one toggle per scope.
///
/// Compiler barriers keep the work of `f` between the two DIT writes. `f` reads
/// its captures after DIT is set, and its result is complete before DIT is restored.
/// On AArch64 the result barrier gives the result its own stack slot. The scope
/// moves the result out of that slot and clears the slot before DIT is restored.
///
/// The previous state is restored when `f` returns or unwinds. On other
/// architectures, on cores without `FEAT_DIT`, and under Miri, this calls `f`
/// unchanged. Without `std`, Linux and Android read `FEAT_DIT` from `getauxval`,
/// and Apple targets read it from `sysctlbyname`. Other targets without `std` set
/// DIT only when the build enables the `dit` target feature. This function adds no
/// constant-time claim beyond `ct.toml`.
///
/// # Examples
///
/// ```
/// use rscrypto::traits::ct::with_data_independent_timing;
///
/// let sum = with_data_independent_timing(|| 2 + 2);
/// assert_eq!(sum, 4);
/// ```
#[inline]
pub fn with_data_independent_timing<R>(mut f: impl FnOnce() -> R) -> R {
  let _dit = DataIndependentTiming::enter();
  DataIndependentTiming::barrier(&mut f);
  let mut result = core::mem::MaybeUninit::new(f());
  DataIndependentTiming::barrier(&mut result);
  // The guard clears the slot after the read below moves the result into the return
  // place, and before `_dit` drops. A local between the two would be one more copy.
  let slot = core::mem::DropGuard::new(&mut result, DataIndependentTiming::clear);
  // SAFETY: the slot holds the value that `f` returned, and only the guard touches it after this read.
  unsafe { slot.assume_init_read() }
}

/// Holds `PSTATE.DIT` set on AArch64 and restores the previous state when dropped.
#[must_use = "the guard must stay alive for the whole secret-dependent operation"]
struct DataIndependentTiming {
  #[cfg(all(target_arch = "aarch64", not(miri)))]
  restore_disabled: bool,
}

impl DataIndependentTiming {
  /// Keep all work on `value` on its side of the `PSTATE.DIT` writes.
  ///
  /// A DIT write orders memory and other side effects, but not register arithmetic. This block can
  /// read and write `*value`, so the compiler must store `value` before it and reload it after it.
  /// Blocks without `pure` keep their program order. Thus the closure reads its captures after
  /// `msr DIT, #1`, and its result is complete before `msr DIT, #0`.
  #[inline(always)]
  fn barrier<T>(value: &mut T) {
    cfg_select! {
      all(target_arch = "aarch64", not(miri)) => {{
        // SAFETY: The template is a comment, so the block executes no instruction. It leaves `*value`,
        // the stack, and the flags unchanged. The pointer comes from a live `&mut T`.
        unsafe {
          core::arch::asm!("/* {0} */", in(reg) core::ptr::from_mut(value), options(nostack, preserves_flags));
        }
      }}
      _ => {
        let _ = value;
      }
    }
  }

  /// Clear the stack slot that [`Self::barrier`] gave a result, after the result moved out.
  #[inline(always)]
  fn clear<T>(slot: &mut core::mem::MaybeUninit<T>) {
    cfg_select! {
      all(target_arch = "aarch64", not(miri)) => {
        // SAFETY: the slot spans `size_of::<T>()` exclusively borrowed bytes, and
        // `MaybeUninit<u8>` has no validity requirement.
        zeroize_uninit(unsafe {
          core::slice::from_raw_parts_mut(core::ptr::from_mut(slot).cast(), core::mem::size_of::<T>())
        });
      }
      _ => {
        let _ = slot;
      }
    }
  }

  /// Set `PSTATE.DIT` where `FEAT_DIT` exists; a no-op elsewhere.
  #[inline]
  fn enter() -> Self {
    cfg_select! {
      all(target_arch = "aarch64", not(miri)) => {{
        let Some(previous) = Self::state_if_supported() else {
          return Self {
            restore_disabled: false,
          };
        };
        let restore_disabled = previous == 0;
        if restore_disabled {
          // SAFETY: `state_if_supported` established FEAT_DIT. `.inst 0xd503415f`
          // encodes `msr DIT, #1`; it has no register operands. MSR DIT is available
          // at EL0, writes only PSTATE.DIT, and `Drop` restores the prior disabled
          // state on every normal or unwinding exit.
          unsafe {
            core::arch::asm!(".inst 0xd503415f", options(nostack, preserves_flags));
          }
        }
        Self { restore_disabled }
      }}
      _ => Self {},
    }
  }

  /// Read `PSTATE.DIT` when `FEAT_DIT` exists.
  #[cfg(all(target_arch = "aarch64", not(miri)))]
  #[inline]
  fn state_if_supported() -> Option<u64> {
    if !crate::platform::detect::dit_supported() {
      return None;
    }
    let state: u64;
    // SAFETY: `dit_supported` establishes FEAT_DIT before the DIT system register
    // is accessed. `.inst 0xd53b42a8` encodes `mrs x8, DIT`; the explicit late
    // output declares the complete register effect. MRS DIT is available at
    // EL0 and touches no memory or stack.
    unsafe {
      core::arch::asm!(
        ".inst 0xd53b42a8",
        lateout("x8") state,
        options(nostack, preserves_flags)
      );
    }
    Some(state)
  }
}

impl Drop for DataIndependentTiming {
  #[inline]
  fn drop(&mut self) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if self.restore_disabled {
      // SAFETY: `restore_disabled` can be true only after FEAT_DIT was
      // established and `enter` enabled PSTATE.DIT. `.inst 0xd503405f` encodes
      // `msr DIT, #0`; it restores the prior state, has no register operands,
      // and touches no memory.
      unsafe {
        core::arch::asm!(".inst 0xd503405f", options(nostack, preserves_flags));
      }
    }
  }
}

impl core::fmt::Debug for DataIndependentTiming {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.write_str("DataIndependentTiming")
  }
}

#[cfg(test)]
pub(crate) mod tests {
  use super::*;

  #[cfg(all(target_arch = "aarch64", not(miri)))]
  #[test]
  fn data_independent_timing_restores_the_callers_register() {
    let Some(before) = DataIndependentTiming::state_if_supported() else {
      return;
    };
    with_data_independent_timing(|| {
      let enabled = DataIndependentTiming::state_if_supported();
      assert_ne!(enabled, Some(0));
      with_data_independent_timing(|| assert_eq!(DataIndependentTiming::state_if_supported(), enabled));
      assert_eq!(DataIndependentTiming::state_if_supported(), enabled);
    });
    assert_eq!(DataIndependentTiming::state_if_supported(), Some(before));

    #[cfg(panic = "unwind")]
    {
      let result = std::panic::catch_unwind(|| {
        with_data_independent_timing(|| std::panic::resume_unwind(alloc::boxed::Box::new(())))
      });
      assert!(result.is_err());
      assert_eq!(DataIndependentTiming::state_if_supported(), Some(before));
    }
  }

  #[test]
  fn fixed_eq_checks_every_position() {
    let value = [0x5a; 64];
    assert!(fixed_eq(&value, &value).declassify());
    for index in [0, value.len() / 2, value.len() - 1] {
      let mut different = value;
      different[index] ^= 1;
      assert!(!fixed_eq(&value, &different).declassify());
    }
  }

  #[test]
  fn public_len_eq_exposes_only_length_and_result() {
    assert!(public_len_eq(b"abcdef", b"abcdef").declassify());
    assert!(!public_len_eq(b"abcdef", b"abcdeg").declassify());
    assert!(!public_len_eq(b"abcdef", b"abcde").declassify());
  }

  #[test]
  fn decisions_compose_before_declassification() {
    let equal = fixed_eq(b"equal", b"equal");
    let different = fixed_eq(b"equal", b"other");
    assert!(!(equal & different).declassify());

    let equal = fixed_eq(b"equal", b"equal");
    let different = fixed_eq(b"equal", b"other");
    assert!((equal | different).declassify());

    assert!((!fixed_eq(b"equal", b"other")).declassify());
  }

  // ── zeroize ─────────────────────────────────────────────────────────────

  #[test]
  fn zeroize_clears_only_the_requested_range() {
    // Offsets cover all u64 and u128 alignments; lengths cover prefixes, complete
    // words, suffixes, and the empty range without permitting writes to canaries.
    for offset in 0..32 {
      for len in (0..=257).chain([511, 512, 513]) {
        let mut buf = [0xA5u8; 576];
        let start = 16 + offset;
        let end = start + len;
        zeroize(&mut buf[start..end]);
        assert!(buf[..start].iter().all(|&byte| byte == 0xA5));
        assert!(buf[start..end].iter().all(|&byte| byte == 0));
        assert!(buf[end..].iter().all(|&byte| byte == 0xA5));
      }
    }
  }

  #[test]
  fn zeroize_empty_is_noop() {
    let mut buf = [];
    zeroize(&mut buf); // must not panic
  }
}
