//! Dead-stack scrub for secret workers.
//!
//! A secret worker runs out of line, and its caller then calls a scrub from
//! the same frame. The scrub's buffer occupies the
//! stack the worker just released, so it overwrites register spills and other
//! compiler-created copies that no named owner can clear. `just stack-frames`
//! checks on each reviewed target that the linked depth of every worker fits
//! its scrub.
//!
//! A scrub does not reach the frame that calls it, and Rust does not clear a moved value. So a function
//! that returns a secret by value returns a copy of its local owner, and the local owner clears itself.
//!
//! A kernel can hold its secrets only in vector registers, which needs no scrub. But a call saves these registers
//! in the frame of the kernel. So the drop of each owner that such a kernel holds is `#[inline(always)]`.
//!
//! The Windows calling convention passes a vector, and each integer after the fourth, in the frame of the
//! caller. The compiler can also turn a reference to a secret into such an argument. So on x86-64, a
//! function that takes a secret from a frame that no scrub overwrites is `extern "sysv64"`. That
//! convention passes eight vectors and six integers in registers on every system. It also lets the
//! function return with a secret in `xmm6` to `xmm15`. A later function with the Windows convention saves
//! these registers in its own frame, so clear them when no scrub overwrites that frame.

/// Runs `work` below the caller's frame. When `secret` is set, this then overwrites `WORDS` eight-byte
/// words of the stack that `work` used, also when it unwinds.
///
/// `work` captures its secrets by reference. A secret that it returns goes straight to the memory of
/// the caller.
#[cfg(any(
  feature = "aegis256",
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "ascon-aead",
  feature = "blake2b",
  feature = "blake2s",
  feature = "blake3",
  feature = "chacha20-rng",
  feature = "chacha20poly1305",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "hmac-sha3",
  feature = "kmac",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "poly1305",
  feature = "rsa",
  feature = "scrypt",
  feature = "slh-dsa",
  feature = "x25519",
  feature = "xchacha20poly1305",
))]
#[inline(always)]
pub(crate) fn scrubbed<const WORDS: usize, T>(secret: bool, work: impl FnOnce() -> T) -> T {
  /// `just stack-frames` finds each worker by this name, and checks that `WORDS` covers its depth.
  #[inline(never)]
  fn worker<const WORDS: usize, T>(work: impl FnOnce() -> T) -> T {
    work()
  }

  // The guard drops after the tail expression has written the result.
  let _scrub = core::mem::DropGuard::new(secret, |secret| {
    if secret {
      scrub_dead_stack::<WORDS>();
    }
  });
  worker::<WORDS, T>(work)
}

/// The `WORDS` of a [`scrubbed`] worker that only builds a result with a secret `T`, such as a tuple in a `Result`.
///
/// The compiler can build such a value in a temporary, and then copy it to the memory of the caller. A leaf function
/// of POWER can also use 36 words below its frame.
#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "slh-dsa"
))]
pub(crate) const fn result_words<T>() -> usize {
  let other = cfg_select! {
    target_arch = "powerpc64" => 48,
    _ => 40,
  };
  (size_of::<T>() / 8).strict_add(other).next_multiple_of(8)
}

/// Runs a private-key operation with data-independent timing, and then overwrites `WORDS` eight-byte
/// words of the stack that it used.
#[cfg(any(
  feature = "argon2",
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "ml-dsa",
  feature = "ml-kem",
  feature = "p256-ecdh",
  feature = "p384-ecdh",
  feature = "rsa",
  feature = "scrypt",
  feature = "slh-dsa",
  feature = "x25519",
))]
#[inline(always)]
pub(crate) fn private_operation<const WORDS: usize, T>(work: impl FnOnce() -> T) -> T {
  crate::traits::ct::with_data_independent_timing(|| scrubbed::<WORDS, T>(true, work))
}

cfg_select! {
  all(target_arch = "aarch64", not(miri)) => {
    /// Overwrite `WORDS` eight-byte words of dead stack below the caller's frame.
    ///
    /// LLVM saves the link register in each frame above 255 bytes. Without a frame pointer, the eight bytes
    /// above it are padding. So a compiled scrub leaves the first dead word.
    #[unsafe(naked)]
    pub(crate) extern "C" fn scrub_dead_stack<const WORDS: usize>() {
      core::arch::naked_asm!(
        #[cfg(not(windows))]
        ".cfi_startproc",
        "mov x9, sp",
        #[cfg(not(windows))]
        ".cfi_def_cfa_register x9",
        // Touch each page in order, so that a full stack stops at its guard page.
        ".rept {steps}",
        "sub sp, sp, #2048",
        "str xzr, [sp]",
        ".endr",
        "sub sp, sp, #{rest}",
        "mov x8, sp",
        "b 3f",
        "2:",
        "stp xzr, xzr, [x8]",
        "stp xzr, xzr, [x8, #16]",
        "stp xzr, xzr, [x8, #32]",
        "stp xzr, xzr, [x8, #48]",
        "add x8, x8, #64",
        "3:",
        "cmp x8, x9",
        "b.ne 2b",
        ".rept {steps}",
        "add sp, sp, #2048",
        ".endr",
        "add sp, sp, #{rest}",
        "ret",
        #[cfg(not(windows))]
        ".cfi_endproc",
        steps = const WORDS / 256,
        rest = const {
          assert!(WORDS.is_multiple_of(8), "each pass of the loop clears eight words");
          WORDS % 256 * 8
        },
      )
    }
  }
  _ => {
    use core::mem::MaybeUninit;

    /// Overwrite `WORDS` eight-byte words of dead stack below the caller's frame.
    #[inline(never)]
    pub(crate) fn scrub_dead_stack<const WORDS: usize>() {
      // The widest register that each CPU of the target can store.
      cfg_select! {
        all(target_arch = "x86_64", target_feature = "sse2") => {
          // SAFETY: SSE2 is a target feature of this build.
          let zero = unsafe { core::arch::x86_64::_mm_setzero_si128() };
        }
        _ => {
          let zero = 0u64;
        }
      }
      overwrite::<_, WORDS>(zero);
    }

    /// [`scrub_dead_stack`] with 64-byte stores, for x86-64 workers that run only
    /// with AVX-512.
    ///
    /// # Safety
    ///
    /// The caller must ensure that AVX512F is available.
    #[cfg(all(
      target_arch = "x86_64",
      target_feature = "sse2",
      any(
        feature = "aes-gcm",
        feature = "blake3",
        all(feature = "chacha20poly1305", not(feature = "portable-only"))
      )
    ))]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn scrub_dead_stack_avx512<const WORDS: usize>() {
      overwrite::<_, WORDS>(core::arch::x86_64::_mm512_setzero_si512());
    }

    /// Overwrite a local buffer of `WORDS` eight-byte words with copies of `zero`, a register that holds
    /// only zero bits.
    ///
    /// The buffer keeps eight-byte alignment, so the frame needs no realignment and the buffer starts
    /// where the dead frames did. Words before its first and after its last register boundary take
    /// eight-byte stores.
    #[inline(always)]
    fn overwrite<Register: Copy, const WORDS: usize>(zero: Register) {
      // Leave the buffer uninitialized so only the volatile stores write it.
      // Volatile stores cannot be elided, and no later access depends on their
      // order, so no fence is needed.
      let mut buffer = [const { MaybeUninit::<u64>::uninit() }; WORDS];
      // SAFETY: `MaybeUninit` accepts any contents, so the words can also hold uninitialized registers.
      let (head, registers, tail) = unsafe { buffer.align_to_mut::<MaybeUninit<Register>>() };
      for word in head.iter_mut().chain(tail) {
        // SAFETY: the exclusive slot is valid for an aligned write, which needs no prior contents.
        unsafe { word.as_mut_ptr().write_volatile(0) };
      }
      // Four stores per iteration let cores with two store ports retire the
      // scrub faster than a one-store loop.
      let (groups, rest) = registers.as_chunks_mut::<4>();
      for group in groups {
        for register in group {
          // SAFETY: as for the words above.
          unsafe { register.as_mut_ptr().write_volatile(zero) };
        }
      }
      for register in rest {
        // SAFETY: as for the words above.
        unsafe { register.as_mut_ptr().write_volatile(zero) };
      }
    }
  }
}
