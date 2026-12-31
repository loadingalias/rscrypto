//! Parts that BLAKE2b and BLAKE2s share: the kernel choice, the stack scrub, and the public types.

#[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
use crate::platform::caps::riscv;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::platform::caps::wasm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::platform::caps::x86;
use crate::{backend::cache::OnceCache, platform::Caps};

/// A compression kernel.
///
/// AArch64, POWER, and IBM Z have no vector kernel: portable Rust was faster there in the native
/// measurements of 2026-04-27.
#[derive(Clone, Copy)]
pub(super) enum Kernel {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx512vl,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86Avx2,
  #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
  Riscv64V,
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  WasmSimd128,
  Portable,
}

impl Kernel {
  /// Each kernel of this target, in the order of preference.
  pub(super) const ALL: &[Self] = &[
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Self::X86Avx512vl,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Self::X86Avx2,
    #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
    Self::Riscv64V,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Self::WasmSimd128,
    Self::Portable,
  ];

  /// Return the kernel for this CPU.
  #[inline]
  pub(super) fn active() -> Self {
    static ACTIVE: OnceCache<Kernel> = OnceCache::new();
    if let &[only] = Self::ALL {
      return only;
    }
    ACTIVE.get_or_init(|| {
      let caps = crate::platform::caps();
      // AMD Zen 5 runs the four-lane row kernels slower than the scalar kernel. One G step is a chain
      // of dependent operations. Each dependent vector operation costs about two cycles there, and each
      // scalar one costs one cycle on six integer ALUs. On an EPYC 9R45, a BLAKE2b block takes about
      // 590 cycles with AVX-512VL and 330 with scalar code. A BLAKE2s block takes about 490 and 280.
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      if caps.has(x86::AMD_ZEN5) {
        return Self::Portable;
      }
      let supported = |kernel: &Self| caps.has(kernel.required_caps());
      Self::ALL.iter().copied().find(supported).unwrap_or(Self::Portable)
    })
  }

  /// The CPU features that this kernel uses.
  pub(super) const fn required_caps(self) -> Caps {
    match self {
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512vl => x86::AVX512F.union(x86::AVX512VL),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => x86::AVX2,
      #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
      Self::Riscv64V => riscv::V,
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Self::WasmSimd128 => wasm::SIMD128,
      Self::Portable => Caps::NONE,
    }
  }

  pub(super) const fn as_str(self) -> &'static str {
    match self {
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx512vl => "x86/avx512vl",
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Self::X86Avx2 => "x86/avx2",
      #[cfg(all(target_arch = "riscv64", feature = "nightly", not(feature = "portable-only")))]
      Self::Riscv64V => "riscv64/v",
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
      Self::WasmSimd128 => "wasm/simd128",
      Self::Portable => "portable",
    }
  }
}

pub(crate) fn kernel_name_for_len(_len: usize) -> &'static str {
  Kernel::active().as_str()
}

/// Runs `work`, and then scrubs `WORDS` eight-byte words of the stack below it when it has a key. Unkeyed
/// hashing runs in place, so it does not pay for a call.
#[inline(always)]
pub(super) fn scrub_if_keyed<const WORDS: usize, T>(keyed: bool, work: impl FnOnce() -> T) -> T {
  if keyed {
    crate::backend::stack::scrubbed::<WORDS, T>(true, work)
  } else {
    work()
  }
}

macro_rules! impl_blake2_params {
  ($params:ident, $key:ident) => {
    impl $params {
      /// Maximum key length (bytes).
      pub const MAX_KEY_LEN: usize = MAX_KEY_LEN;
      /// Maximum salt length (bytes).
      pub const SALT_LEN: usize = SALT_LEN;
      /// Maximum personalization length (bytes).
      pub const PERSONAL_LEN: usize = PERSONAL_LEN;

      /// Create a new params builder with no key, salt, or personalization.
      #[must_use]
      pub const fn new() -> Self {
        Self {
          key_buf: [0u8; MAX_KEY_LEN],
          key_len: 0,
          salt: [0u8; SALT_LEN],
          personal: [0u8; PERSONAL_LEN],
        }
      }

      /// Set a validated MAC key. Omit this method for unkeyed hashing.
      #[must_use]
      pub fn key(mut self, key: $key<'_>) -> Self {
        let key = key.as_bytes();
        self.key_buf = [0u8; MAX_KEY_LEN];
        self.key_buf[..key.len()].copy_from_slice(key);
        self.key_len = u8::try_from(key.len()).expect("validated BLAKE2 key length fits in u8");
        self
      }

      /// Set the RFC 7693 salt field.
      #[must_use]
      pub const fn salt(mut self, salt: [u8; SALT_LEN]) -> Self {
        self.salt = salt;
        self
      }

      /// Set the RFC 7693 personalization field.
      #[must_use]
      pub const fn personal(mut self, personal: [u8; PERSONAL_LEN]) -> Self {
        self.personal = personal;
        self
      }

      fn key_slice(&self) -> &[u8] {
        &self.key_buf[..usize::from(self.key_len)]
      }
    }

    impl Default for $params {
      fn default() -> Self {
        Self::new()
      }
    }

    impl fmt::Debug for $params {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(stringify!($params))
          .field("key_len", &self.key_len)
          .field("salt", &self.salt)
          .field("personal", &self.personal)
          .finish()
      }
    }

    impl Drop for $params {
      fn drop(&mut self) {
        ct::zeroize(&mut self.key_buf);
      }
    }
  };
}

macro_rules! impl_blake2_digest {
  ($digest:ident, $key:ident, $bytes:literal) => {
    impl fmt::Debug for $digest {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(stringify!($digest)).finish_non_exhaustive()
      }
    }

    impl Clone for $digest {
      fn clone(&self) -> Self {
        // The new state goes through a temporary copy.
        scrub_if_keyed::<STACK_SCRUB_WORDS, _>(self.0.kk > 0, || Self(Core { ..self.0 }))
      }
    }

    impl $digest {
      /// Output size in bytes.
      pub const OUTPUT_SIZE: usize = $bytes;

      /// Compute an unkeyed BLAKE2 hash in one shot.
      #[must_use]
      pub fn digest(data: &[u8]) -> [u8; $bytes] {
        oneshot_hash_array::<$bytes>($bytes, &[], data)
      }

      /// Create a keyed BLAKE2 streaming hasher.
      #[must_use]
      pub fn new_keyed(key: $key<'_>) -> Self {
        scrub_if_keyed::<STACK_SCRUB_WORDS, _>(true, || Self(Core::new($bytes, key.as_bytes())))
      }

      /// Compute a keyed BLAKE2 hash in one shot.
      #[must_use]
      pub fn keyed_digest(key: $key<'_>, data: &[u8]) -> [u8; $bytes] {
        let key = key.as_bytes();
        oneshot_hash_array::<$bytes>($bytes, key, data)
      }
    }

    impl Default for $digest {
      fn default() -> Self {
        Self(Core::new_unkeyed($bytes))
      }
    }

    impl Digest for $digest {
      const OUTPUT_SIZE: usize = $bytes;
      type Output = [u8; $bytes];

      #[inline]
      fn new() -> Self {
        Self(Core::new_unkeyed($bytes))
      }

      #[inline]
      fn update(&mut self, data: &[u8]) {
        self.0.update(data);
      }

      fn finalize(&self) -> Self::Output {
        finalize_array::<$bytes>(&self.0)
      }

      #[inline]
      fn reset(&mut self) {
        self.0.reset();
      }
    }

    impl Drop for $digest {
      fn drop(&mut self) {
        // Core::drop handles zeroization
      }
    }
  };
}
