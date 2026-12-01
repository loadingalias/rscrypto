//! Entropy from the operating system, with no crate between this crate and the system.
//!
//! [`fill`] reads the operating system's cryptographically secure source. Each
//! `try_generate`, `try_random`, `try_new`, and hedged signing helper of this
//! crate draws from it. Every `*_with` constructor takes the caller's source
//! instead, so a target with no operating-system source, such as
//! `wasm32-unknown-unknown`, uses those constructors.
//!
//! | Target | Source |
//! | --- | --- |
//! | Linux and Android | The C library's `getrandom` with no flags: glibc 2.25, musl 1.1.20, or Android API 28, on Linux 3.17 or later. It waits until the kernel's pool is initialized. From glibc 2.41, it generates in user space through the vDSO when the kernel provides it. |
//! | Apple platforms | `getentropy`, at most 256 bytes for each call. |
//! | Windows 10 and later | `ProcessPrng` from `bcryptprimitives.dll`. |
//! | WASI preview 1 | `random_get`. |
//!
//! The `os-entropy` feature fails to compile for any other target, and an older
//! C library fails to link. A Linux kernel without the system call, or a
//! sandbox that refuses it, returns an [`EntropyError`]. No source falls back to
//! another.
//!
//! ```rust
//! let mut key = [0u8; 32];
//! rscrypto::entropy::fill(&mut key)?;
//! # Ok::<(), rscrypto::EntropyError>(())
//! ```

use core::{fmt, num::NonZeroI32};

/// The operating system did not supply entropy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntropyError {
  code: Option<NonZeroI32>,
}

impl EntropyError {
  /// The operating system's error code, if it gave one.
  ///
  /// This is `errno` on Linux, Android, and Apple platforms, and the WASI error
  /// number on WASI. Windows gives no code.
  #[must_use]
  pub const fn raw_os_error(self) -> Option<i32> {
    match self.code {
      Some(code) => Some(code.get()),
      None => None,
    }
  }
}

impl fmt::Display for EntropyError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self.code {
      Some(code) => write!(f, "operating-system entropy is unavailable (OS error {code})"),
      None => f.write_str("operating-system entropy is unavailable"),
    }
  }
}

impl core::error::Error for EntropyError {}

/// Fill `output` with entropy from the operating system.
///
/// # Errors
///
/// Returns [`EntropyError`] when the operating system refuses or fails a read.
/// Then `output` holds only zeros.
pub fn fill(output: &mut [u8]) -> Result<(), EntropyError> {
  fill_with(output, os::read)
}

/// Fill `output` through `read`, which writes a prefix of its argument and
/// returns the length of that prefix, or fails with the system's error code.
fn fill_with(
  output: &mut [u8],
  mut read: impl FnMut(&mut [u8]) -> Result<usize, Option<NonZeroI32>>,
) -> Result<(), EntropyError> {
  let mut filled = 0;
  while filled < output.len() {
    let code = match read(&mut output[filled..]) {
      // A read that makes no progress fails, so the loop always ends.
      Ok(0) => None,
      Ok(written) => {
        filled = filled.strict_add(written);
        assert!(filled <= output.len(), "the entropy source wrote past its buffer");
        continue;
      }
      Err(code) => code,
    };
    crate::traits::ct::zeroize(output);
    return Err(EntropyError { code });
  }
  Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod os {
  use core::{
    ffi::{c_int, c_uint, c_void},
    num::NonZeroI32,
  };

  /// `EINTR` on every Linux architecture.
  const INTERRUPTED: c_int = 4;

  #[link(name = "c")]
  unsafe extern "C" {
    fn getrandom(buffer: *mut c_void, length: usize, flags: c_uint) -> isize;
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    #[cfg_attr(target_os = "android", link_name = "__errno")]
    fn errno() -> *mut c_int;
  }

  pub(super) fn read(output: &mut [u8]) -> Result<usize, Option<NonZeroI32>> {
    loop {
      // SAFETY: `output` is valid for writes of `output.len()` bytes. With no
      // flags, `getrandom` waits until the kernel's pool is initialized, then
      // writes at most `output.len()` bytes and returns their count. On failure
      // it returns -1 and sets `errno`.
      let written = unsafe { getrandom(output.as_mut_ptr().cast::<c_void>(), output.len(), 0) };
      if let Ok(written) = usize::try_from(written) {
        return Ok(written);
      }
      // SAFETY: the C library returns the calling thread's `errno`, which is
      // valid for reads.
      let code = unsafe { *errno() };
      // A signal interrupted a large read before it wrote any byte.
      if code != INTERRUPTED {
        return Err(NonZeroI32::new(code));
      }
    }
  }
}

#[cfg(target_vendor = "apple")]
mod os {
  use core::{
    ffi::{c_int, c_void},
    num::NonZeroI32,
  };

  /// `getentropy` refuses a longer read.
  const MAX_READ: usize = 256;

  unsafe extern "C" {
    fn getentropy(buffer: *mut c_void, length: usize) -> c_int;
    #[link_name = "__error"]
    fn errno() -> *mut c_int;
  }

  pub(super) fn read(output: &mut [u8]) -> Result<usize, Option<NonZeroI32>> {
    let length = output.len().min(MAX_READ);
    // SAFETY: the first `length` bytes of `output` are valid for writes, and
    // `length` is within the limit of `getentropy`, which fills them all or fails.
    if unsafe { getentropy(output.as_mut_ptr().cast::<c_void>(), length) } == 0 {
      return Ok(length);
    }
    // SAFETY: libSystem returns the calling thread's `errno`, which is valid for reads.
    Err(NonZeroI32::new(unsafe { *errno() }))
  }
}

#[cfg(windows)]
mod os {
  use core::num::NonZeroI32;

  #[cfg_attr(
    target_arch = "x86",
    link(name = "bcryptprimitives", kind = "raw-dylib", import_name_type = "undecorated")
  )]
  #[cfg_attr(not(target_arch = "x86"), link(name = "bcryptprimitives", kind = "raw-dylib"))]
  unsafe extern "system" {
    #[link_name = "ProcessPrng"]
    fn process_prng(data: *mut u8, length: usize) -> i32;
  }

  pub(super) fn read(output: &mut [u8]) -> Result<usize, Option<NonZeroI32>> {
    // SAFETY: `output` is valid for writes of `output.len()` bytes, which
    // `ProcessPrng` fills. Microsoft documents that it always returns TRUE.
    if unsafe { process_prng(output.as_mut_ptr(), output.len()) } != 0 {
      Ok(output.len())
    } else {
      Err(None)
    }
  }
}

#[cfg(all(target_os = "wasi", target_env = "p1"))]
mod os {
  use core::num::NonZeroI32;

  #[link(wasm_import_module = "wasi_snapshot_preview1")]
  unsafe extern "C" {
    fn random_get(buffer: *mut u8, length: usize) -> i32;
  }

  pub(super) fn read(output: &mut [u8]) -> Result<usize, Option<NonZeroI32>> {
    // SAFETY: `output` is valid for writes of `output.len()` bytes, which
    // `random_get` fills, or it returns a nonzero WASI error number.
    match unsafe { random_get(output.as_mut_ptr(), output.len()) } {
      0 => Ok(output.len()),
      code => Err(NonZeroI32::new(code)),
    }
  }
}

#[cfg(not(any(
  target_os = "linux",
  target_os = "android",
  target_vendor = "apple",
  windows,
  all(target_os = "wasi", target_env = "p1")
)))]
compile_error!(
  "the `os-entropy` feature has no operating-system source for this target; use a `*_with` constructor with the \
   target's source"
);

#[cfg(test)]
mod tests {
  use alloc::vec::Vec;
  use core::num::NonZeroI32;

  use super::{EntropyError, fill, fill_with};

  #[test]
  fn short_reads_continue_until_the_output_is_full() {
    let mut output = [0u8; 10];
    let mut reads = Vec::new();
    let mut next = 1u8;
    // Each read writes at most three bytes, as a kernel may for a large request.
    fill_with(&mut output, |rest| {
      reads.push(rest.len());
      let written = rest.len().min(3);
      for byte in &mut rest[..written] {
        *byte = next;
        next = next.wrapping_add(1);
      }
      Ok(written)
    })
    .expect("the source succeeds");
    assert_eq!(output, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    assert_eq!(reads, [10, 7, 4, 1]);
  }

  #[test]
  fn a_failed_or_stalled_read_clears_partial_output() {
    let code = NonZeroI32::new(5);
    for (failure, expected) in [(Err(code), code), (Ok(0), None)] {
      let mut output = [0xa5u8; 8];
      let mut first = true;
      let result = fill_with(&mut output, |rest| {
        if core::mem::take(&mut first) {
          rest[..4].fill(0x42);
          return Ok(4);
        }
        failure
      });
      assert_eq!(result, Err(EntropyError { code: expected }));
      assert_eq!(
        result.map_err(EntropyError::raw_os_error),
        Err(expected.map(NonZeroI32::get))
      );
      assert_eq!(output, [0; 8]);
    }
  }

  #[test]
  fn the_system_source_fills_each_length() {
    // Lengths around the 256-byte limit of `getentropy`, and an empty read.
    for length in [0, 1, 32, 255, 256, 257, 1024, 4097] {
      let mut first = alloc::vec![0u8; length];
      let mut second = alloc::vec![0u8; length];
      fill(&mut first).expect("operating-system entropy");
      fill(&mut second).expect("operating-system entropy");
      if length >= 16 {
        // Two independent reads of 128 bits or more never repeat, and neither stays zero.
        assert_ne!(first, second, "{length}");
        assert!(first.iter().any(|&byte| byte != 0), "{length}");
        assert!(first[length - 16..].iter().any(|&byte| byte != 0), "{length}");
      }
    }
  }
}
