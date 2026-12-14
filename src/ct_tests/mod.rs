//! Constant-time entry points for the release-profile library tests.

mod dudect;
mod leaves;
#[cfg(all(
  target_os = "linux",
  any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "powerpc64", target_endian = "little"),
    target_arch = "s390x",
    target_arch = "riscv64"
  )
))]
mod memcheck;
mod mldsa;
mod operations;
mod poly1305;
mod quic_lb;
mod retention;
mod siphash;
