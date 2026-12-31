//! The policies that decide when BLAKE3 uses threads.
//!
//! Each policy is a cost model. The fixed terms are `spawn_cost_bytes` and `merge_cost_bytes`, and the work
//! terms are the `bytes_per_core_*` fields. The values are manually maintained for each CPU family.

use crate::platform::Caps;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ParallelPolicy {
  /// The fewest input bytes that can use threads.
  pub min_bytes: usize,
  /// The fewest complete chunks that can use threads.
  pub min_chunks: usize,
  /// The most threads, with the caller. Zero means all hardware threads, and one means no threads.
  pub max_threads: u8,
  /// The cost to start one worker, as input bytes.
  pub spawn_cost_bytes: usize,
  /// The cost to merge the results, as input bytes.
  pub merge_cost_bytes: usize,
  /// The fewest bytes for each thread of an input up to `small_limit_bytes`.
  pub bytes_per_core_small: usize,
  /// The fewest bytes for each thread of an input up to `medium_limit_bytes`.
  pub bytes_per_core_medium: usize,
  /// The fewest bytes for each thread of a longer input.
  pub bytes_per_core_large: usize,
  pub small_limit_bytes: usize,
  pub medium_limit_bytes: usize,
}

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;

const DEFAULT: ParallelPolicy = ParallelPolicy {
  min_bytes: 128 * KIB,
  min_chunks: 64,
  max_threads: 0,
  spawn_cost_bytes: 24 * KIB,
  merge_cost_bytes: 16 * KIB,
  bytes_per_core_small: 256 * KIB,
  bytes_per_core_medium: 128 * KIB,
  bytes_per_core_large: 64 * KIB,
  small_limit_bytes: 256 * KIB,
  medium_limit_bytes: 2 * MIB,
};

/// The policies for one-shot input and for each update of a streaming hasher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ParallelPolicies {
  pub oneshot: ParallelPolicy,
  pub streaming: ParallelPolicy,
}

impl ParallelPolicies {
  /// The same policy for both kinds of input.
  const fn both(policy: ParallelPolicy) -> Self {
    Self {
      oneshot: policy,
      streaming: policy,
    }
  }

  /// Threads only for one-shot input.
  #[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(
      any(target_arch = "s390x", target_arch = "powerpc64"),
      feature = "nightly",
      not(feature = "portable-only")
    )
  ))]
  const fn only_oneshot(oneshot: ParallelPolicy) -> Self {
    Self {
      oneshot,
      streaming: ParallelPolicy {
        max_threads: 1,
        ..DEFAULT
      },
    }
  }

  #[must_use]
  pub(crate) fn for_caps(caps: Caps) -> Self {
    cfg_select! {
      all(target_arch = "x86_64", target_feature = "sse2") => {
        use crate::platform::caps::x86;
        const AVX512: ParallelPolicy = ParallelPolicy {
          min_bytes: 64 * KIB,
          max_threads: 8,
          bytes_per_core_small: 24 * KIB,
          bytes_per_core_medium: 105 * KIB,
          bytes_per_core_large: 1001 * KIB,
          ..DEFAULT
        };
        if !caps.has(x86::AVX512_READY) {
          return Self::both(DEFAULT);
        }
        if caps.has(x86::INTEL_SAPPHIRE_RAPIDS) {
          return Self::only_oneshot(ParallelPolicy {
            max_threads: 4,
            merge_cost_bytes: 128 * KIB,
            bytes_per_core_small: 32 * KIB,
            bytes_per_core_medium: 219 * KIB,
            bytes_per_core_large: 987 * KIB,
            small_limit_bytes: MIB,
            medium_limit_bytes: 4 * MIB,
            ..AVX512
          });
        }
        if cfg!(target_os = "linux") && caps.has(x86::AMD_ZEN5) {
          // Bench 49438422448 takes 6.6 µs for eight leaves at 256 KiB on Zen 5.
          // Allow four 16-chunk leaves at 64 KiB, where serial hashing takes 6.2 µs.
          return Self::only_oneshot(ParallelPolicy {
            spawn_cost_bytes: 6 * KIB,
            bytes_per_core_small: 16 * KIB,
            ..AVX512
          });
        }
        Self::only_oneshot(AVX512)
      }
      target_arch = "aarch64" => {
        if !caps.has(crate::platform::caps::aarch64::NEON) {
          return Self::both(DEFAULT);
        }
        Self::only_oneshot(ParallelPolicy {
          min_bytes: 64 * KIB,
          max_threads: 8,
          spawn_cost_bytes: 4 * KIB,
          merge_cost_bytes: 4 * KIB,
          bytes_per_core_small: 4 * KIB,
          bytes_per_core_medium: 105 * KIB,
          bytes_per_core_large: 1001 * KIB,
          ..DEFAULT
        })
      }
      all(
        any(target_arch = "s390x", target_arch = "powerpc64"),
        feature = "nightly",
        not(feature = "portable-only")
      ) => {
        // z13 and POWER7.
        const FIRST: ParallelPolicy = ParallelPolicy {
          min_bytes: 256 * KIB,
          min_chunks: 128,
          max_threads: 8,
          spawn_cost_bytes: 64 * KIB,
          merge_cost_bytes: 48 * KIB,
          bytes_per_core_small: 384 * KIB,
          bytes_per_core_medium: 256 * KIB,
          bytes_per_core_large: 192 * KIB,
          small_limit_bytes: 512 * KIB,
          medium_limit_bytes: 4 * MIB,
        };
        // z14 and POWER8.
        const SECOND: ParallelPolicy = ParallelPolicy {
          min_bytes: 192 * KIB,
          min_chunks: 96,
          max_threads: 8,
          spawn_cost_bytes: 56 * KIB,
          merge_cost_bytes: 40 * KIB,
          bytes_per_core_small: 320 * KIB,
          bytes_per_core_medium: 224 * KIB,
          bytes_per_core_large: 160 * KIB,
          small_limit_bytes: 384 * KIB,
          medium_limit_bytes: 3 * MIB,
        };
        // z15 and POWER10.
        const LATEST: ParallelPolicy = ParallelPolicy {
          min_bytes: 64 * KIB,
          max_threads: 4,
          bytes_per_core_small: 32 * KIB,
          bytes_per_core_medium: 362 * KIB,
          medium_limit_bytes: 8 * MIB,
          ..DEFAULT
        };
        cfg_select! {
          target_arch = "s390x" => {
            use crate::platform::caps::s390x;
            if caps.has(s390x::Z15_READY) {
              Self::only_oneshot(LATEST)
            } else if caps.has(s390x::Z14_READY) {
              Self::both(SECOND)
            } else if caps.has(s390x::Z13_READY) {
              Self::both(FIRST)
            } else {
              Self::both(DEFAULT)
            }
          }
          _ => {
            use crate::platform::caps::power;
            if caps.has(power::POWER10_READY) {
              Self::only_oneshot(LATEST)
            } else if caps.has(power::POWER9_READY) {
              Self::both(ParallelPolicy {
                max_threads: 16,
                spawn_cost_bytes: 40 * KIB,
                merge_cost_bytes: 28 * KIB,
                bytes_per_core_medium: 160 * KIB,
                bytes_per_core_large: 96 * KIB,
                ..DEFAULT
              })
            } else if caps.has(power::POWER8_READY) {
              Self::both(SECOND)
            } else if caps.has(power::POWER7_READY) {
              Self::both(FIRST)
            } else {
              Self::both(DEFAULT)
            }
          }
        }
      }
      _ => {{
        let _ = caps;
        Self::both(DEFAULT)
      }}
    }
  }
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
mod tests {
  use super::{
    super::control::{ParallelPolicyKind, parallel_admission_decision},
    *,
  };
  use crate::platform::caps::x86;

  #[test]
  fn zen5_admits_parallel_hashing_at_64_kib_with_avx512() {
    let admits = |caps, len: usize| {
      let policy = ParallelPolicies::for_caps(caps).oneshot;
      parallel_admission_decision(
        ParallelPolicyKind::Oneshot,
        policy,
        len,
        len / 1024,
        len.strict_sub(1) / 1024,
      )
      .would_parallelize
    };
    let zen5 = x86::AMD_ZEN5 | x86::AVX512_READY;
    assert!(!admits(zen5, 65535));
    assert!(!admits(x86::AVX512_READY, 65536));
    assert!(!admits(x86::AMD_ZEN5, 65536));
    if rayon::current_num_threads() > 1 {
      assert!(admits(zen5, 65536));
    }
  }
}
