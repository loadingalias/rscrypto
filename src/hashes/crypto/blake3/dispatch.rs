//! Selects the kernel and the thread policies of this CPU.

use super::kernels::Kernel;
#[cfg(feature = "parallel")]
use super::parallel_policy::ParallelPolicies;
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
use super::tail::{self, TailPasses};
use crate::{backend::cache::OnceCache, platform};

/// The choices for this CPU. [`kernel`] publishes them before any hash runs.
#[derive(Clone, Copy)]
struct Dispatch {
  kernel: Kernel,
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  one_lane_loop_min_len: usize,
  #[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
    all(target_arch = "x86_64", target_feature = "sse2")
  ))]
  tail_passes: TailPasses,
}

static DISPATCH: OnceCache<Dispatch> = OnceCache::new();

/// The widest kernel that this CPU supports. It serves each input length.
#[inline]
#[must_use]
pub(crate) fn kernel() -> Kernel {
  DISPATCH.get_or_init(select).kernel
}

fn select() -> Dispatch {
  let caps = platform::caps();
  let kernel = Kernel::ALL
    .iter()
    .copied()
    .find(|kernel| caps.has(kernel.required_caps()))
    .unwrap_or(Kernel::Portable);
  Dispatch {
    kernel,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    one_lane_loop_min_len: {
      use crate::platform::caps::x86;
      // Zen 4 gains from two blocks. Zen 5 and Intel gain from four.
      let blocks = if caps.has(x86::AMD) && !caps.has(x86::AMD_ZEN5) {
        2
      } else {
        4
      };
      super::BLOCK_LEN.strict_mul(blocks)
    },
    #[cfg(any(
      all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
      all(target_arch = "x86_64", target_feature = "sse2")
    ))]
    tail_passes: tail::passes(kernel, caps),
  }
}

#[inline]
#[must_use]
pub(crate) fn kernel_name_for_len(_len: usize) -> &'static str {
  kernel().as_str()
}

/// The shortest input that the one-lane AVX-512 loop hashes faster than one call for each block.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[must_use]
pub(crate) fn one_lane_loop_min_len() -> usize {
  DISPATCH
    .get()
    .map_or(usize::MAX, |dispatch| dispatch.one_lane_loop_min_len)
}

/// The passes for a last partial chunk.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
#[inline]
#[must_use]
pub(super) fn tail_passes() -> Option<&'static TailPasses> {
  DISPATCH.get().map(|dispatch| &dispatch.tail_passes)
}

/// The thread policies of this CPU.
#[cfg(feature = "parallel")]
#[inline]
#[must_use]
pub(crate) fn parallel_policies() -> ParallelPolicies {
  static PARALLEL: OnceCache<ParallelPolicies> = OnceCache::new();
  PARALLEL.get_or_init(|| ParallelPolicies::for_caps(platform::caps()))
}
