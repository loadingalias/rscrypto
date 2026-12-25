//! Selects the kernel and the thread policies of this CPU.

use super::kernels::Kernel;
#[cfg(feature = "parallel")]
use super::parallel_policy::ParallelPolicies;
use crate::backend::cache::OnceCache;

static KERNEL: OnceCache<Kernel> = OnceCache::new();

/// The widest kernel that this CPU supports. It serves each input length.
#[inline]
#[must_use]
pub(crate) fn kernel() -> Kernel {
  KERNEL.get_or_init(|| {
    let caps = crate::platform::caps();
    Kernel::ALL
      .iter()
      .copied()
      .find(|kernel| caps.has(kernel.required_caps()))
      .unwrap_or(Kernel::Portable)
  })
}

#[inline]
#[must_use]
pub(crate) fn kernel_name_for_len(_len: usize) -> &'static str {
  kernel().as_str()
}

/// The shortest input that the one-lane AVX-512 loop hashes faster than one call for each block.
///
/// Zen 4 gains from two blocks. Zen 5 and Intel gain from four.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[must_use]
pub(crate) fn one_lane_loop_min_len() -> usize {
  use crate::platform::caps::x86;
  static MIN_LEN: OnceCache<usize> = OnceCache::new();
  MIN_LEN.get_or_init(|| {
    let caps = crate::platform::caps();
    let blocks = if caps.has(x86::AMD) && !caps.has(x86::AMD_ZEN5) {
      2
    } else {
      4
    };
    super::BLOCK_LEN.strict_mul(blocks)
  })
}

/// The thread policies of this CPU.
#[cfg(feature = "parallel")]
#[inline]
#[must_use]
pub(crate) fn parallel_policies() -> ParallelPolicies {
  static PARALLEL: OnceCache<ParallelPolicies> = OnceCache::new();
  PARALLEL.get_or_init(|| ParallelPolicies::for_caps(crate::platform::caps()))
}
