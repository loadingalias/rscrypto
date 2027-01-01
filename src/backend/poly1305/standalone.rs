//! Arithmetic owner and backend dispatch for the standalone Poly1305 authenticator.
//!
//! On 64-bit targets the accumulator has radix 2^64. One scalar chain takes short inputs. Longer
//! inputs take the AVX-512 IFMA kernel on x86-64 with AVX-512F and AVX-512 IFMA, the NEON kernel
//! (alone, or beside four scalar chains for long inputs) on AArch64, and four scalar chains
//! elsewhere. Dispatch is resolved once per call from the cached CPU capabilities. Other targets, and
//! builds with `portable-only`, run the radix-2^26 portable authority.
//!
//! Each step runs in a frame of its own. The compiler can spill key material there, and the scrub
//! after the step clears it.

use crate::backend::stack::scrubbed;

/// Eight-byte words of stack that one scalar chain can use. The complete state of the chain fits in
/// the registers of AArch64. But a system can reserve one of them, as Windows does with `x18`. Then the
/// chain saves a register of its caller.
const CHAIN_SCRUB_WORDS: usize = cfg_select! {
  all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    not(feature = "portable-only")
  ) => 0,
  all(target_arch = "aarch64", not(feature = "portable-only")) => 8,
  all(target_arch = "x86_64", not(feature = "portable-only")) => 32,
  any(target_arch = "powerpc64", target_arch = "s390x") => 104,
  _ => 72,
};

cfg_select! {
  all(target_pointer_width = "64", not(feature = "portable-only")) => {
    pub(crate) use super::scalar64::State;
    use super::scalar64::one_chain_tag;

    /// Eight-byte words of stack that [`absorb_long`] can use.
    const LONG_SCRUB_WORDS: usize = cfg_select! {
      target_arch = "x86_64" => 208,
      target_arch = "aarch64" => 176,
      _ => 144,
    };

    /// Fewest blocks that leave the scalar chain on this target.
    const LONG_MIN_BLOCKS: usize = {
      let wide = super::scalar64::WIDE_MIN_BLOCKS;
      let vector = cfg_select! {
        all(target_arch = "x86_64", target_feature = "sse2") => super::x86_64_ifma::MIN_BLOCKS,
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon") => {
          super::aarch64_neon::MIN_BLOCKS
        }
        _ => wide,
      };
      if vector < wide { vector } else { wide }
    };

    /// Absorbs at least [`LONG_MIN_BLOCKS`] full blocks. Keeping it out of line keeps the register
    /// saves of the vector kernels out of the short path.
    #[inline(never)]
    fn absorb_long(state: &mut State, blocks: &[[u8; 16]]) {
      #[cfg(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
      ))]
      let caps = cfg_select! {
        feature = "std" => crate::platform::caps(),
        _ => crate::platform::caps_static(),
      };

      scrubbed::<LONG_SCRUB_WORDS, _>(true, || {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if blocks.len() >= super::x86_64_ifma::MIN_BLOCKS {
          use crate::platform::caps::x86;
          if caps.has(x86::AVX512F.union(x86::AVX512IFMA)) {
            // AMD cores issue 512-bit integer work on four ports with two-cycle latency, so the shorter
            // dependency chain of the fused final pass pays there.
            let fuse_final = caps.has(x86::AMD);
            // SAFETY: the capability check above establishes AVX-512F and AVX-512 IFMA.
            unsafe { super::x86_64_ifma::absorb_blocks(state, blocks, fuse_final) };
            return;
          }
        }

        #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
        if blocks.len() >= super::aarch64_neon::MIN_BLOCKS {
          use crate::platform::caps::aarch64;
          // NEON is a compile-time feature here; the check keeps capability overrides authoritative.
          if caps.has(aarch64::NEON) {
            if blocks.len() >= super::aarch64_neon::HYBRID_MIN_BLOCKS {
              super::aarch64_neon::absorb_blocks_hybrid(state, blocks);
            } else {
              super::aarch64_neon::absorb_blocks(state, blocks);
            }
            return;
          }
        }

        if blocks.len() >= super::scalar64::WIDE_MIN_BLOCKS {
          state.absorb_blocks_wide(blocks);
        } else {
          state.absorb_blocks(blocks);
        }
      });
    }
  }
  _ => {
    pub(crate) use super::State;

    impl State {
      fn absorb_blocks(&mut self, blocks: &[[u8; 16]]) {
        for block in blocks {
          self.compute_block_portable(block, false);
        }
      }

      /// The tag after a final `fragment` of 0 to 15 bytes, which takes a byte of one and zeros.
      fn finish(&mut self, fragment: &[u8]) -> [u8; 16] {
        if !fragment.is_empty() {
          let mut block = [0u8; 16];
          block[..fragment.len()].copy_from_slice(fragment);
          block[fragment.len()] = 1;
          self.compute_block_portable(&block, true);
        }
        self.tag()
      }
    }

    fn one_chain_tag(key: &[u8; 32], blocks: &[[u8; 16]], fragment: &[u8]) -> [u8; 16] {
      let mut state = State::new(key);
      state.absorb_blocks(blocks);
      state.finish(fragment)
    }
  }
}

/// Writes the tag of `message` to `tag`.
#[inline(always)]
pub(crate) fn authenticate(key: &[u8; 32], message: &[u8], tag: &mut [u8; 16]) {
  let (blocks, fragment) = message.as_chunks::<16>();
  #[cfg(all(target_pointer_width = "64", not(feature = "portable-only")))]
  if blocks.len() >= LONG_MIN_BLOCKS {
    let mut state = State::new(key);
    absorb_long(&mut state, blocks);
    return finish(&mut state, fragment, tag);
  }
  scrubbed::<CHAIN_SCRUB_WORDS, _>(CHAIN_SCRUB_WORDS != 0, || *tag = one_chain_tag(key, blocks, fragment));
}

/// Absorbs full blocks, each with its 2^128 bit.
#[inline(always)]
pub(crate) fn absorb_blocks(state: &mut State, blocks: &[[u8; 16]]) {
  #[cfg(all(target_pointer_width = "64", not(feature = "portable-only")))]
  if blocks.len() >= LONG_MIN_BLOCKS {
    return absorb_long(state, blocks);
  }
  scrubbed::<CHAIN_SCRUB_WORDS, _>(CHAIN_SCRUB_WORDS != 0, || state.absorb_blocks(blocks));
}

/// Writes the tag after a final `fragment` of 0 to 15 bytes to `tag`.
#[inline(always)]
pub(crate) fn finish(state: &mut State, fragment: &[u8], tag: &mut [u8; 16]) {
  scrubbed::<CHAIN_SCRUB_WORDS, _>(CHAIN_SCRUB_WORDS != 0, || *tag = state.finish(fragment));
}

#[cfg(all(test, target_pointer_width = "64", not(feature = "portable-only")))]
mod tests {
  use alloc::{vec, vec::Vec};

  use super::super::{State as Portable, scalar64::State as Scalar};

  /// The radix-2^26 portable authority's tag for `message`.
  fn portable_tag(key: &[u8; 32], message: &[u8]) -> [u8; 16] {
    let mut state = Portable::new(key);
    let (blocks, rest) = message.as_chunks::<16>();
    for block in blocks {
      state.compute_block_portable(block, false);
    }
    if !rest.is_empty() {
      let mut block = [0u8; 16];
      block[..rest.len()].copy_from_slice(rest);
      block[rest.len()] = 1;
      state.compute_block_portable(&block, true);
    }
    state.tag()
  }

  /// The tag of `message` with its full blocks absorbed by `absorb`.
  fn backend_tag(key: &[u8; 32], message: &[u8], absorb: fn(&mut Scalar, &[[u8; 16]])) -> [u8; 16] {
    let mut state = Scalar::new(key);
    let (blocks, fragment) = message.as_chunks::<16>();
    absorb(&mut state, blocks);
    state.finish(fragment)
  }

  fn keys() -> Vec<[u8; 32]> {
    let mut patterned = [0u8; 32];
    for (index, byte) in patterned.iter_mut().enumerate() {
      let [low, ..] = index.strict_mul(29).strict_add(13).to_le_bytes();
      *byte = low;
    }
    // All-ones keys keep every clamped limb and the pad at their bounds; zero keys check the pad
    // and the zero multiplier.
    vec![[0xff; 32], [0; 32], patterned, [0x5a; 32]]
  }

  /// Compares `absorb` with the portable authority on lengths, alignments, and carry-heavy inputs.
  ///
  /// Lengths 0 to 1100 cross every vector group and remainder size; offsets move the input across
  /// every alignment within a cache line. All-ones messages keep every limb at its bound.
  fn exercise(absorb: fn(&mut Scalar, &[[u8; 16]])) {
    let mut buffer = vec![0u8; 70_000];
    for (index, byte) in buffer.iter_mut().enumerate() {
      let [low, ..] = index.strict_mul(131).strict_add(index >> 7).to_le_bytes();
      *byte = low;
    }
    let ones = vec![0xffu8; 70_000];
    for key in keys() {
      for len in 0..=1100usize {
        for offset in [0usize, 1, 7, 33] {
          let message = &buffer[offset..offset.strict_add(len)];
          assert_eq!(
            backend_tag(&key, message, absorb),
            portable_tag(&key, message),
            "len {len}, offset {offset}"
          );
        }
        assert_eq!(
          backend_tag(&key, &ones[..len], absorb),
          portable_tag(&key, &ones[..len]),
          "ones {len}"
        );
      }
      for len in [127usize, 128, 129, 255, 256, 257, 271, 1024, 1039] {
        for offset in 0..64usize {
          let message = &buffer[offset..offset.strict_add(len)];
          assert_eq!(
            backend_tag(&key, message, absorb),
            portable_tag(&key, message),
            "len {len}, offset {offset}"
          );
        }
      }
      for len in [2047usize, 2048, 4111, 16_384, 16_401, 65_541] {
        let message = &buffer[3..3usize.strict_add(len)];
        assert_eq!(
          backend_tag(&key, message, absorb),
          portable_tag(&key, message),
          "len {len}"
        );
        assert_eq!(
          backend_tag(&key, &ones[..len], absorb),
          portable_tag(&key, &ones[..len]),
          "ones {len}"
        );
      }
    }
  }

  #[test]
  fn scalar_matches_portable() {
    exercise(Scalar::absorb_blocks);
  }

  #[test]
  fn wide_scalar_matches_portable() {
    exercise(Scalar::absorb_blocks_wide);
  }

  #[test]
  fn dispatched_blocks_match_portable() {
    exercise(super::absorb_blocks);
  }

  #[test]
  fn one_shot_matches_portable() {
    let message: Vec<u8> = (0..=u8::MAX).cycle().take(1100).collect();
    for key in keys() {
      for len in 0..=message.len() {
        let mut tag = [0; 16];
        super::authenticate(&key, &message[..len], &mut tag);
        assert_eq!(tag, portable_tag(&key, &message[..len]), "len {len}");
      }
    }
  }

  #[test]
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn avx512_ifma_matches_portable() {
    use crate::platform::caps::x86;
    if !crate::platform::caps().has(x86::AVX512F.union(x86::AVX512IFMA)) {
      return;
    }
    exercise(|state, blocks| {
      // SAFETY: the capability check above establishes AVX-512F and AVX-512 IFMA.
      unsafe { super::super::x86_64_ifma::absorb_blocks(state, blocks, false) }
    });
    exercise(|state, blocks| {
      // SAFETY: the capability check above establishes AVX-512F and AVX-512 IFMA.
      unsafe { super::super::x86_64_ifma::absorb_blocks(state, blocks, true) }
    });
  }

  #[test]
  #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
  fn neon_matches_portable() {
    exercise(super::super::aarch64_neon::absorb_blocks);
  }

  #[test]
  #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
  fn neon_scalar_hybrid_matches_portable() {
    exercise(super::super::aarch64_neon::absorb_blocks_hybrid);
  }
}
