//! Batched hashing of independent inputs.
//!
//! AVX-512 batches independent chunks with different lengths. Other SIMD kernels
//! handle equal-length unkeyed runs. Dispatch uses public lengths and preserves input order.

use super::{
  Blake3, Blake3DeriveContext, Blake3KeyedHash, IV_KEY, KEY_LEN, KEYED_HASH, OUT_LEN, digest_into, dispatch,
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use super::{SecretWords, words8_from_le_bytes_32};

impl Blake3 {
  /// Hash independent inputs under one key, preserving their order.
  ///
  /// `outputs[i]` becomes [`Self::keyed_digest`] of `inputs[i]`. This method does not allocate.
  ///
  /// Input lengths and the number of inputs are public. Each hash borrows the key.
  /// The batch clears each decoded copy of the key, including during unwinding.
  /// The caller-owned key, inputs, and output tags remain live.
  ///
  /// # Panics
  ///
  /// Panics before writing any output unless both slices have the same length.
  ///
  /// # Examples
  ///
  /// ```
  /// use rscrypto::{Blake3, Blake3KeyedHash};
  ///
  /// let key = [42; 32];
  /// let inputs: [&[u8]; 2] = [b"one", b"another message"];
  /// let mut outputs = [Blake3KeyedHash::default(); 2];
  /// Blake3::keyed_digest_batch(&key, &inputs, &mut outputs);
  /// assert!(outputs[1].ct_eq(&Blake3::keyed_digest(&key, inputs[1])).declassify());
  /// ```
  pub fn keyed_digest_batch(key: &[u8; KEY_LEN], inputs: &[&[u8]], outputs: &mut [Blake3KeyedHash]) {
    assert_eq!(
      inputs.len(),
      outputs.len(),
      "Blake3::keyed_digest_batch needs one output per input"
    );
    // SAFETY: a keyed hash is a transparent wrapper of its bytes, so the borrowed slice has the same layout.
    let outputs = unsafe { core::slice::from_raw_parts_mut(outputs.as_mut_ptr().cast(), outputs.len()) };
    digest_secret_batch(key, KEYED_HASH, inputs, outputs);
  }
}

impl Blake3DeriveContext {
  /// Derive one key from each input under this prehashed context.
  ///
  /// `outputs[i]` equals [`Blake3::derive_key_with`] for `inputs[i]`. This method does not allocate.
  ///
  /// Input lengths and the number of inputs are public. Each hash borrows the context key.
  /// The batch clears each decoded copy of the key, including during unwinding.
  /// Caller-owned key material and derived outputs remain live and are the
  /// caller's cleanup responsibility.
  ///
  /// # Panics
  ///
  /// Panics before writing any output unless both slices have the same length.
  ///
  /// # Examples
  ///
  /// ```
  /// use rscrypto::{Blake3, Blake3DeriveContext};
  ///
  /// let context = Blake3DeriveContext::new("example.com 2026 session keys");
  /// let inputs: [&[u8]; 2] = [b"first key material", b"second key material"];
  /// let mut outputs = [[0; 32]; 2];
  /// context.derive_key_batch(&inputs, &mut outputs);
  /// assert_eq!(outputs[1], Blake3::derive_key_with(&context, inputs[1]));
  /// ```
  pub fn derive_key_batch(&self, inputs: &[&[u8]], outputs: &mut [[u8; OUT_LEN]]) {
    assert_eq!(
      inputs.len(),
      outputs.len(),
      "Blake3DeriveContext::derive_key_batch needs one output per input"
    );
    digest_secret_batch(&self.key, super::DERIVE_KEY_MATERIAL, inputs, outputs);
  }
}

fn digest_secret_batch(key: &[u8; KEY_LEN], flags: u32, inputs: &[&[u8]], outputs: &mut [[u8; OUT_LEN]]) {
  let kernel = dispatch::kernel();
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  let key_words = SecretWords(words8_from_le_bytes_32(key), flags);
  let mut i = 0;
  while i < inputs.len() {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match lanes::hash16_groups(kernel, &key_words.0, flags, &inputs[i..], &mut outputs[i..]) {
      0 => {}
      hashed => {
        i = i.strict_add(hashed);
        continue;
      }
    }
    digest_into(kernel, key, flags, inputs[i], &mut outputs[i]);
    i = i.strict_add(1);
  }
}

/// Hash `inputs[i]` into `outputs[i]` with the unkeyed hash.
pub(super) fn digest_batch(inputs: &[&[u8]], outputs: &mut [[u8; OUT_LEN]]) {
  debug_assert_eq!(inputs.len(), outputs.len());
  cfg_select! {
    any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      target_arch = "aarch64",
      all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only"))
    ) => lanes::digest_batch(dispatch::kernel(), inputs, outputs),
    _ => digest_serial(inputs, outputs),
  }
}

fn digest_serial(inputs: &[&[u8]], outputs: &mut [[u8; OUT_LEN]]) {
  let kernel = dispatch::kernel();
  for (input, output) in inputs.iter().zip(outputs) {
    digest_into(kernel, &IV_KEY, 0, input, output);
  }
}

#[cfg(any(
  all(target_arch = "x86_64", target_feature = "sse2"),
  target_arch = "aarch64",
  all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only"))
))]
mod lanes {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  use super::super::{BLOCK_LEN, CHUNK_END, CHUNK_START, IV, ROOT, kernels, x86_64};
  use super::super::{CHUNK_LEN, OUT_LEN, kernels::Kernel};
  use super::digest_serial;

  /// The most inputs in one group of a kernel on this target.
  const MAX_DEGREE: usize = if cfg!(target_arch = "x86_64") { 16 } else { 4 };

  /// Hash the leading groups of sixteen inputs that fit one chunk each. Return the number of hashed inputs.
  ///
  /// A completed lane keeps its root through all later blocks of the group.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  pub(super) fn hash16_groups(
    kernel: Kernel,
    key: &[u32; 8],
    flags: u32,
    inputs: &[&[u8]],
    outputs: &mut [[u8; OUT_LEN]],
  ) -> usize {
    const DEGREE: usize = x86_64::avx512::DEGREE;
    if !kernel.has_avx512() {
      return 0;
    }
    let (groups, _) = inputs.as_chunks::<DEGREE>();
    let one_chunk = |group: &&[&[u8]; DEGREE]| group.iter().all(|input| input.len() <= CHUNK_LEN);
    let count = groups.iter().take_while(one_chunk).count();
    if count > 0 {
      kernels::scrubbed(kernel, kernels::secret(flags), || {
        for (group, out) in groups[..count].iter().zip(outputs.as_chunks_mut::<DEGREE>().0) {
          // SAFETY: dispatch checked the CPU features of the kernel, and each input fits one chunk.
          unsafe { x86_64::avx512::hash16_roots(group, key, flags, out) };
        }
      });
    }
    count.strict_mul(DEGREE)
  }

  pub(super) fn digest_batch(kernel: Kernel, inputs: &[&[u8]], outputs: &mut [[u8; OUT_LEN]]) {
    let degree = kernel.simd_degree();
    let mut rest = inputs;
    let mut rest_out = outputs;
    while let Some((first, _)) = rest.split_first() {
      let len = first.len();
      // The run of inputs that share this length, capped at one lane group.
      let group = rest.iter().take(degree).take_while(|input| input.len() == len).count();
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      if group < degree
        && let Some(inputs) = rest.get(..degree)
        && hash16_groups(kernel, &IV, 0, inputs, rest_out) == degree
      {
        rest = &rest[degree..];
        rest_out = &mut rest_out[degree..];
        continue;
      }
      let (group_inputs, next) = rest.split_at(group);
      let (group_outputs, next_out) = rest_out.split_at_mut(group);
      if group >= min_group(kernel) && (1..=CHUNK_LEN).contains(&len) {
        hash_group(kernel, len, group_inputs, group_outputs);
      } else {
        digest_serial(group_inputs, group_outputs);
      }
      rest = next;
      rest_out = next_out;
    }
  }

  /// The fewest inputs that take less time in one lane-parallel call than alone.
  ///
  /// Sixteen lanes take the time of 3.5 single inputs on Intel, and of 2.4 on Zen 5.
  const fn min_group(kernel: Kernel) -> usize {
    match kernel {
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Avx512 => 4,
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Zen5 => 3,
      _ => 2,
    }
  }

  /// Hash 2..=degree inputs of `len` bytes each, `len` in `1..=CHUNK_LEN`, in one lane-parallel call.
  ///
  /// Unused lanes repeat the first input; their outputs are discarded.
  fn hash_group(kernel: Kernel, len: usize, inputs: &[&[u8]], outputs: &mut [[u8; OUT_LEN]]) {
    debug_assert!((2..=kernel.simd_degree()).contains(&inputs.len()) && inputs.len() == outputs.len());
    debug_assert!((1..=CHUNK_LEN).contains(&len) && inputs.iter().all(|input| input.len() == len));

    let mut ptrs = [inputs[0].as_ptr(); MAX_DEGREE];
    for (ptr, input) in ptrs.iter_mut().zip(inputs) {
      *ptr = input.as_ptr();
    }
    let mut out = [[0u8; OUT_LEN]; MAX_DEGREE];

    match kernel {
      Kernel::Portable => return digest_serial(inputs, outputs),
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      _ => {
        let blocks = len.div_ceil(BLOCK_LEN);
        let padded_len = blocks.strict_mul(BLOCK_LEN);
        let last_block_len =
          u32::try_from(len.strict_sub(padded_len.strict_sub(BLOCK_LEN))).expect("a block length fits in u32");
        // The x86 kernels read whole blocks, so a partial final block needs zeroed
        // padding; scratch sized to the padded length keeps the zeroing short.
        // SAFETY: each `ptrs` passed to `hash` is readable for `padded_len` bytes: the inputs
        // themselves when `padded_len == len` (so `last_block_len == BLOCK_LEN`), otherwise
        // `with_padded_lanes::<N>` lanes with `N >= padded_len` and zeroed padding.
        // `len` in `1..=CHUNK_LEN` bounds `last_block_len` to `1..=BLOCK_LEN`.
        let hash = |ptrs: &[*const u8; MAX_DEGREE], out: &mut [[u8; OUT_LEN]; MAX_DEGREE]| unsafe {
          hash_many_x86(kernel, ptrs, blocks, last_block_len, out)
        };
        if padded_len == len {
          hash(&ptrs, &mut out);
        } else if padded_len <= BLOCK_LEN {
          with_padded_lanes::<BLOCK_LEN>(inputs, |padded| hash(padded, &mut out));
        } else if padded_len <= 4 * BLOCK_LEN {
          with_padded_lanes::<{ 4 * BLOCK_LEN }>(inputs, |padded| hash(padded, &mut out));
        } else {
          with_padded_lanes::<CHUNK_LEN>(inputs, |padded| hash(padded, &mut out));
        }
      }
      #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "portable-only")))]
      // SAFETY: the artifact requires SIMD128. Each lane, also an unused one, addresses an input of `len`
      // bytes, and `len` is in `1..=CHUNK_LEN`. The output is a separate buffer.
      Kernel::WasmSimd128 => unsafe { super::super::wasm32::hash4_roots(ptrs, len, &mut out) },
      #[cfg(target_arch = "aarch64")]
      // SAFETY: dispatch checked NEON. Each lane, also an unused one, addresses an input of `len` bytes, and
      // `len` is in `1..=CHUNK_LEN`. The output is a separate buffer.
      _ => unsafe { super::super::aarch64::hash4_roots(ptrs, len, &mut out) },
    }

    let (used, _) = out.split_at(outputs.len());
    outputs.copy_from_slice(used);
  }

  /// Copy each input into zeroed `N`-byte lane scratch and pass the lane pointers to `f`.
  ///
  /// Unused lanes repeat the first input.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  fn with_padded_lanes<const N: usize>(inputs: &[&[u8]], f: impl FnOnce(&[*const u8; MAX_DEGREE])) {
    let mut scratch = [[0u8; N]; MAX_DEGREE];
    for (lane, input) in scratch.iter_mut().zip(inputs) {
      let (prefix, _) = lane.split_at_mut(input.len());
      prefix.copy_from_slice(input);
    }
    let mut ptrs = [scratch[0].as_ptr(); MAX_DEGREE];
    for (ptr, lane) in ptrs.iter_mut().zip(&scratch[..inputs.len()]) {
      *ptr = lane.as_ptr();
    }
    f(&ptrs);
  }

  /// Hash one lane group with the owned x86 function of `kernel`.
  ///
  /// # Safety
  ///
  /// Every pointer in `ptrs` must be readable for `blocks * BLOCK_LEN` bytes,
  /// with the final block's bytes past `last_block_len` zero, and
  /// `last_block_len` must be in `1..=BLOCK_LEN`.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  unsafe fn hash_many_x86(
    kernel: Kernel,
    ptrs: &[*const u8; MAX_DEGREE],
    blocks: usize,
    last_block_len: u32,
    out: &mut [[u8; OUT_LEN]; MAX_DEGREE],
  ) {
    macro_rules! hash_many {
      ($module:ident :: $kernel:ident) => {{
        const DEGREE: usize = x86_64::$module::DEGREE;
        let (lane_ptrs, _) = ptrs
          .split_first_chunk::<DEGREE>()
          .expect("MAX_DEGREE covers every x86 degree");
        // SAFETY: dispatch chose this kernel only after it detected its target features. The caller
        // guarantees that each lane pointer is readable for `blocks * BLOCK_LEN` bytes. `hash_group`
        // bounds `last_block_len` to `1..=BLOCK_LEN`, and `out` holds `MAX_DEGREE >= DEGREE` outputs.
        unsafe {
          x86_64::$module::$kernel(
            x86_64::HashManyRequest {
              inputs: lane_ptrs,
              blocks,
              key: &IV,
              counter: 0,
              increment_counter: false,
              flags: 0,
              flags_start: CHUNK_START,
              flags_end: CHUNK_END | ROOT,
              out: out.as_mut_ptr().cast::<u8>(),
            },
            last_block_len,
          )
        }
      }};
    }
    match kernel {
      Kernel::X86Avx512 | Kernel::X86Zen5 => hash_many!(avx512::hash16),
      Kernel::X86Avx2 => hash_many!(avx2::hash8_owned_with_last_block_len),
      _ => hash_many!(sse41::hash4_with_last_block_len),
    }
  }

  #[cfg(test)]
  mod tests {
    use super::{
      super::super::{IV_KEY, digest_oneshot},
      *,
    };

    /// Every lane kernel the CPU supports matches the one-shot path for every
    /// one-chunk length, full and partial lane groups, and unaligned inputs.
    #[test]
    fn every_available_lane_kernel_matches_one_shot() {
      let data: alloc::vec::Vec<u8> = (0..MAX_DEGREE * (CHUNK_LEN + 1) + 1)
        .map(|i| u8::try_from(i % 251).expect("fits in u8"))
        .collect();
      let caps = crate::platform::caps();
      for &kernel in Kernel::ALL.iter().filter(|kernel| caps.has(kernel.required_caps())) {
        for len in 0..=CHUNK_LEN + 1 {
          // Offset by one byte so no input is aligned.
          let inputs: alloc::vec::Vec<&[u8]> = data[1..]
            .chunks_exact(len.max(1))
            .take(MAX_DEGREE)
            .map(|chunk| &chunk[..len])
            .collect();
          for count in [2, kernel.simd_degree(), MAX_DEGREE] {
            let mut outputs = alloc::vec![[0u8; OUT_LEN]; count];
            digest_batch(kernel, &inputs[..count], &mut outputs);
            for (input, output) in inputs.iter().zip(&outputs) {
              assert_eq!(
                *output,
                digest_oneshot(kernel, &IV_KEY, 0, input),
                "{kernel:?} len={len} count={count}"
              );
            }
          }
        }
      }
    }
  }
}
