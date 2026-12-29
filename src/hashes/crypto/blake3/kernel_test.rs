use alloc::{vec, vec::Vec};

use super::{Blake3, kernels::Kernel};
use crate::traits::{Digest as _, Xof as _};

const KEY: &[u8; 32] = b"whats the Elvish word for friend";
const CONTEXT: &str = "BLAKE3 2019-12-27 16:29:52 test vectors context";

/// The kernels that this CPU can run. Each CPU with AVX-512 can run the kernel for Zen 5.
fn available_kernels() -> impl Iterator<Item = Kernel> {
  let caps = crate::platform::caps();
  Kernel::ALL.iter().copied().filter(move |kernel| {
    let required = match kernel {
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      Kernel::X86Zen5 => Kernel::X86Avx512.required_caps(),
      _ => kernel.required_caps(),
    };
    caps.has(required)
  })
}

fn with_kernel(mut hasher: Blake3, kernel: Kernel) -> Blake3 {
  hasher.chunk_state.kernel = kernel;
  hasher
}

fn pattern(len: usize) -> Vec<u8> {
  (0..len)
    .map(|i| u8::try_from(i % 251).expect("test pattern byte fits in u8"))
    .collect()
}

#[test]
fn all_kernels_match_official_crate_and_streaming_splits() {
  use super::{IV_KEY, KEYED_HASH, digest_oneshot};

  let lens = cfg_select! {
    miri => [0usize, 1, 63, 64, 65, 1023, 1024, 1025, 2048],
    _ => [
      0usize, 1, 2, 3, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 10_000,
    ],
  };
  let chunks = cfg_select! {
    miri => [1usize, 31, 32, 63, 64, 65, 256],
    _ => [1usize, 7, 31, 32, 63, 64, 65, 256, 1024, 4096],
  };

  for kernel in available_kernels() {
    for &len in &lens {
      let storage = pattern(len.strict_add(1));
      for msg in [&storage[..len], &storage[1..]] {
        // Hash mode.
        let ours = digest_oneshot(kernel, &IV_KEY, 0, msg);
        let expected = *blake3::hash(msg).as_bytes();
        assert_eq!(ours, expected, "blake3 hash mismatch for kernel={}", kernel.as_str());

        // Streaming chunking patterns.
        for &chunk in &chunks {
          let mut h = with_kernel(Blake3::new(), kernel);
          for part in msg.chunks(chunk) {
            h.update(part);
          }
          assert_eq!(
            h.finalize(),
            ours,
            "blake3 streaming mismatch kernel={} len={} chunk={}",
            kernel.as_str(),
            len,
            chunk
          );
        }

        // Keyed hash mode.
        {
          let mut h = with_kernel(Blake3::new_keyed(KEY), kernel);
          for part in msg.chunks(63) {
            h.update(part);
          }
          let ours = h.finalize();
          let expected = *blake3::keyed_hash(KEY, msg).as_bytes();
          assert_eq!(
            digest_oneshot(kernel, KEY, KEYED_HASH, msg),
            expected,
            "{kernel:?} len={len}"
          );
          assert_eq!(ours, expected, "blake3 keyed mismatch kernel={}", kernel.as_str());
        }

        // Derive-key mode.
        {
          let mut h = with_kernel(Blake3::new_derive_key(CONTEXT), kernel);
          for part in msg.chunks(65) {
            h.update(part);
          }
          let ours = h.finalize();
          let expected = {
            let mut hh = blake3::Hasher::new_derive_key(CONTEXT);
            hh.update(msg);
            *hh.finalize().as_bytes()
          };
          assert_eq!(ours, expected, "blake3 derive mismatch kernel={}", kernel.as_str());
        }
      }
    }
  }
}

/// The kernels for one lane load a short last block from the input. Each length ends at the end of a page, where
/// such a load would reach the next page, and at a place without a page end near it.
#[test]
fn one_chunk_inputs_match_official_crate_at_each_length_and_page_end() {
  use super::{IV_KEY, KEYED_HASH, digest_oneshot};

  const PAGE_LEN: usize = 4096;
  let storage = pattern(3 * PAGE_LEN);
  let page_end = 2 * PAGE_LEN - storage.as_ptr().addr() % PAGE_LEN;
  let lens = cfg_select! {
    miri => [0usize, 1, 33, 64, 65, 1000].into_iter(),
    _ => 0..=1024usize,
  };
  for len in lens {
    for end in [page_end, page_end - 1, page_end + 1500] {
      let msg = &storage[end - len..end];
      let hash = *blake3::hash(msg).as_bytes();
      let mut root_block = [0u8; 64];
      blake3::Hasher::new().update(msg).finalize_xof().fill(&mut root_block);
      let keyed = *blake3::keyed_hash(KEY, msg).as_bytes();
      for kernel in available_kernels() {
        let context = alloc::format!("{kernel:?} len={len} end={end}");
        assert_eq!(digest_oneshot(kernel, &IV_KEY, 0, msg), hash, "{context}");
        assert_eq!(digest_oneshot(kernel, KEY, KEYED_HASH, msg), keyed, "{context}");
        let mut hasher = with_kernel(Blake3::new(), kernel);
        hasher.update(msg);
        assert_eq!(hasher.finalize(), hash, "{context}");
        let mut output = [0u8; 64];
        hasher.finalize_xof().squeeze(&mut output);
        assert_eq!(output, root_block, "{context}");
      }
    }
  }
}

/// Each kernel splits a long output into its group widths. The second read crosses output block 2^32, so
/// the high word of the counter changes within a group.
#[test]
fn long_xof_output_matches_official_crate_for_forced_kernels() {
  let data = pattern(1234);

  for kernel in available_kernels() {
    let mut h = with_kernel(Blake3::new(), kernel);
    h.update(&data);
    let mut xof = h.finalize_xof();
    let mut reference = blake3::Hasher::new().update(&data).finalize_xof();
    // The rest of one block, then groups of 16, 8, 4, and 2 blocks, and the start of one more block.
    for position in [5, (1 << 38) - 187] {
      let (mut ours, mut expected) = ([0u8; 2000], [0u8; 2000]);
      xof.set_position(position);
      xof.squeeze(&mut ours);
      reference.set_position(position);
      reference.fill(&mut expected);
      assert_eq!(
        ours,
        expected,
        "blake3 xof mismatch kernel={} position={position}",
        kernel.as_str()
      );
    }
  }
}

#[test]
fn single_chunk_xof_prefix_matches_official_crate_for_forced_kernels() {
  let lens = [0usize, 1, 63, 64, 65, 511, 1024];

  for kernel in available_kernels() {
    for &len in &lens {
      let msg = pattern(len);

      let mut ours = [0u8; 96];
      {
        let mut h = with_kernel(Blake3::new(), kernel);
        for part in msg.chunks(13) {
          h.update(part);
        }
        let mut xof = h.finalize_xof();
        xof.squeeze(&mut ours[..32]);
        xof.squeeze(&mut ours[32..]);
      }

      let mut expected = [0u8; 96];
      {
        let mut h = blake3::Hasher::new();
        for part in msg.chunks(13) {
          h.update(part);
        }
        let mut xof = h.finalize_xof();
        xof.fill(&mut expected[..32]);
        xof.fill(&mut expected[32..]);
      }

      assert_eq!(
        ours,
        expected,
        "single-chunk xof mismatch kernel={} len={len}",
        kernel.as_str()
      );
    }
  }
}

#[test]
fn oneshot_digest_matches_official_crate() {
  let lens = cfg_select! {
    miri => [0usize, 1, 63, 64, 65, 1023, 1024, 1025, 2049, 4096, 8192],
    _ => [
      0usize, 1, 2, 3, 63, 64, 65, 1023, 1024, 1025, 2047, 2048, 2049, 4096, 8192, 65_536, 1_048_576,
    ],
  };

  for &len in &lens {
    let msg = pattern(len);
    let ours = Blake3::digest(&msg);
    let expected = *blake3::hash(&msg).as_bytes();
    assert_eq!(ours, expected, "blake3 oneshot mismatch len={len}");
  }
}

#[test]
fn oneshot_keyed_and_derive_match_official_crate() {
  let lens = cfg_select! {
    miri => [0usize, 1, 64, 65, 1024, 4096],
    _ => [0usize, 1, 3, 64, 65, 1024, 4096, 10_000],
  };

  for &len in &lens {
    let msg = pattern(len);

    let ours = Blake3::keyed_digest(KEY, &msg);
    let expected = *blake3::keyed_hash(KEY, &msg).as_bytes();
    assert_eq!(ours.as_bytes(), &expected, "blake3 keyed oneshot mismatch len={len}");

    let ours = Blake3::derive_key(CONTEXT, &msg);
    let expected = blake3::derive_key(CONTEXT, &msg);
    assert_eq!(ours, expected, "blake3 derive-key oneshot mismatch len={len}");
  }
}

#[test]
fn hash_many_unaligned_tails_match_independent_cvs() {
  use blake3::hazmat::HasherExt as _;

  use super::{CHUNK_LEN, DERIVE_KEY_MATERIAL, IV, KEYED_HASH, OUT_LEN, kernels};

  let context_key = blake3::hazmat::hash_derive_key_context(CONTEXT);
  let words = |bytes: &[u8; 32]| {
    core::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("key word")))
  };
  let modes = [
    (0, IV, blake3::Hasher::new()),
    (KEYED_HASH, words(KEY), blake3::Hasher::new_keyed(KEY)),
    (
      DERIVE_KEY_MATERIAL,
      words(&context_key),
      blake3::Hasher::new_from_context_key(&context_key),
    ),
  ];

  // Include each remainder before and after each group width, and pairs of groups. The high
  // counter crosses the low-word boundary inside both vector groups and tails.
  for num_chunks in (1usize..=17).chain([24, 25, 31, 32, 33]) {
    let message = pattern(num_chunks * CHUNK_LEN);
    let out_len = num_chunks * OUT_LEN;
    for counter in [0u64, (1u64 << 32) - 3] {
      for (flags, key, initial) in &modes {
        let mut expected = Vec::with_capacity(out_len);
        for (index, chunk) in message.as_chunks::<CHUNK_LEN>().0.iter().enumerate() {
          let mut oracle = initial.clone();
          let chunk_counter = counter + u64::try_from(index).expect("chunk index fits");
          oracle.set_input_offset(chunk_counter * 1024).update(chunk);
          expected.extend_from_slice(&oracle.finalize_non_root());
        }
        for input_offset in [0usize, 1, 4, 7, 8, 15] {
          let mut input = vec![0u8; message.len() + 32];
          let input_start = (16 - input.as_ptr() as usize % 16) % 16 + input_offset;
          input[input_start..input_start + message.len()].copy_from_slice(&message);
          for output_offset in [0usize, 1, 3, 4, 7] {
            for kernel in available_kernels() {
              let mut output = vec![0xa5u8; out_len + 32];
              let start = (16 - output.as_ptr() as usize % 16) % 16 + output_offset;
              let end = start + out_len;
              let (chunks, _) = input[input_start..input_start + message.len()].as_chunks::<CHUNK_LEN>();
              // SAFETY: the CPU supports the kernel, and the output is a separate allocation with one
              // chaining value for each chunk.
              unsafe {
                kernels::hash_many(kernel, chunks, key, counter, *flags, output[start..end].as_mut_ptr());
              }
              assert_eq!(
                output[start..end],
                expected,
                "CVs: kernel={}, chunks={num_chunks}, counter={counter}, flags={flags}, in={input_offset}, out={output_offset}",
                kernel.as_str()
              );
              assert!(
                output[..start].iter().all(|&byte| byte == 0xa5),
                "output prefix overwritten"
              );
              assert!(
                output[end..].iter().all(|&byte| byte == 0xa5),
                "output suffix overwritten"
              );
            }
          }
        }
      }
    }
  }
}

#[cfg(all(feature = "std", not(miri)))]
#[test]
fn large_inputs_match_official_crate() {
  // This is sized to reliably cross the std-only parallelization thresholds.
  // If the test runner only exposes 1 CPU, we still validate correctness,
  // but the parallel path may not execute.
  let lens = [
    64 * 1024 - 1,
    64 * 1024,
    64 * 1024 + 1,
    256 * 1024 - 1,
    256 * 1024,
    256 * 1024 + 1,
    512 * 1024 + 123,
    4 * 1024 * 1024 + 17,
  ];

  for &len in &lens {
    let storage = pattern(len + 1);
    let msg = &storage[..len];

    // One-shot hashing (may take the parallel path).
    let ours = Blake3::digest(msg);
    let expected = *blake3::hash(msg).as_bytes();
    assert_eq!(ours, expected, "blake3 oneshot mismatch len={}", len);

    // Streaming hashing with a single large update (may take the parallel path).
    let mut h = Blake3::new();
    h.update(msg);
    let ours_stream = h.finalize();
    assert_eq!(ours_stream, expected, "blake3 streaming mismatch len={}", len);

    // Keyed hash one-shot.
    let ours_keyed = Blake3::keyed_digest(KEY, msg);
    let expected_keyed = *blake3::keyed_hash(KEY, msg).as_bytes();
    assert_eq!(
      ours_keyed.as_bytes(),
      &expected_keyed,
      "blake3 keyed mismatch len={}",
      len
    );

    // Derive-key one-shot.
    let ours_derived = Blake3::derive_key(CONTEXT, msg);
    let expected_derived = {
      let mut hh = blake3::Hasher::new_derive_key(CONTEXT);
      hh.update(msg);
      *hh.finalize().as_bytes()
    };
    assert_eq!(ours_derived, expected_derived, "blake3 derive-key mismatch len={}", len);
    // Unaligned input and an output that crosses the first XOF block.
    let mut actual = [0; 65];
    let mut reference = [0; 65];
    Blake3::xof(&storage[1..]).squeeze(&mut actual);
    blake3::Hasher::new()
      .update(&storage[1..])
      .finalize_xof()
      .fill(&mut reference);
    assert_eq!(actual, reference, "blake3 XOF mismatch len={len}");
  }
}

/// A small tree takes the entry points, for the hash and for the output stream. The `parallel` feature sends
/// large one-shot inputs to threads, so this drives the tree of leaf groups directly. The chunk counts end a
/// final group of one or 32 chunks, fill level 0 at the end, end at a block edge, close one block, merge
/// two blocks, and fold a two-block stack.
#[cfg(not(miri))]
#[test]
fn oneshot_tree_matches_upstream_at_level_and_block_edges() {
  use super::{
    CHUNK_LEN, DERIVE_KEY_MATERIAL, IV, KEYED_HASH, OneshotTree, SMALL_TREE, digest_oneshot, words8_to_le_bytes,
    xof_oneshot,
  };

  let words = |bytes: &[u8; 32]| {
    core::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("key word")))
  };
  let context_key = blake3::hazmat::hash_derive_key_context(CONTEXT);
  let modes = [
    (0, IV, blake3::Hasher::new()),
    (KEYED_HASH, words(KEY), blake3::Hasher::new_keyed(KEY)),
    (DERIVE_KEY_MATERIAL, words(&context_key), {
      use blake3::hazmat::HasherExt as _;
      blake3::Hasher::new_from_context_key(&context_key)
    }),
  ];
  // (chunks, bytes in the last chunk). Each chunk count to 33 with three tails reaches each choice
  // of the final-group policy on the running CPU.
  let tails = (2usize..=33).flat_map(|chunks| [1usize, 65, CHUNK_LEN - 1].map(|last| (chunks, last)));
  let shapes = [
    (2usize, CHUNK_LEN),
    (16, CHUNK_LEN),
    (17, CHUNK_LEN),
    (32, CHUNK_LEN),
    (33, CHUNK_LEN),
    (50, CHUNK_LEN - 1),
    (64, CHUNK_LEN),
    (65, 1),
    (1024, CHUNK_LEN),
    (1025, 1),
    (1056, CHUNK_LEN),
    (2048, CHUNK_LEN),
    (2049, 1),
    (3073, 1),
  ]
  .into_iter()
  .chain(tails);
  // One leading byte keeps the input off any alignment boundary.
  let storage = pattern(3073 * CHUNK_LEN + 1);
  for kernel in available_kernels() {
    for (chunks, last) in shapes.clone() {
      let data = &storage[1..=(chunks - 1) * CHUNK_LEN + last];
      for (flags, key, reference) in &modes {
        let context = alloc::format!("{kernel:?} chunks={chunks} last={last} flags={flags}");
        let mut want = [0u8; 131];
        reference.clone().update(data).finalize_xof().fill(&mut want);
        let mut root = if chunks <= SMALL_TREE {
          let hash = digest_oneshot(kernel, &words8_to_le_bytes(key), *flags, data);
          assert_eq!(hash, want[..32], "{context}");
          xof_oneshot(kernel, key, *flags, data)
        } else {
          OneshotTree::new(kernel, key, *flags).root_output(data)
        };
        let mut got = [0u8; 131];
        root.squeeze(&mut got);
        assert_eq!(got, want, "{context}");
      }
    }
  }
}

/// Each pass hashes one or more complete chunks with a partial chunk. Its complete CVs,
/// and the partial CV that its retained state finishes, must equal independent upstream CVs.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
#[test]
fn partial_lane_passes_match_upstream_for_each_lane_count() {
  use blake3::hazmat::HasherExt as _;

  use super::{
    BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, DERIVE_KEY_MATERIAL, IV, KEYED_HASH,
    kernels::{self, InputFlags},
    tail::{has_passes, hash_lanes},
    words8_to_le_bytes,
  };

  let widths: &[u8] = cfg_select! {
    target_arch = "aarch64" => &[4],
    _ => &[4, 8, 16],
  };
  let caps = crate::platform::caps();
  let kernels = Kernel::ALL
    .iter()
    .filter(|&&kernel| has_passes(kernel) && caps.has(kernel.required_caps()));
  let words = |bytes: &[u8; 32]| {
    core::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("key word")))
  };
  let context_key = blake3::hazmat::hash_derive_key_context(CONTEXT);
  let modes = [
    (0, IV, blake3::Hasher::new()),
    (KEYED_HASH, words(KEY), blake3::Hasher::new_keyed(KEY)),
    (
      DERIVE_KEY_MATERIAL,
      words(&context_key),
      blake3::Hasher::new_from_context_key(&context_key),
    ),
  ];
  let upstream_cv = |hasher: &blake3::Hasher, chunk: u64, bytes: &[u8]| {
    hasher
      .clone()
      .set_input_offset(chunk * 1024)
      .update(bytes)
      .finalize_non_root()
  };
  // One leading byte keeps the input off any alignment boundary, and a nonzero counter gives
  // each lane a distinct counter.
  let storage = pattern(16 * CHUNK_LEN + 1);
  let counter = 5u64;
  let shapes = kernels.flat_map(|&kernel| {
    widths
      .iter()
      .flat_map(move |&lanes| (1..usize::from(lanes)).map(move |whole| (kernel, lanes, whole)))
  });
  for (kernel, lanes, whole) in shapes {
    // A chunk that stays open has at least two blocks.
    let ends = [1usize, 63, 64, 65, 128, CHUNK_LEN - 1].map(|partial| (partial, CHUNK_END));
    let open = [65usize, 128, 129, CHUNK_LEN - 1].map(|partial| (partial, 0));
    for (partial, last) in ends.into_iter().chain(open) {
      let input = &storage[1..=whole * CHUNK_LEN + partial];
      for (each, key, reference) in &modes {
        let context = alloc::format!("{kernel:?} lanes={lanes} whole={whole} partial={partial} last={last} {each}");
        let mut out = [[0u8; 32]; 16];
        let flags = InputFlags {
          each: *each,
          first: CHUNK_START,
          last,
        };
        // SAFETY: the selected kernel's CPU features were checked above. `input` holds `whole`
        // complete chunks, within the kernel's width, and a partial chunk. `out` has a slot for each.
        let blocks = unsafe { hash_lanes(kernel, lanes, input, key, counter, flags, out.as_mut_ptr().cast()) };
        for (lane, cv) in out.iter().enumerate().take(whole) {
          let chunk = &input[lane * CHUNK_LEN..(lane + 1) * CHUNK_LEN];
          let expected = upstream_cv(reference, counter + lane as u64, chunk);
          assert_eq!(*cv, expected, "{context} lane={lane}");
        }
        let blocks = usize::from(blocks);
        if last == 0 || blocks * BLOCK_LEN < partial {
          assert_eq!(blocks, (partial - 1) / BLOCK_LEN, "{context}");
          let rest = &input[whole * CHUNK_LEN + blocks * BLOCK_LEN..];
          let mut block = [0u8; BLOCK_LEN];
          block[..rest.len()].copy_from_slice(rest);
          let start = if blocks == 0 { CHUNK_START } else { 0 };
          let mut partial_cv = words(&out[whole]);
          kernels::compress_block(
            Kernel::Portable,
            &mut partial_cv,
            &block,
            counter + whole as u64,
            u32::try_from(rest.len()).expect("block length"),
            each | start | CHUNK_END,
          );
          out[whole] = words8_to_le_bytes(&partial_cv);
        }
        let expected = upstream_cv(reference, counter + whole as u64, &input[whole * CHUNK_LEN..]);
        assert_eq!(out[whole], expected, "{context} partial lane");
      }
    }
  }
}

/// A second update starts at the chunk counter that the first leaves. When the pass table takes
/// its tail, the forest follows the canonical subtrees of that counter. The hash of the whole
/// message must equal upstream's.
#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
#[test]
fn partial_forests_after_unaligned_leads_match_upstream() {
  use blake3::hazmat::HasherExt as _;

  use super::{
    CHUNK_LEN, dispatch,
    tail::{has_passes, tail_lanes},
  };

  let kernel = dispatch::kernel();
  if !has_passes(kernel) {
    return;
  }
  let context_key = blake3::hazmat::hash_derive_key_context(CONTEXT);
  let storage = pattern(33 * CHUNK_LEN + 1);
  let mut passes = 0usize;
  for lead in [1usize, 2, 3, 5, 6, 7, 9, 13, 17] {
    for full in 1usize..16 {
      for partial in [1usize, 64, 65, CHUNK_LEN - 1] {
        let message = &storage[1..=(lead + full) * CHUNK_LEN + partial];
        passes += usize::from(tail_lanes(kernel, full, partial).is_some());
        let modes = [
          (with_kernel(Blake3::new(), kernel), blake3::Hasher::new()),
          (
            with_kernel(Blake3::new_keyed(KEY), kernel),
            blake3::Hasher::new_keyed(KEY),
          ),
          (
            with_kernel(Blake3::new_derive_key(CONTEXT), kernel),
            blake3::Hasher::new_from_context_key(&context_key),
          ),
        ];
        for (mode, (mut hasher, mut reference)) in modes.into_iter().enumerate() {
          hasher.update(&message[..lead * CHUNK_LEN]);
          hasher.update(&message[lead * CHUNK_LEN..]);
          let mut got = [0u8; 131];
          hasher.finalize_xof().squeeze(&mut got);
          let mut want = [0u8; 131];
          reference.update(message).finalize_xof().fill(&mut want);
          assert_eq!(got, want, "lead={lead} full={full} partial={partial} mode={mode}");
        }
      }
    }
  }
  assert!(
    passes > 0,
    "the pass table of {kernel:?} takes no tail after an unaligned lead"
  );
}

#[cfg(any(
  all(target_arch = "aarch64", target_endian = "little", not(feature = "portable-only")),
  all(target_arch = "x86_64", target_feature = "sse2")
))]
#[test]
fn partial_forests_match_portable_and_upstream() {
  use blake3::hazmat::HasherExt as _;

  use super::{
    CHUNK_LEN, DERIVE_KEY_CONTEXT, DERIVE_KEY_MATERIAL, IV, KEYED_HASH, dispatch,
    tail::{has_passes, tail_lanes},
    words8_to_le_bytes,
  };

  let kernel = dispatch::kernel();
  if !has_passes(kernel) {
    return;
  }
  // Block edges of the partial chunk and both ends of its range. The pass table of the running
  // CPU decides which shapes take a pass.
  let partials = [1usize, 2, 63, 64, 65, 128, 129, 255, 256, 257, 511, 512, 513, 960, 1023];
  let words = |bytes: &[u8; 32]| {
    core::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("key word")))
  };
  let context_key = blake3::hazmat::hash_derive_key_context(CONTEXT);
  let modes = [
    (0, IV, Some(blake3::Hasher::new())),
    (KEYED_HASH, words(KEY), Some(blake3::Hasher::new_keyed(KEY))),
    (
      DERIVE_KEY_MATERIAL,
      words(&context_key),
      Some(blake3::Hasher::new_from_context_key(&context_key)),
    ),
    (DERIVE_KEY_CONTEXT, IV, None),
  ];
  let storage = pattern(17 * CHUNK_LEN + 15);
  let mut passes = 0usize;
  {
    for full in 1usize..16 {
      for offset in [0usize, 1, 7, 15] {
        let data = &storage[offset..];
        for counter in [0u64, 16, (1 << 32) - 16, (1 << 54) - 16] {
          for (flags, key, initial) in &modes {
            let mut seed = Blake3::new_internal(*flags);
            seed.start(key, counter);
            let mut expected_frontier = with_kernel(seed.clone(), Kernel::Portable);
            expected_frontier.update(&data[..full * CHUNK_LEN + 1]);
            if let Some(initial) = initial {
              let mut start = 0usize;
              // Portable's canonical frontier is checked against independent
              // upstream subtrees before it supplies the state expectation.
              for (index, level) in (0..4).rev().filter(|level| full & (1 << level) != 0).enumerate() {
                let count = 1usize << level;
                let mut oracle = initial.clone();
                oracle.set_input_offset((counter + u64::try_from(start).expect("offset")) * 1024);
                oracle.update(&data[start * CHUNK_LEN..(start + count) * CHUNK_LEN]);
                // SAFETY: the Portable update initialized each live stack slot.
                let cv = unsafe { expected_frontier.cv_stack[index].assume_init_ref() };
                assert_eq!(words8_to_le_bytes(cv), oracle.finalize_non_root());
                start += count;
              }
            }
            for partial in partials {
              let end = full * CHUNK_LEN + partial;
              let mut actual = with_kernel(seed.clone(), kernel);
              let pass = tail_lanes(kernel, full, partial).is_some();
              assert_eq!(actual.try_partial_forest_update(&data[..end]), Some(end));
              passes += usize::from(pass);
              let mut expected = expected_frontier.clone();
              expected.update(&data[full * CHUNK_LEN + 1..end]);
              let context = alloc::format!("{kernel:?}/{full}/{offset}/{counter}/{flags}/{partial}");
              assert_eq!(
                actual.chunk_state.chunk_counter, expected.chunk_state.chunk_counter,
                "{context}"
              );
              assert_eq!(
                actual.chunk_state.chaining_value, expected.chunk_state.chaining_value,
                "{context}"
              );
              assert_eq!(
                actual.chunk_state.blocks_compressed, expected.chunk_state.blocks_compressed,
                "{context}"
              );
              assert_eq!(
                actual.chunk_state.block_len, expected.chunk_state.block_len,
                "{context}"
              );
              assert_eq!(actual.chunk_state.block, expected.chunk_state.block, "{context}");
              assert!(actual.pending_chunk_cv.is_none(), "{context}");
              assert_eq!(actual.cv_stack_len, expected.cv_stack_len, "{context}");
              for index in 0..usize::from(actual.cv_stack_len) {
                // SAFETY: both updates initialized their independently tracked
                // live slots, and the equal lengths bound this shared read.
                unsafe {
                  assert_eq!(
                    actual.cv_stack[index].assume_init_ref(),
                    expected.cv_stack[index].assume_init_ref(),
                    "{context}"
                  );
                }
              }
              if counter == 0 {
                let mut got = [0u8; 131];
                let mut want = [0u8; 131];
                actual.clone().finalize_xof().squeeze(&mut got);
                expected.clone().finalize_xof().squeeze(&mut want);
                assert_eq!(got, want, "{context}");
                if let Some(initial) = initial {
                  initial.clone().update(&data[..end]).finalize_xof().fill(&mut want);
                  assert_eq!(got, want, "{context}");
                }
                actual.update(&[]);
                actual.update(&data[end..end + 70]);
                expected.update(&data[end..end + 70]);
                assert_eq!(actual.finalize(), expected.finalize(), "{context}");
              }
            }
          }
        }
      }
    }
  }
  assert!(passes > 0, "the pass table of {kernel:?} takes no streaming shape");
}
