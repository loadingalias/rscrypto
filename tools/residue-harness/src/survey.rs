//! The survey: its inputs, its verdict, and its rows.

extern crate alloc;

use alloc::alloc::Global;
use core::{
  alloc::{GlobalAlloc, Layout},
  hash::{BuildHasher as _, Hasher as _},
  hint::black_box,
  mem::ManuallyDrop,
  sync::atomic::{AtomicUsize, Ordering},
};
use std::{alloc::System, collections::HashSet, sync::LazyLock};

use rscrypto::{
  aead::expert::{
    AeadWithNonce as _,
    header_protection::{
      Aes128HeaderProtection, Aes128HeaderProtectionKey, Aes256HeaderProtection, Aes256HeaderProtectionKey,
      ChaCha20HeaderProtection, ChaCha20HeaderProtectionKey,
    },
    quic_lb::{QuicLbCipher, QuicLbKey},
  },
  auth::rsa::expert::RsaPkcs1v15Decrypt as _,
  hashes::expert::blake3_tree::{Blake3Subtree, Blake3Tree},
  *,
};

use crate::native_stack::{PAINT, input, measure, plant};

/// A heap in one range of addresses, so that the survey can tell a pointer from a secret. It frees nothing, so
/// a freed block stays as the calls left it.
struct Heap {
  next: AtomicUsize,
}

const HEAP_BYTES: usize = 1 << 26;

/// The address of the heap.
static MEMORY: LazyLock<usize> = LazyLock::new(|| {
  let layout = Layout::from_size_align(HEAP_BYTES, 1 << 16).expect("a valid layout");
  // SAFETY: the size is not zero.
  unsafe { System.alloc_zeroed(layout) }.expose_provenance()
});

#[global_allocator]
static HEAP: Heap = Heap {
  next: AtomicUsize::new(0),
};

// SAFETY: `alloc` gives each layout its own aligned part of one mapping that is never freed. `Survey::row` moves
// `next` back only after the last use of the memory above it.
unsafe impl GlobalAlloc for Heap {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    let start = self.next.load(Ordering::Relaxed).next_multiple_of(layout.align());
    let end = start.strict_add(layout.size());
    if *MEMORY == 0 || end > HEAP_BYTES || layout.align() > 1 << 16 {
      return core::ptr::null_mut();
    }
    self.next.store(end, Ordering::Relaxed);
    core::ptr::with_exposed_provenance_mut(MEMORY.strict_add(start))
  }

  unsafe fn dealloc(&self, _: *mut u8, _: Layout) {}
}

/// The inputs of one run of a row, and what its calls left.
struct Run {
  seed: u64,
  public: Vec<u8, System>,
  stacks: Vec<(&'static str, Vec<u8, System>), System>,
}

impl Run {
  fn new(seed: u64) -> Self {
    Self {
      seed,
      public: Vec::new_in(System),
      stacks: Vec::new_in(System),
    }
  }

  /// Input bytes that the survey treats as secret.
  fn bytes(&self, tag: u64, length: usize) -> Vec<u8> {
    // `input` gives the streams of neighboring arguments the same bytes, so the factor keeps the tags apart.
    let stream = self.seed.strict_mul(32).strict_add(tag).strict_mul(8);
    (0..).flat_map(|index| input(stream, index)).take(length).collect()
  }

  fn array<const N: usize>(&self, tag: u64) -> [u8; N] {
    self.bytes(tag, N).try_into().expect("an exact length")
  }

  /// An entropy source that gives new bytes to each request.
  fn random<E>(&self, tag: u64) -> impl FnMut(&mut [u8]) -> Result<(), E> + use<E> {
    let bytes = self.bytes(tag, 4096);
    let mut next = 0_usize;
    move |out| {
      out.copy_from_slice(&bytes[next..][..out.len()]);
      next = next.strict_add(out.len());
      Ok(())
    }
  }

  /// Declares bytes that the calls of the row make public.
  fn publish(&mut self, bytes: impl AsRef<[u8]>) {
    self.public.extend_from_slice(bytes.as_ref());
  }

  /// Declares a public object, such as a public key that also holds its curve point.
  fn publish_object<T>(&mut self, object: &T) {
    // SAFETY: the published objects are arrays of bytes and words, without padding.
    self.publish(unsafe { core::slice::from_raw_parts((&raw const *object).cast::<u8>(), size_of::<T>()) });
  }

  /// Declares each word that `call`, which has only public inputs, leaves on its stack.
  fn publish_residue(&mut self, call: impl FnMut()) {
    let stack = measure(call);
    self.publish(&stack[stack.iter().position(|&byte| byte != PAINT).unwrap_or(stack.len())..]);
  }

  /// Runs `call` on a painted stack of its own.
  fn call(&mut self, name: &'static str, call: impl FnMut()) {
    let mut stack = Vec::new_in(System);
    stack.extend_from_slice(&measure(call));
    self.stacks.push((name, stack));
  }
}

type Word = [u8; 4];

/// Whether the bytes that differ between `x` and `y` are one public string, or two in a row.
fn is_public(x: Word, y: Word, strings: &HashSet<(Word, Word, usize)>) -> bool {
  let differs = |&index: &usize| x[index] != y[index];
  let (Some(start), Some(last)) = ((0..4).find(differs), (0..4).rfind(differs)) else {
    return true;
  };
  let known = |from: usize, to: usize| {
    let part = |word: Word| core::array::from_fn(|index| word[from..to].get(index).copied().unwrap_or(0));
    from == to || strings.contains(&(part(x), part(y), to.strict_sub(from)))
  };
  (start..=last).any(|cut| known(start, cut) && known(cut, last.strict_add(1)))
}

/// The public strings of one to four bytes that two runs have at the same place, in both byte orders.
fn public_strings(first: &[u8], second: &[u8]) -> HashSet<(Word, Word, usize)> {
  assert_eq!(first.len(), second.len(), "the runs publish the same number of bytes");
  let mut strings = HashSet::new();
  for length in 1..=4 {
    for (x, y) in first.windows(length).zip(second.windows(length)) {
      let forward = |bytes: &[u8]| core::array::from_fn(|index| bytes.get(index).copied().unwrap_or(0));
      let backward = |bytes: &[u8]| core::array::from_fn(|index| bytes.iter().rev().nth(index).copied().unwrap_or(0));
      strings.insert((forward(x), forward(y), length));
      strings.insert((backward(x), backward(y), length));
    }
  }
  strings
}

/// Whether the aligned eight bytes that hold the word at `index` are an address in the heap, or its low half.
fn is_address(stack: &[Word], index: usize) -> bool {
  let [low, high] = stack.as_chunks::<2>().0[index / 2].map(|half| u64::from(u32::from_le_bytes(half)));
  let (heap, mask) = (*MEMORY as u64, if high == 0 { u64::from(u32::MAX) } else { u64::MAX });
  (high << 32 | low).wrapping_sub(heap) & mask <= HEAP_BYTES as u64
}

/// The distances from the top of the stack to the words that depend on the secrets: they are different for the
/// two input sets, and each set gives the same word again.
fn residue(stacks: [&[u8]; 4], public: &HashSet<(Word, Word, usize)>) -> Vec<usize> {
  let [first, second, second_again, first_again] = stacks.map(|stack| stack.as_chunks::<4>().0);
  (0..first.len())
    .filter(|&index| first[index] == first_again[index] && second[index] == second_again[index])
    .filter(|&index| !is_public(first[index], second[index], public))
    .filter(|&index| !(is_address(first, index) && is_address(second, index)))
    .map(|index| size_of_val(&first[index..]))
    .collect()
}

struct Survey {
  filters: Vec<String>,
  calls: usize,
  finds: usize,
}

impl Survey {
  fn new(filters: Vec<String>) -> Self {
    Self {
      filters,
      calls: 0,
      finds: 0,
    }
  }

  fn row(&mut self, name: &str, calls: impl Fn(&mut Run)) {
    if !self.filters.is_empty() && !self.filters.iter().any(|filter| name.contains(filter)) {
      return;
    }
    let start = HEAP.next.load(Ordering::Relaxed);
    let runs = [1, 2, 2, 1].map(|seed| {
      let mut run = Run::new(seed);
      calls(&mut run);
      HEAP.next.store(start, Ordering::Relaxed);
      run
    });
    let public = public_strings(&runs[0].public, &runs[1].public);
    for (index, (call, stack)) in runs[0].stacks.iter().enumerate() {
      let found = residue(runs.each_ref().map(|run| &run.stacks[index].1[..]), &public);
      let used = stack.iter().skip_while(|&&byte| byte == PAINT).count();
      self.calls = self.calls.strict_add(1);
      if !found.is_empty() {
        self.finds = self.finds.strict_add(1);
        let places = found
          .chunk_by(|high, low| high.strict_sub(*low) == 4)
          .map(|run| format!("{}-{}", run[0], run[run.len().strict_sub(1)].strict_sub(4)));
        let places = places.collect::<Vec<_>>().join(", ");
        println!(
          "{name}: {call} ({used} bytes of stack): {} words, at {places} bytes from the top",
          found.len()
        );
      }
    }
    drop(public);
    HEAP.next.store(start, Ordering::Relaxed);
  }
}

/// Moves a secret into the argument of a call. The argument is then its only copy on the painted stack.
#[inline(always)]
fn consume<T>(secret: &ManuallyDrop<T>) -> T {
  // SAFETY: each caller consumes its value once, and `ManuallyDrop` does not drop it again.
  let argument = unsafe { core::ptr::read(&raw const **secret) };
  // The copy can go through this register, which the called function can push to align its stack.
  #[cfg(target_arch = "x86_64")]
  // SAFETY: the register is an output.
  unsafe {
    core::arch::asm!("xor eax, eax", out("rax") _);
  }
  argument
}

/// Input bytes that are public: they are the same in each run, so no value that depends only on them differs.
fn public(tag: u64, length: usize) -> Vec<u8> {
  Run::new(0).bytes(tag, length)
}

/// Clears a secret array that a call returned by value.
fn clear(bytes: &mut [u8]) {
  traits::ct::zeroize(bytes);
}

/// The lengths of a message and of its associated data.
const LENGTHS: [(usize, usize); 16] = [
  (0, 0),
  (0, 13),
  (1, 0),
  (15, 77),
  (16, 13),
  (31, 64),
  (64, 0),
  (100, 13),
  (200, 0),
  (256, 77),
  (300, 0),
  (600, 13),
  (1024, 64),
  (1350, 13),
  (4101, 0),
  (20_000, 13),
];

fn aeads(survey: &mut Survey) {
  macro_rules! aead {
    ($($name:literal, $aead:ident, $key:ident;)+) => {$(
      for (length, aad) in LENGTHS {
        survey.row(&format!("{} of {length} bytes, AAD {aad}", $name), |run| {
          let key = $key::from_bytes(run.array(0));
          let cipher = $aead::new(&key);
          let [nonce, other] = [1, 2].map(|tag| <$aead as Aead>::Nonce::from_bytes(Run::new(0).array(tag)));
          let (plaintext, aad) = (run.bytes(3, length), public(4, aad));
          run.call("new", || {
            black_box(&$aead::new(black_box(&key)));
          });
          let (mut text, mut tag) = (plaintext.clone(), None);
          run.call("seal", || tag = cipher.encrypt_in_place(&nonce, black_box(&aad), black_box(&mut text)).ok());
          let tag = tag.expect("a short message");
          let mut opened = text.clone();
          let mut valid = false;
          run.call("open", || {
            valid = cipher.decrypt_in_place(&nonce, black_box(&aad), black_box(&mut opened), black_box(&tag)).is_ok();
          });
          assert!(valid && opened == plaintext, "a sealed message did not open");
          // The right tag for the other nonce stays secret.
          let mut rejected = text.clone();
          run.call("reject", || {
            valid = cipher.decrypt_in_place(&other, black_box(&aad), black_box(&mut rejected), black_box(&tag)).is_ok();
          });
          assert!(!valid && rejected.iter().all(|&byte| byte == 0), "a wrong tag passed");
          run.publish(&text);
          run.publish(tag);
          // The first counter block of AES-GCM-SIV is the tag with its last bit set (RFC 8452 section 4). Its
          // first word counts the blocks, and the AVX-512 kernel leaves the count after the last whole 256 bytes.
          let mut counter = tag.as_ref().to_vec();
          *counter.last_mut().expect("a 16-byte tag") |= 0x80;
          let first = u32::from_le_bytes(counter[..4].try_into().expect("four bytes"));
          let blocks = u32::try_from(length / 256).expect("a short message").strict_mul(16);
          run.publish(first.wrapping_add(blocks).to_le_bytes());
          run.publish(counter);
        });
      }
    )+};
  }
  aead! {
    "aes-128-gcm", Aes128Gcm, Aes128GcmKey;
    "aes-256-gcm", Aes256Gcm, Aes256GcmKey;
    "aes-128-gcm-siv", Aes128GcmSiv, Aes128GcmSivKey;
    "aes-256-gcm-siv", Aes256GcmSiv, Aes256GcmSivKey;
    "chacha20-poly1305", ChaCha20Poly1305, ChaCha20Poly1305Key;
    "xchacha20-poly1305", XChaCha20Poly1305, XChaCha20Poly1305Key;
    "aegis-256", Aegis256, Aegis256Key;
    "ascon-aead128", AsconAead128, AsconAead128Key;
  }

  macro_rules! pieces {
    ($($name:literal, $aead:ident, $key:ident;)+) => {$(
      for (length, cut) in [(2, 1), (40, 14), (100, 34), (300, 5), (600, 16), (1000, 700), (3000, 100), (20_000, 6667)] {
        survey.row(&format!("{} of {length} bytes in two pieces, the first {cut}", $name), |run| {
          let cipher = $aead::new(&$key::from_bytes(run.array(0)));
          let [nonce, other] = [1, 2].map(|tag| <$aead as Aead>::Nonce::from_bytes(Run::new(0).array(tag)));
          let (plaintext, aad) = (run.bytes(3, length), public(4, 13));
          let (first, second) = plaintext.split_at(cut);
          let (mut text, mut tag) = (vec![0; length], None);
          run.call("gather seal", || {
            tag = cipher
              .encrypt_gather(&nonce, black_box(&aad), black_box([first, second]), black_box(&mut text))
              .ok();
          });
          let tag = tag.expect("a short message");
          let mut valid = false;
          for (call, nonce, expected) in [("segmented open", &nonce, true), ("segmented reject", &other, false)] {
            let mut opened = text.clone();
            let (first, second) = opened.split_at_mut(cut);
            run.call(call, || {
              let pieces = &mut [&mut *first, &mut *second];
              valid = cipher.decrypt_in_place_segments(nonce, black_box(&aad), black_box(pieces), black_box(&tag)).is_ok();
            });
            assert_eq!(valid, expected, "a wrong verdict");
          }
          run.publish(&text);
          run.publish(tag);
        });
      }
    )+};
  }
  pieces! {
    "aes-128-gcm", Aes128Gcm, Aes128GcmKey;
    "aes-256-gcm", Aes256Gcm, Aes256GcmKey;
    "chacha20-poly1305", ChaCha20Poly1305, ChaCha20Poly1305Key;
  }

  for (length, aad) in LENGTHS {
    survey.row(&format!("aes-siv of {length} bytes, AAD {aad}"), |run| {
      let key = AesSivCmac256Key::from_bytes(run.array(0));
      let cipher = AesSivCmac256::new(&key);
      let nonces = [1, 2].map(|tag| public(tag, 12));
      let [nonce, other] = [0, 1].map(|index| AesSivCmac256Nonce::try_from(&nonces[index][..]).expect("a nonce"));
      let (mut text, aad, mut tag) = (run.bytes(3, length), public(4, aad), None);
      run.call("new", || {
        black_box(&AesSivCmac256::new(black_box(&key)));
      });
      run.call("seal", || {
        tag = Some(cipher.seal_in_place(nonce, black_box(&aad), black_box(&mut text)))
      });
      let tag = tag.expect("the call ran");
      let mut valid = false;
      for (call, nonce, expected) in [("open", nonce, true), ("reject", other, false)] {
        let mut opened = text.clone();
        run.call(call, || {
          valid = cipher
            .open_in_place(nonce, black_box(&aad), black_box(&mut opened), black_box(&tag))
            .is_ok();
        });
        assert_eq!(valid, expected, "a wrong verdict");
      }
      run.publish(&text);
      run.publish(tag);
      // The first counter block clears the top bits of the last two words (RFC 5297 section 2.6).
      let mut counter = tag.as_ref().to_vec();
      counter[8] &= 0x7f;
      counter[12] &= 0x7f;
      run.publish(counter);
    });
  }

  for length in [0, 100, 3000] {
    survey.row(&format!("chacha20-poly1305 sealing key, {length} bytes"), |run| {
      let key = ManuallyDrop::new(ChaCha20Poly1305Key::from_bytes(run.array(0)));
      run.call("new", || {
        black_box(&ChaCha20Poly1305SealingKey::new(consume(&key)));
      });
      let mut sealing = ChaCha20Poly1305SealingKey::new(consume(&key));
      let (mut text, mut sealed) = (run.bytes(1, length), None);
      run.call("seal", || {
        sealed = sealing.seal_in_place(b"aad", black_box(&mut text)).ok()
      });
      run.publish(text);
      run.publish(sealed.expect("a first message").1);
    });
  }
}

fn header_masks(survey: &mut Survey) {
  macro_rules! mask {
    ($($name:literal, $cipher:ident, $key:ident;)+) => {$(
      survey.row(concat!($name, " header mask"), |run| {
        let key = $key::from_bytes(run.array(0));
        run.call("new", || {
          black_box(&$cipher::new(black_box(&key)));
        });
        let (cipher, sample) = ($cipher::new(&key), Run::new(0).array(1));
        let mut mask = [0; 5];
        run.call("mask", || mask = cipher.mask(black_box(&sample)));
        run.publish(mask);
      });
    )+};
  }
  mask! {
    "aes-128", Aes128HeaderProtection, Aes128HeaderProtectionKey;
    "aes-256", Aes256HeaderProtection, Aes256HeaderProtectionKey;
    "chacha20", ChaCha20HeaderProtection, ChaCha20HeaderProtectionKey;
  }

  for (server_id, nonce) in [(8, 8), (4, 6), (9, 6)] {
    survey.row(&format!("quic-lb, server ID {server_id}, nonce {nonce}"), |run| {
      let key = QuicLbKey::from_bytes(run.array(0));
      run.call("new", || {
        black_box(&QuicLbCipher::new(black_box(&key), server_id, nonce));
      });
      let cipher = QuicLbCipher::new(&key, server_id, nonce).expect("QUIC-LB lengths");
      let mut block: [u8; 19] = run.array(1);
      // Only the first bytes hold the connection ID.
      run.publish(&block[server_id.strict_add(nonce)..]);
      run.call("encrypt", || cipher.encrypt(black_box(&mut block)));
      run.publish(block);
      run.call("decrypt_server_id", || cipher.decrypt_server_id(black_box(&mut block)));
    });
  }
}

/// The lengths of a key and of a message.
const MAC_LENGTHS: [(usize, usize); 9] = [
  (20, 0),
  (32, 40),
  (32, 100),
  (32, 1000),
  (64, 64),
  (64, 300),
  (128, 256),
  (200, 13),
  (200, 1000),
];

fn macs(survey: &mut Survey) {
  macro_rules! mac {
    ($($name:literal, $mac:ident;)+) => {$(
      for (key_length, length) in MAC_LENGTHS {
        survey.row(&format!("{}, key {key_length}, message {length}", $name), |run| {
          let (key, message, other) = (run.bytes(0, key_length), run.bytes(1, length), run.bytes(2, length.strict_add(1)));
          let wrong = $mac::mac(b"", b"");
          let (mut tag, mut valid) = (wrong, true);
          run.call("mac", || tag = $mac::mac(black_box(&key), black_box(&message)));
          run.publish(tag);
          // The right tag of the other message stays secret.
          run.call("verify_tag", || {
            valid = $mac::verify_tag(black_box(&key), black_box(&other), black_box(&wrong)).is_ok();
          });
          assert!(!valid, "a wrong tag passed");
          run.call("new", || {
            black_box(&$mac::new(black_box(&key)));
          });
          let mut mac = $mac::new(&key);
          run.call("update", || mac.update(black_box(&message)));
          run.call("clone", || {
            black_box(&black_box(&mac).clone());
          });
          run.call("finalize", || tag = black_box(&mac).finalize());
          run.call("reset", || mac.reset());
          mac.update(&other);
          run.call("verify", || valid = black_box(&mac).verify(black_box(&wrong)).is_ok());
          assert!(!valid, "a wrong tag passed");
        });
      }
    )+};
  }
  mac! {
    "hmac-sha-256", HmacSha256;
    "hmac-sha-384", HmacSha384;
    "hmac-sha-512", HmacSha512;
    "hmac-sha3-224", HmacSha3_224;
    "hmac-sha3-256", HmacSha3_256;
    "hmac-sha3-384", HmacSha3_384;
    "hmac-sha3-512", HmacSha3_512;
  }

  macro_rules! kmac {
    ($($name:literal, $mac:ident;)+) => {$(
      for (key_length, length) in MAC_LENGTHS {
        survey.row(&format!("{}, key {key_length}, message {length}", $name), |run| {
          let (key, message, other) = (run.bytes(0, key_length), run.bytes(1, length), run.bytes(2, length.strict_add(1)));
          let (mut tag, mut valid) = ([0; 200], true);
          run.call("mac_into", || $mac::mac_into(black_box(&key), b"survey", black_box(&message), black_box(&mut tag)));
          run.publish(tag);
          run.call("verify_tag", || {
            valid = $mac::verify_tag(black_box(&key), b"survey", black_box(&other), black_box(&[7; 200])).is_ok();
          });
          assert!(!valid, "a wrong tag passed");
          run.call("new", || {
            black_box(&$mac::new(black_box(&key), b"survey"));
          });
          let mut mac = $mac::new(&key, b"survey");
          run.call("update", || mac.update(black_box(&message)));
          run.call("finalize_into", || black_box(&mac).finalize_into(black_box(&mut tag)));
          run.call("reset", || mac.reset());
          mac.update(&other);
          run.call("verify", || valid = black_box(&mac).verify(black_box(&[7; 200])).is_ok());
          assert!(!valid, "a wrong tag passed");
        });
      }
    )+};
  }
  kmac! {
    "kmac128", Kmac128;
    "kmac256", Kmac256;
  }

  for length in [0, 10, 16, 40, 100, 256, 300, 1000, 5000] {
    survey.row(&format!("poly1305, message {length}"), |run| {
      let key = ManuallyDrop::new(Poly1305OneTimeKey::from_bytes(run.array(0)));
      let (message, wrong) = (run.bytes(1, length), Poly1305Tag::from_bytes([7; 16]));
      let (mut tag, mut valid) = (wrong, true);
      run.call("authenticate_once", || {
        tag = Poly1305::authenticate_once(consume(&key), black_box(&message))
      });
      run.call("new", || {
        black_box(&Poly1305::new(consume(&key)));
      });
      let mut mac = ManuallyDrop::new(Poly1305::new(consume(&key)));
      let (first, second) = message.split_at(length / 3);
      run.call("update", || {
        mac.update(black_box(first));
        mac.update(black_box(second));
      });
      run.call("finalize", || tag = consume(&mac).finalize());
      run.publish(tag.as_bytes());
      // The right tag of the other key stays secret.
      let key = ManuallyDrop::new(Poly1305OneTimeKey::from_bytes(run.array(2)));
      run.call("verify_once", || {
        valid = Poly1305::verify_once(consume(&key), black_box(&message), black_box(&wrong)).is_ok();
      });
      assert!(!valid, "a wrong tag passed");
      let mut mac = ManuallyDrop::new(Poly1305::new(consume(&key)));
      mac.update(&message);
      run.call("verify", || valid = consume(&mac).verify(black_box(&wrong)).is_ok());
      assert!(!valid, "a wrong tag passed");
    });
  }

  macro_rules! blake2 {
    ($($name:literal, $hash:ident, $key:ident, $key_length:literal;)+) => {$(
      for length in [0, 10, 64, 100, 128, 129, 1000] {
        survey.row(&format!("keyed {}, message {length}", $name), |run| {
          let (key, message) = (run.bytes(0, $key_length), run.bytes(1, length));
          let key = $key::new(&key).expect("a key length");
          let mut tag = [0; $hash::OUTPUT_SIZE];
          run.call("keyed_digest", || tag = $hash::keyed_digest(black_box(key), black_box(&message)));
          run.publish(tag);
          run.call("new_keyed", || {
            black_box(&$hash::new_keyed(black_box(key)));
          });
          let mut hash = $hash::new_keyed(key);
          let (first, second) = message.split_at(length / 3);
          run.call("update", || {
            hash.update(black_box(first));
            hash.update(black_box(second));
          });
          run.call("clone", || {
            black_box(&black_box(&hash).clone());
          });
          run.call("finalize", || tag = black_box(&hash).finalize());
          run.call("reset", || hash.reset());
        });
      }
    )+};
  }
  blake2! {
    "blake2b-256", Blake2b256, Blake2bKey, 64;
    "blake2b-512", Blake2b512, Blake2bKey, 32;
    "blake2s-128", Blake2s128, Blake2sKey, 16;
    "blake2s-256", Blake2s256, Blake2sKey, 32;
  }
  for length in [0, 100, 300] {
    survey.row(
      &format!("keyed blake2b of 40 bytes, and its parameters, message {length}"),
      |run| {
        let (key, message) = (run.bytes(0, 32), run.bytes(1, length));
        let key = Blake2bKey::new(&key).expect("a key length");
        let mut tag = [0; 40];
        run.call("keyed_digest_into", || {
          Blake2b::keyed_digest_into(black_box(key), black_box(&message), black_box(&mut tag))
            .expect("an output length");
        });
        run.publish(tag);
        let mut hash = Blake2b::new_keyed(40, key).expect("an output length");
        hash.update(&message);
        run.call("finalize_into", || {
          black_box(&hash)
            .finalize_into(black_box(&mut tag))
            .expect("an output length")
        });
        let params = Blake2bParams::new().key(key).salt([7; 16]);
        let mut hash = [0; 32];
        run.call("params hash_256", || {
          hash = black_box(&params).hash_256(black_box(&message))
        });
        run.publish(hash);
        run.call("params build_256", || {
          black_box(&black_box(&params).build_256());
        });
      },
    );
  }

  macro_rules! siphash {
    ($($name:literal, $hash:ident;)+) => {$(
      for length in [0, 3, 8, 100] {
        survey.row(&format!("{}, message {length}", $name), |run| {
          let (key, message) = (SipHashKey::from_bytes(run.array(0)), run.bytes(1, length));
          let mut tag = 0;
          run.call("hash", || tag = $hash::hash(black_box(&key), black_box(&message)));
          run.publish(tag.to_le_bytes());
          run.call("stream", || {
            let mut hash = $hash::new(black_box(&key));
            hash.write(black_box(&message));
            tag = hash.finish();
          });
          run.publish(tag.to_le_bytes());
        });
      }
    )+};
  }
  siphash! {
    "siphash-1-3", SipHash13;
    "siphash-2-4", SipHash24;
  }
  survey.row("siphash random state", |run| {
    let key = ManuallyDrop::new(SipHashKey::from_bytes(run.array(0)));
    run.call("new", || {
      black_box(&SipRandomState::new(consume(&key)));
    });
    let state = SipRandomState::new(consume(&key));
    let (item, mut hash) = (run.bytes(1, 20), 0);
    run.call("hash_one", || hash = black_box(&state).hash_one(black_box(&item[..])));
    run.publish(hash.to_le_bytes());
  });
}

/// The bytes of an unpadded base64 string.
fn base64(text: &str) -> Vec<u8> {
  let mut alphabet = (b'A'..=b'Z').chain(b'a'..=b'z').chain(b'0'..=b'9').chain(*b"+/");
  let alphabet: [u8; 64] = core::array::from_fn(|_| alphabet.next().expect("64 digits"));
  let bits: Vec<_> = text
    .bytes()
    .map(|digit| alphabet.iter().position(|&other| other == digit).expect("a digit"))
    .flat_map(|sextet| (0..6).rev().map(move |bit| sextet >> bit & 1 == 1))
    .collect();
  bits
    .as_chunks::<8>()
    .0
    .iter()
    .map(|bits| bits.iter().fold(0, |byte, &bit| byte << 1 | u8::from(bit)))
    .collect()
}

fn key_derivation(survey: &mut Survey) {
  macro_rules! hkdf {
    ($($name:literal, $hkdf:ident, $length:literal $(, $extra:ident)?;)+) => {$(
      for (salt, ikm, info, length) in [(0, 32, 0, 16), (13, 32, 10, $length), (13, 200, 30, 100), (200, 64, 300, 1000)] {
        survey.row(&format!("{}, salt {salt}, IKM {ikm}, info {info}, {length} bytes", $name), |run| {
          let (salt, ikm, info) = (public(0, salt), run.bytes(1, ikm), public(2, info));
          run.call("extract", || {
            black_box(&$hkdf::extract(black_box(&salt), black_box(&ikm)));
          });
          let hkdf = $hkdf::extract(&salt, &ikm);
          let mut okm = vec![0; length];
          run.call("expand", || hkdf.expand(black_box(&info), black_box(&mut okm)).expect("a short output"));
          run.call("expand_array", || {
            if let Ok(okm) = &mut hkdf.expand_array::<42>(black_box(&info)) {
              clear(okm);
            }
          });
          run.call("derive", || {
            $hkdf::derive(black_box(&salt), black_box(&ikm), black_box(&info), black_box(&mut okm)).expect("a short output");
          });
          run.call("derive_array", || {
            if let Ok(okm) = &mut $hkdf::derive_array::<42>(black_box(&salt), black_box(&ikm), black_box(&info)) {
              clear(okm);
            }
          });
          $(
            let $extra = hkdf.prk();
            run.call("from_prk", || {
              black_box(&$hkdf::from_prk(black_box($extra)));
            });
            run.call("expand_vectored", || {
              hkdf.expand_vectored(black_box(&[&info, b"more"]), black_box(&mut okm)).expect("a short output");
            });
          )?
        });
      }
    )+};
  }
  hkdf! {
    "hkdf-sha-256", HkdfSha256, 32, prk;
    "hkdf-sha-384", HkdfSha384, 48, prk;
    "hkdf-sha-512", HkdfSha512, 64;
  }

  macro_rules! pbkdf2 {
    ($($name:literal, $pbkdf2:ident;)+) => {$(
      for (password, iterations, length) in [(12, 1, 32), (12, 3, 100), (64, 2, 64), (200, 2, 20)] {
        survey.row(&format!("{}, password {password}, {iterations} iterations, {length} bytes", $name), |run| {
          let (password, salt) = (run.bytes(0, password), public(1, 16));
          run.call("new", || {
            black_box(&$pbkdf2::new(black_box(&password)));
          });
          let mut okm = vec![0; length];
          run.call("derive_key_primitive", || {
            $pbkdf2::derive_key_primitive(black_box(&password), black_box(&salt), iterations, black_box(&mut okm))
              .expect("a short output");
          });
          run.call("derive_key_array_primitive", || {
            let okm = &mut $pbkdf2::derive_key_array_primitive::<40>(black_box(&password), black_box(&salt), iterations);
            if let Ok(okm) = okm {
              clear(okm);
            }
          });
          let (state, mut valid) = ($pbkdf2::new(&password), true);
          run.call("verify_primitive", || {
            valid = black_box(&state).verify_primitive(black_box(&salt), iterations, black_box(&vec![7; length])).is_ok();
          });
          assert!(!valid, "a wrong password passed");
        });
      }
    )+};
  }
  pbkdf2! {
    "pbkdf2-sha-256", Pbkdf2Sha256;
    "pbkdf2-sha-512", Pbkdf2Sha512;
  }

  macro_rules! password_hash {
    ($($name:literal, $hash:ident, $params:expr;)+) => {$(
      survey.row($name, |run| {
        let (params, password, salt) = ($params, run.bytes(0, 16), public(1, 16));
        let mut okm = [0; 100];
        run.call("derive", || {
          $hash::derive(&params, black_box(&password), black_box(&salt), black_box(&mut okm)).expect("valid lengths");
        });
        let mut valid = true;
        run.call("verify", || {
          valid = $hash::verify(&params, black_box(&password), black_box(&salt), black_box(&[7; 100])).is_ok();
        });
        assert!(!valid, "a wrong password passed");
      });
    )+};
  }
  macro_rules! password_record {
    ($($name:literal, $service:ident, $params:expr;)+) => {$(
      survey.row($name, |run| {
        let service = $service::new($params).expect("an accepted profile");
        let password = run.bytes(0, 16);
        let (mut random, mut record) = (Run::new(0).random::<()>(1), None);
        run.call("hash_password_with", || record = service.hash_password_with(black_box(&password), &mut random).ok());
        let record = record.expect("a password record");
        // The last field of the record is the hash in base64.
        let hash = record.rsplit('$').next().expect("a field");
        run.publish(hash);
        run.publish(base64(hash));
        for (call, password, expected) in [("verify_password", &password, true), ("a wrong password", &run.bytes(2, 16), false)] {
          let mut valid = false;
          run.call(call, || valid = service.verify_password(black_box(password), black_box(&record)).is_ok());
          assert_eq!(valid, expected, "a wrong verdict");
        }
      });
    )+};
  }
  password_record! {
    "scrypt record", ScryptPassword, ScryptParams::new(4, 8, 2).expect("scrypt parameters");
    "argon2id record", Argon2idPassword, Argon2Params::new(64, 2, 2).expect("Argon2 parameters");
  }

  password_hash! {
    "scrypt", Scrypt, ScryptParams::new(4, 8, 2).expect("scrypt parameters");
    "argon2d", Argon2d, Argon2Params::new(64, 2, 1).expect("Argon2 parameters");
    "argon2i", Argon2i, Argon2Params::new(64, 2, 1).expect("Argon2 parameters");
    "argon2id", Argon2id, Argon2Params::new(64, 2, 2).expect("Argon2 parameters");
  }
}

fn blake3(survey: &mut Survey) {
  const CONTEXT: &str = "rscrypto residue survey 2026-12-25 example key";
  // The thread keeps the derived context, and it outlives the heap of one run.
  black_box(Blake3::derive_key(CONTEXT, b""));
  let lengths = [
    0, 3, 64, 65, 200, 1000, 1024, 1025, 2048, 3000, 4096, 4500, 6000, 8192, 9000, 16_384, 17_500, 40_000, 70_000,
    1_050_000,
  ];
  for length in lengths {
    survey.row(&format!("keyed blake3, message {length}"), |run| {
      let (key, data) = (run.array(0), run.bytes(1, length));
      let (mut hash, mut out) = (Blake3KeyedHash::default(), [0; 100]);
      run.call("keyed_digest", || {
        hash = Blake3::keyed_digest(black_box(&key), black_box(&data))
      });
      run.publish(hash.as_bytes());
      run.call("derive_key", || {
        clear(&mut Blake3::derive_key(CONTEXT, black_box(&data)))
      });
      run.call("keyed_xof", || {
        Blake3::keyed_xof(black_box(&key), black_box(&data)).squeeze(black_box(&mut out))
      });
    });
  }
  survey.row("keyed blake3, setup", |run| {
    let key = run.array(0);
    run.call("new_keyed", || {
      black_box(&Blake3::new_keyed(black_box(&key)));
    });
  });
  for (first, second) in [
    (0_usize, 1),
    (0, 64),
    (0, 65),
    (30, 20),
    (30, 60),
    (64, 64),
    (100, 1024),
    (1000, 24),
    (0, 1024),
    (1024, 1),
    (0, 1025),
    (0, 2048),
    (2048, 100),
    (0, 5000),
    (1024, 5000),
    (3000, 9000),
    (0, 16_384),
    (0, 20_000),
    (5000, 70_000),
    (131_072, 131_072),
  ] {
    survey.row(&format!("keyed blake3, message {first} and {second}"), |run| {
      let data = run.bytes(1, first.strict_add(second));
      let mut hash = Blake3::new_keyed(&run.array(0));
      hash.update(&data[..first]);
      let mut from_reader = hash.clone();
      run.call("update", || hash.update(black_box(&data[first..])));
      let mut reader = &data[first..];
      run.call("update_reader", || {
        from_reader.update_reader(black_box(&mut reader)).expect("a slice");
      });
      let (mut digest, mut out) = ([0; 32], [0; 300]);
      run.call("finalize", || digest = black_box(&hash).finalize());
      run.publish(digest);
      run.call("finalize_xof", || {
        black_box(&hash).finalize_xof().squeeze(black_box(&mut out))
      });
      run.call("clone", || {
        black_box(&black_box(&hash).clone());
      });
      run.call("reset", || hash.reset());
    });
  }
  for (skip, length) in [
    (0, 1),
    (0, 64),
    (0, 65),
    (0, 256),
    (7, 57),
    (7, 100),
    (7, 1000),
    (64, 4096),
    (0, 10_000),
  ] {
    survey.row(&format!("keyed blake3, squeeze {length} after {skip}"), |run| {
      let mut reader = Blake3::keyed_xof(&run.array(0), &run.bytes(1, 100));
      reader.squeeze(&mut vec![0; skip]);
      let mut out = vec![0; length];
      run.call("squeeze", || reader.squeeze(black_box(&mut out)));
    });
  }

  for lengths in [
    vec![40; 3],
    vec![40; 40],
    vec![1024; 17],
    (0..1000).step_by(25).collect(),
    vec![5000, 10, 1025, 64],
  ] {
    let [first, last] = [lengths[0], lengths[lengths.len().strict_sub(1)]];
    survey.row(
      &format!("keyed blake3, {} messages from {first} to {last}", lengths.len()),
      |run| {
        let data: Vec<_> = (1..)
          .zip(&lengths)
          .map(|(tag, &length)| run.bytes(tag, length))
          .collect();
        let data: Vec<_> = data.iter().map(|data| &data[..]).collect();
        let (key, mut hashes) = (run.array(0), vec![Blake3KeyedHash::default(); lengths.len()]);
        run.call("keyed_digest_batch", || {
          Blake3::keyed_digest_batch(black_box(&key), black_box(&data), black_box(&mut hashes));
        });
        for hash in &hashes {
          run.publish(hash.as_bytes());
        }
        let (context, mut keys) = (Blake3DeriveContext::new(CONTEXT), vec![[0; 32]; lengths.len()]);
        run.call("derive_key_batch", || {
          context.derive_key_batch(black_box(&data), black_box(&mut keys))
        });
      },
    );
  }

  for length in [2048, 4096, 32_768, 262_144] {
    survey.row(&format!("keyed blake3, tree of {length} bytes"), |run| {
      let (tree, data) = (Blake3Tree::keyed(&run.array(0)), run.bytes(1, length));
      let subtree = |data: &[u8], offset: usize| -> Blake3Subtree {
        let mut subtree = tree
          .subtree(u64::try_from(offset).expect("a short input"))
          .expect("a chunk offset");
        subtree.update(data).expect("a complete subtree");
        subtree
      };
      let (left, right) = data.split_at(length / 2);
      let mut first = tree.subtree(0).expect("the first chunk");
      run.call("subtree", || {
        first.update(black_box(left)).expect("half of the input");
        black_box(&black_box(&first).finalize());
      });
      let children: Vec<_> = data
        .chunks(1024)
        .zip((0..).step_by(1024))
        .map(|(chunk, offset)| subtree(chunk, offset).finalize().expect("one chunk"))
        .collect();
      let mut parents = children[..children.len() / 2].to_vec();
      run.call("merge_level", || {
        tree
          .merge_level(black_box(&children), black_box(&mut parents))
          .expect("adjacent chunks");
      });
      let halves =
        [(left, 0), (right, length / 2)].map(|(data, offset)| subtree(data, offset).finalize().expect("a half"));
      let (mut hash, mut out) = ([0; 32], [0; 100]);
      run.call("merge_root", || {
        hash = tree
          .merge_root(black_box(&halves[0]), black_box(&halves[1]))
          .expect("two halves")
      });
      run.publish(hash);
      run.call("merge_root_xof", || {
        if let Ok(reader) = &mut tree.merge_root_xof(black_box(&halves[0]), black_box(&halves[1])) {
          reader.squeeze(black_box(&mut out));
        }
      });
    });
  }
}

fn generator(survey: &mut Survey) {
  survey.row("chacha20 generator", |run| {
    let seed = run.array(0);
    run.call("from_seed", || {
      black_box(&ChaCha20Rng::from_seed(*black_box(&seed)));
    });
    let mut random = run.random::<()>(1);
    run.call("try_generate_with", || {
      black_box(&ChaCha20Rng::try_generate_with(&mut random));
    });
    let mut generator = ChaCha20Rng::from_seed(seed);
    run.call("child", || {
      black_box(&generator.child(b"12345678", black_box(3)));
    });
    for (call, length) in [("fill_bytes, 100 bytes", 100), ("fill_bytes, 5000 bytes", 5000)] {
      let mut out = vec![0; length];
      run.call(call, || generator.fill_bytes(black_box(&mut out)));
    }
    let mut words = [0; 100];
    run.call("next_u64", || words.fill_with(|| generator.next_u64()));
    // The caller of the call holds its result.
    for word in words {
      run.publish(word.to_le_bytes());
    }
  });
}

fn curves(survey: &mut Survey) {
  survey.row("x25519", |run| {
    let key = X25519SecretKey::from_bytes(run.array(0));
    let peer = X25519SecretKey::from_bytes([9; 32]).public_key();
    let mut random = run.random::<()>(1);
    run.call("try_generate_with", || {
      black_box(&X25519SecretKey::try_generate_with(&mut random));
    });
    let mut public = X25519PublicKey::basepoint();
    run.call("public_key", || public = black_box(&key).public_key());
    run.publish(public.as_bytes());
    run.call("diffie_hellman", || {
      black_box(&black_box(&key).diffie_hellman(black_box(&peer)));
    });
    let own = ManuallyDrop::new(X25519SecretKey::from_bytes(run.array(0)));
    run.call("hpke key", || {
      black_box(&HpkeX25519PrivateKey::new(consume(&own)));
    });
  });

  survey.row("ed25519", |run| {
    let key = ManuallyDrop::new(Ed25519SecretKey::from_bytes(run.array(0)));
    let mut random = run.random::<()>(1);
    run.call("try_generate_with", || {
      black_box(&Ed25519SecretKey::try_generate_with(&mut random));
    });
    let mut public = Ed25519PublicKey::from_bytes([0; 32]);
    run.call("public_key", || public = black_box(&key).public_key());
    run.publish(public.as_bytes());
    run.publish_object(&public);
    let mut signature = Ed25519Signature::from_bytes([0; 64]);
    run.call("secret key sign", || {
      signature = black_box(&key).sign(black_box(b"message"))
    });
    run.publish(signature.as_bytes());
    let mut der = [0; Ed25519SecretKey::PKCS8_DER_LENGTH];
    run.call("to_pkcs8_der_into", || {
      black_box(&key).to_pkcs8_der_into(black_box(&mut der))
    });
    run.call("from_pkcs8_der", || {
      black_box(&Ed25519SecretKey::from_pkcs8_der(black_box(&der)));
    });
    run.call("key pair from_secret_key", || {
      black_box(&Ed25519Keypair::from_secret_key(consume(&key)));
    });
    let pair = Ed25519Keypair::from_secret_key(consume(&key));
    run.call("key pair sign", || {
      signature = black_box(&pair).sign(black_box(b"message"))
    });
    let mut random = run.random::<()>(1);
    run.call("key pair try_generate_with", || {
      black_box(&Ed25519Keypair::try_generate_with(&mut random));
    });
    let own = Ed25519Keypair::try_generate_with(run.random::<()>(1))
      .expect("a key pair")
      .public_key();
    run.publish(own.as_bytes());
    run.publish_object(&own);
  });

  macro_rules! ecdsa {
    ($($name:literal, $secret:ident, $pair:ident, $sec1:literal;)+) => {$(
      survey.row($name, |run| {
        let mut random = run.random::<()>(0);
        run.call("try_generate_with", || {
          black_box(&$secret::try_generate_with(&mut random));
        });
        let key = ManuallyDrop::new($secret::try_generate_with(run.random::<()>(0)).expect("a secret key"));
        let public = key.public_key();
        run.publish(public.to_sec1_bytes());
        run.publish_object(&public);
        run.call("public_key", || {
          black_box(&black_box(&key).public_key());
        });
        let mut random = run.random::<()>(1);
        run.call("try_public_key_blinded_with", || {
          black_box(&black_box(&key).try_public_key_blinded_with(|out| random(out)));
        });
        let mut signature = None;
        run.call("try_sign", || signature = black_box(&key).try_sign(black_box(b"message")).ok());
        run.publish(signature.expect("a signature").to_bytes());
        run.call("try_sign_blinded_with", || {
          signature = black_box(&key).try_sign_blinded_with(black_box(b"message"), |out| random(out)).ok();
        });
        run.publish_residue(|| {
          black_box(&black_box(&public).to_sec1_bytes());
        });
        let mut der = [0; $secret::PKCS8_DER_LENGTH];
        run.call("to_pkcs8_der_into", || black_box(&key).to_pkcs8_der_into(black_box(&mut der)));
        run.call("from_pkcs8_der", || {
          black_box(&$secret::from_pkcs8_der(black_box(&der)));
        });
        // The last field of the PKCS #8 form is a SEC1 private key.
        let sec1 = &der[$sec1..];
        assert!($secret::from_sec1_der(sec1).is_ok(), "a SEC1 key was rejected");
        run.call("from_sec1_der", || {
          black_box(&$secret::from_sec1_der(black_box(sec1)));
        });
        run.call("key pair from_secret_key", || {
          black_box(&$pair::from_secret_key(consume(&key)));
        });
        run.call("key pair try_from_secret_key_blinded_with", || {
          black_box(&$pair::try_from_secret_key_blinded_with(consume(&key), |out| random(out)));
        });
        let pair = $pair::from_secret_key(consume(&key));
        run.call("key pair try_sign", || signature = black_box(&pair).try_sign(black_box(b"message")).ok());
        let mut random = run.random::<()>(0);
        run.call("key pair try_generate_with", || {
          black_box(&$pair::try_generate_with(&mut random));
        });
      });
    )+};
  }
  ecdsa! {
    "ecdsa p-256", EcdsaP256SecretKey, EcdsaP256Keypair, 29;
    "ecdsa p-384", EcdsaP384SecretKey, EcdsaP384Keypair, 27;
  }

  macro_rules! ecdh {
    ($($name:literal, $secret:ident;)+) => {$(
      survey.row($name, |run| {
        let mut random = run.random::<()>(0);
        run.call("try_generate_with", || {
          black_box(&$secret::try_generate_with(|out| random(out)));
        });
        let generate = |mut random: Box<dyn FnMut(&mut [u8]) -> Result<(), ()>>| {
          $secret::try_generate_with(|out| random(out)).expect("a secret key")
        };
        let key = ManuallyDrop::new(generate(Box::new(run.random(0))));
        let peer = generate(Box::new(Run::new(9).random(0))).public_key();
        let public = key.public_key();
        run.publish(public.to_sec1_bytes());
        run.publish_object(&public);
        run.call("public_key", || {
          black_box(&black_box(&key).public_key());
        });
        run.call("diffie_hellman", || {
          black_box(&consume(&key).diffie_hellman(black_box(&peer)));
        });
      });
    )+};
  }
  ecdh! {
    "ecdh p-256", P256EphemeralSecret;
    "ecdh p-384", P384EphemeralSecret;
  }
}

/// The DER forms of two RSA keys, with the same length.
static RSA_KEYS: LazyLock<[Vec<u8>; 2]> = LazyLock::new(|| {
  let policy = RsaPublicKeyPolicy::modulus_2048_to_8192();
  let mut keys = (0..).map(|tag| {
    let key = RsaPrivateKey::try_generate_with(2048, &policy, Run::new(1).random::<()>(tag)).expect("an RSA key");
    key.to_pkcs8_der().to_vec()
  });
  let first = keys.next().expect("an endless iterator");
  let second = keys.find(|key| key.len() == first.len()).expect("an endless iterator");
  [first, second]
});

fn rsa(survey: &mut Survey) {
  // The keys outlive the heap of one run.
  LazyLock::force(&RSA_KEYS);
  let policy = RsaPublicKeyPolicy::modulus_2048_to_8192();
  let key = |run: &mut Run| {
    let der = &RSA_KEYS[usize::from(run.seed == 2)];
    let key = RsaPrivateKey::from_pkcs8_der_with_policy(der, &policy).expect("an RSA key");
    run.publish(key.public_key().modulus());
    key
  };
  // The same random bytes for both keys, below each modulus.
  fn random<E>() -> impl FnMut(&mut [u8]) -> Result<(), E> {
    let mut random = Run::new(3).random(1);
    move |out: &mut [u8]| {
      random(out)?;
      out[0] = 0;
      Ok(())
    }
  }
  survey.row("rsa-2048 keys", |run| {
    let key = key(run);
    let mut random = run.random::<()>(0);
    run.call("try_generate_with", || {
      black_box(&RsaPrivateKey::try_generate_with(2048, &policy, &mut random));
    });
    run.call("to_pkcs8_der", || {
      black_box(&key.to_pkcs8_der());
    });
    let (pkcs8, pkcs1) = (key.to_pkcs8_der(), key.to_pkcs1_der());
    run.call("from_pkcs8_der", || {
      black_box(&RsaPrivateKey::from_pkcs8_der_with_policy(black_box(&pkcs8), &policy));
    });
    run.call("from_pkcs1_der", || {
      black_box(&RsaPrivateKey::from_pkcs1_der_with_policy(black_box(&pkcs1), &policy));
    });
  });
  survey.row("rsa-2048 signatures", |run| {
    let key = key(run);
    let mut out = vec![0; key.signature_len()];
    run.call("sign_pss_with_random_fill", || {
      key
        .sign_pss_with_random_fill(
          RsaPssProfile::Sha256,
          black_box(b"message"),
          black_box(&mut out),
          random::<()>(),
        )
        .expect("a signature");
    });
    run.publish(&out);
    run.call("sign_signature_with_random_fill, PKCS #1 v1.5", || {
      let profile = RsaSignatureProfile::pkcs1v15(RsaPkcs1v15Profile::Sha256);
      key
        .sign_signature_with_random_fill(profile, black_box(b"message"), black_box(&mut out), random::<()>())
        .expect("a signature");
    });
    run.publish(&out);
    let mut workspace = key.signing_workspace();
    let profile = RsaSignatureProfile::Pss {
      profile: RsaPssProfile::Sha384,
      salt_len: 48,
    };
    for call in ["the first workspace signature", "the next workspace signature"] {
      run.call(call, || {
        key
          .sign_signature_with_random_fill_and_workspace(
            profile,
            black_box(b"message"),
            black_box(&mut out),
            &mut workspace,
            random::<()>(),
            random::<()>(),
          )
          .expect("a signature");
      });
      run.publish(&out);
    }
  });
  for length in [0, 16, 190] {
    survey.row(&format!("rsa-2048 decryption of {length} bytes"), |run| {
      let key = key(run);
      let public = key.public_key();
      let plaintext = run.bytes(2, length);
      let [mut oaep, mut pkcs1] = [vec![0; key.signature_len()], vec![0; key.signature_len()]];
      public
        .encrypt_oaep_with_random_fill(RsaOaepProfile::Sha256, b"", &plaintext, &mut oaep, random())
        .expect("an OAEP ciphertext");
      let mut fill = random();
      public
        .encrypt_pkcs1v15_with_random_fill(&plaintext, &mut pkcs1, |out| {
          fill(out)?;
          // The padding holds no zero byte.
          for byte in out {
            *byte |= 1;
          }
          Ok(())
        })
        .expect("a PKCS #1 v1.5 ciphertext");
      run.publish(&oaep);
      run.publish(&pkcs1);
      let mut out = vec![0; key.signature_len()];
      for (oaep_call, pkcs1_call, flip) in [
        ("decrypt_oaep", "decrypt_pkcs1v15", 0),
        ("decrypt_oaep, a rejection", "decrypt_pkcs1v15, a rejection", 1),
      ] {
        oaep[100] ^= flip;
        pkcs1[100] ^= flip;
        let mut opened = None;
        run.call(oaep_call, || {
          opened = key
            .decrypt_oaep(RsaOaepProfile::Sha256, b"", black_box(&oaep), black_box(&mut out))
            .ok();
        });
        assert_eq!(opened, (flip == 0).then_some(length), "a wrong verdict");
        // A padding error is no public result: the call then returns a pseudorandom message. Its caller holds
        // the length.
        run.call(pkcs1_call, || {
          opened = key.decrypt_pkcs1v15(black_box(&pkcs1), black_box(&mut out)).ok()
        });
        run.publish(opened.unwrap_or_default().to_le_bytes());
        assert_eq!(
          opened == Some(length) && out[..length] == plaintext,
          flip == 0,
          "a wrong message"
        );
      }
      run.publish(&oaep);
      run.publish(&pkcs1);
    });
  }
}

// The rows end before the messages: the nonce of a context is no secret, and it stays on the stack. X-Wing also
// holds the working values of ML-KEM, which this survey does not cover.
fn hpke(survey: &mut Survey) {
  type Suite = HpkeX25519HkdfSha256Aes128Gcm;
  survey.row("hpke x25519", |run| {
    let (ikm, info) = (run.bytes(0, 32), public(1, 30));
    run.call("derive_keypair_in", || {
      black_box(&Suite::derive_keypair_in(black_box(&ikm), Global));
    });
    let private = Suite::derive_keypair_in(&ikm, Global);
    let public = private.public_key();
    run.publish(public.as_bytes());
    let mut random = run.random(2);
    run.call("sender setup_in", || {
      black_box(&HpkeSender::<Suite>::setup_in(
        black_box(&public),
        black_box(&info),
        &mut random,
        Global,
      ));
    });
    let (enc, sender) = HpkeSender::<Suite>::setup_in(&public, &info, run.random(2), Global).expect("a public key");
    run.publish(enc.as_bytes());
    run.call("receiver setup_in", || {
      black_box(&HpkeReceiver::<Suite>::setup_in(
        black_box(&enc),
        black_box(&private),
        black_box(&info),
        Global,
      ));
    });
    let mut exported = [0; 80];
    run.call("export", || {
      sender
        .export(b"exporter", black_box(&mut exported))
        .expect("a short output")
    });
  });
}

fn signatures(survey: &mut Survey) {
  macro_rules! slh_dsa {
    ($($name:literal, $profile:ident, $secret:ident;)+) => {$(
      survey.row($name, |run| {
        let mut random = run.random(0);
        run.call("generate_keypair_in", || {
          black_box(&$profile::generate_keypair_in(&mut random, Global));
        });
        let (public, key) = $profile::generate_keypair(run.random(0)).expect("a key pair");
        run.publish(public.as_bytes());
        let mut der = [0; $secret::PKCS8_DER_LENGTH];
        key.to_pkcs8_der_into(&mut der);
        run.call("from_pkcs8_der_in", || {
          black_box(&$secret::from_pkcs8_der_in(black_box(&der), Global));
        });
        let mut signature = Box::new([0; $profile::SIGNATURE_LENGTH]);
        let mut random = run.random(1);
        run.call("sign_with", || {
          key.sign_with(black_box(b"message"), b"", &mut random, black_box(&mut signature)).expect("a signature");
        });
        run.publish(&signature[..]);
      });
    )+};
  }
  slh_dsa! {
    "slh-dsa-sha2-128f", SlhDsaSha2_128f, SlhDsaSha2_128fSecretKey;
    "slh-dsa-sha2-192f", SlhDsaSha2_192f, SlhDsaSha2_192fSecretKey;
    "slh-dsa-sha2-256f", SlhDsaSha2_256f, SlhDsaSha2_256fSecretKey;
    "slh-dsa-shake-128f", SlhDsaShake128f, SlhDsaShake128fSecretKey;
    "slh-dsa-shake-192f", SlhDsaShake192f, SlhDsaShake192fSecretKey;
    "slh-dsa-shake-256f", SlhDsaShake256f, SlhDsaShake256fSecretKey;
  }
}

/// Leaves out the CPU capabilities that `arguments` names, and returns the other arguments.
fn select_kernels(arguments: Vec<String>) -> Vec<String> {
  use rscrypto::platform::{Detected, expert};
  let host = expert::detect_uncached();
  let mut caps = host.caps;
  let filters = arguments
    .into_iter()
    .filter(|argument| {
      let left_out = cfg_select! {
        target_arch = "x86_64" => {{
          use rscrypto::platform::caps::x86;
          match argument.as_str() {
            "avx512" => x86::AVX512_READY,
            "avx2" => x86::AVX2,
            "sha" => x86::SHA.union(x86::SHA512),
            _ => return true,
          }
        }}
        _ => {{
          use rscrypto::platform::caps::aarch64;
          match argument.as_str() {
            "sve2" => aarch64::SVE2,
            "sha" => aarch64::SHA2.union(aarch64::SHA512),
            _ => return true,
          }
        }}
      };
      caps = caps.difference(left_out);
      false
    })
    .collect();
  expert::try_set_override(Some(Detected { caps, arch: host.arch })).expect("the override precedes detection");
  filters
}

pub(crate) fn run_all() -> bool {
  let filters = select_kernels(std::env::args().skip(1).collect());
  // The first output also allocates its buffer, which outlives the heap of a row.
  println!("{:?}", rscrypto::platform::caps());

  // Controls: the survey finds a planted secret, and it finds nothing after a clear or a publication.
  for (name, clear, publish) in [
    ("planted", false, false),
    ("cleared", true, false),
    ("public", false, true),
  ] {
    let mut survey = Survey::new(Vec::new());
    survey.row(&format!("control, {name}"), |run| {
      let secret = run.bytes(0, 200);
      run.call("plant", || plant(&secret, clear));
      if publish {
        run.publish(secret);
      }
    });
    assert_eq!(survey.finds == 0, clear || publish, "the survey is broken");
  }

  let mut survey = Survey::new(filters);
  aeads(&mut survey);
  header_masks(&mut survey);
  macs(&mut survey);
  key_derivation(&mut survey);
  blake3(&mut survey);
  generator(&mut survey);
  curves(&mut survey);
  rsa(&mut survey);
  hpke(&mut survey);
  signatures(&mut survey);
  println!("{} calls, {} with a secret on the stack", survey.calls, survey.finds);
  survey.finds == 0
}
