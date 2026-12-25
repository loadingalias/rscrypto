//! Native residue measurement of the AES operations on a private, painted stack.
//!
//! Each setup, seal, open, header mask, and QUIC-LB call runs on a fresh stack. The harness then searches
//! the touched stack for each 4-byte word of the call's secrets: keys, key schedules, hash powers, CMAC
//! subkeys, keystream, and plaintext. An oracle derives them from the standards, and it must reproduce
//! each AES-GCM and AES-GCM-SIV tag. The bitsliced schedule of software AES has no standard form, so its
//! 8-byte words come from the heap block that holds it.
//!
//! A 4-byte word can occur by chance. So a find counts only when a second run, with other inputs, finds
//! the same secret after the same operation. A constructor returns its context by value, so the harness
//! reports a setup and does not judge it. Every other find fails the run.
//!
//! `--without-avx512` selects the AES-NI kernels on an x86-64 CPU with AVX-512.

#[cfg(all(
  any(target_arch = "aarch64", target_arch = "x86_64"),
  any(target_os = "macos", target_os = "linux")
))]
mod native_stack;

#[cfg(all(
  any(target_arch = "aarch64", target_arch = "x86_64"),
  any(target_os = "macos", target_os = "linux")
))]
mod oracle {
  use core::array::from_fn;
  use std::sync::LazyLock;

  /// Multiplication in GF(2^8) (FIPS 197 section 4.2).
  fn times(mut a: u8, b: u8) -> u8 {
    (0..8).fold(0, |product, bit| {
      let term = if (b >> bit) & 1 == 1 { a } else { 0 };
      a = (a << 1) ^ if a >> 7 == 1 { 0x1b } else { 0 };
      product ^ term
    })
  }

  /// The S-box (FIPS 197 section 5.1.1).
  static SBOX: LazyLock<[u8; 256]> = LazyLock::new(|| {
    let bytes: [u8; 256] = from_fn(|value| u8::try_from(value).expect("a byte"));
    bytes.map(|byte| {
      let inverse = bytes.into_iter().find(|&other| times(byte, other) == 1).unwrap_or(0);
      (0..5).fold(0x63, |sum, turn| sum ^ inverse.rotate_left(turn))
    })
  });

  fn substitute(byte: u8) -> u8 {
    SBOX[usize::from(byte)]
  }

  /// The key schedule in words (FIPS 197 section 5.2).
  pub(super) fn schedule(key: &[u8]) -> Vec<[u8; 4]> {
    let mut words = key.as_chunks::<4>().0.to_vec();
    let length = words.len();
    let mut round_constant = 1;
    for index in length..length.strict_add(7).strict_mul(4) {
      let mut word = words[index.strict_sub(1)];
      if index.is_multiple_of(length) {
        word.rotate_left(1);
        word = word.map(substitute);
        word[0] ^= round_constant;
        round_constant = times(round_constant, 2);
      } else if length == 8 && index % 8 == 4 {
        word = word.map(substitute);
      }
      words.push(from_fn(|byte| words[index.strict_sub(length)][byte] ^ word[byte]));
    }
    words
  }

  /// The encryption of one block (FIPS 197 section 5.1).
  pub(super) fn encrypt(key: &[u8], block: [u8; 16]) -> [u8; 16] {
    let schedule = schedule(key);
    let round_keys = schedule.as_chunks::<4>().0;
    let last = round_keys.len().strict_sub(1);
    let mut state: [u8; 16] = from_fn(|i| block[i] ^ round_keys[0].as_flattened()[i]);
    for (round, round_key) in round_keys.iter().enumerate().skip(1) {
      // Row `r` turns left by `r` columns, so byte `i` comes from byte `i + 4 * (i % 4)`.
      let shifted: [u8; 16] = from_fn(|i| substitute(state[i.strict_mul(5) % 16]));
      let mixed = |i: usize| {
        let at = |row: usize| shifted[(i & !3) | (i.strict_add(row) & 3)];
        times(at(0), 2) ^ times(at(1), 3) ^ at(2) ^ at(3)
      };
      state = from_fn(|i| round_key.as_flattened()[i] ^ if round == last { shifted[i] } else { mixed(i) });
    }
    state
  }

  /// `a * b * x^-128` in the field of POLYVAL (RFC 8452 section 3).
  pub(super) fn dot(a: u128, b: u128) -> u128 {
    (0..128).fold(0, |sum, bit| {
      let sum = sum ^ if (b >> bit) & 1 == 1 { a } else { 0 };
      (sum >> 1) ^ if sum & 1 == 1 { 0xe1 << 120 } else { 0 }
    })
  }

  /// POLYVAL under `h` of `parts`, each with zero padding. `number` reads one block.
  pub(super) fn polyval(h: u128, parts: [&[u8]; 3], number: fn([u8; 16]) -> u128) -> u128 {
    parts.iter().flat_map(|part| part.chunks(16)).fold(0, |sum, part| {
      let mut block = [0; 16];
      block[..part.len()].copy_from_slice(part);
      dot(sum ^ number(block), h)
    })
  }

  /// The length of `bytes` in bits.
  pub(super) fn bits(bytes: &[u8]) -> u64 {
    u64::try_from(bytes.len()).expect("a short input").strict_mul(8)
  }
}

#[cfg(all(
  any(target_arch = "aarch64", target_arch = "x86_64"),
  any(target_os = "macos", target_os = "linux")
))]
mod native {
  extern crate alloc;

  use alloc::collections::BTreeMap;
  use core::{
    alloc::{GlobalAlloc, Layout},
    hint::black_box,
    ptr::null_mut,
    sync::atomic::{AtomicPtr, Ordering},
  };
  use std::{alloc::System, collections::HashMap};

  use rscrypto::{
    AeadGather, Aes128Gcm, Aes128GcmKey, Aes128GcmSiv, Aes128GcmSivKey, Aes256Gcm, Aes256GcmKey, Aes256GcmSiv,
    Aes256GcmSivKey, AesSivCmac256, AesSivCmac256Key, AesSivCmac256Nonce,
    aead::{
      Nonce96,
      expert::{
        AeadWithNonce,
        header_protection::{
          Aes128HeaderProtection, Aes128HeaderProtectionKey, Aes256HeaderProtection, Aes256HeaderProtectionKey,
        },
        quic_lb::{QuicLbCipher, QuicLbKey},
      },
    },
  };

  use crate::{
    native_stack::{PAINT, input, measure, plant},
    oracle::{bits, dot, encrypt, polyval, schedule},
  };

  const LENGTHS: [usize; 14] = [0, 1, 15, 16, 31, 64, 100, 128, 200, 256, 500, 1024, 1350, 4101];
  const AAD_LENGTHS: [usize; 4] = [0, 13, 64, 77];

  /// Records the last heap block that a bitsliced schedule can use.
  struct Recorder;

  static SCHEDULE: AtomicPtr<u8> = AtomicPtr::new(null_mut());

  #[global_allocator]
  static ALLOCATOR: Recorder = Recorder;

  // SAFETY: each method forwards its arguments unchanged to `System`, which upholds the `GlobalAlloc`
  // contract. The recorder has no other memory effect.
  unsafe impl GlobalAlloc for Recorder {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
      // SAFETY: the caller's layout contract is forwarded unchanged.
      let block = unsafe { System.alloc(layout) };
      if layout.size() == 11 * 64 || layout.size() == 15 * 64 {
        SCHEDULE.store(block, Ordering::Relaxed);
      }
      block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
      // SAFETY: `block` came from `alloc` with this `layout`.
      unsafe { System.dealloc(block, layout) }
    }
  }

  /// The bitsliced schedule of `key`, or nothing when hardware AES serves it.
  fn sliced_schedule(key: &[u8]) -> Vec<u64> {
    fn while_alive<C>(new: impl FnOnce() -> C, rounds: usize) -> Vec<u64> {
      SCHEDULE.store(null_mut(), Ordering::Relaxed);
      let _cipher = new();
      let block = SCHEDULE.load(Ordering::Relaxed);
      if block.is_null() {
        return Vec::new();
      }
      // SAFETY: the live cipher owns this heap block of `rounds` initialized 64-byte round keys.
      let bytes = unsafe { core::slice::from_raw_parts(block, rounds.strict_mul(64)) };
      bytes
        .as_chunks()
        .0
        .iter()
        .map(|word| u64::from_ne_bytes(*word))
        .collect()
    }
    match key.try_into() {
      Ok(key) => while_alive(|| Aes128Gcm::new(&Aes128GcmKey::from_bytes(key)), 11),
      Err(_) => {
        let key = key.try_into().expect("a 16-byte or 32-byte key");
        while_alive(|| Aes256Gcm::new(&Aes256GcmKey::from_bytes(key)), 15)
      }
    }
  }

  /// The secret words of one call, each with the name of its secret.
  #[derive(Clone, Default)]
  struct Secrets {
    words: HashMap<u32, &'static str>,
    sliced: HashMap<u64, &'static str>,
  }

  /// The number of the found words of each secret.
  type Found = BTreeMap<&'static str, usize>;

  fn count(found: &mut Found, secret: &'static str, words: usize) {
    let total = found.entry(secret).or_default();
    *total = total.strict_add(words);
  }

  impl Secrets {
    fn add(&mut self, name: &'static str, bytes: &[u8]) {
      let words = bytes.as_chunks().0.iter().map(|word| u32::from_ne_bytes(*word));
      self.words.extend(words.map(|word| (word, name)));
    }

    /// A key and its schedule.
    fn add_key(&mut self, name: &'static str, key: &[u8]) {
      self.add(name, schedule(key).as_flattened());
      // A bitsliced word repeats each bit four times, so a word of few ones or few zeros is not specific.
      let words = sliced_schedule(key)
        .into_iter()
        .filter(|word| (12..=52).contains(&word.count_ones()));
      self.sliced.extend(words.map(|word| (word, name)));
    }

    /// The first 16 powers of a hash key, and the sums of their halves, which Karatsuba products use.
    fn add_hash_key(&mut self, h: u128) {
      let mut power = h;
      for _ in 0..16 {
        self.add("hash key", &power.to_le_bytes());
        let half =
          u64::try_from(power >> 64).expect("64 bits") ^ u64::try_from(power & u128::from(u64::MAX)).expect("64 bits");
        self.add("hash key", &half.to_le_bytes());
        power = dot(power, h);
      }
    }

    /// Removes the words of `bytes`, which a call makes public.
    fn publish(&mut self, bytes: &[u8]) {
      for word in bytes.as_chunks().0 {
        self.words.remove(&u32::from_ne_bytes(*word));
      }
    }

    fn with_message(&self, plaintext: &[u8], ciphertext: &[u8]) -> Self {
      let mut secrets = self.clone();
      let keystream: Vec<u8> = plaintext
        .iter()
        .zip(ciphertext)
        .map(|(left, right)| left ^ right)
        .collect();
      secrets.add("keystream", &keystream);
      secrets.add("plaintext", plaintext);
      secrets
    }

    /// The secrets in the touched part of `stack`.
    fn find(&self, stack: &[u8]) -> Found {
      let touched = stack.iter().position(|&byte| byte != PAINT).unwrap_or(stack.len());
      let mut found = Found::new();
      let words = stack[touched & !3..]
        .as_chunks()
        .0
        .iter()
        .filter_map(|word| self.words.get(&u32::from_ne_bytes(*word)));
      let sliced = stack[touched & !7..]
        .as_chunks()
        .0
        .iter()
        .filter_map(|word| self.sliced.get(&u64::from_ne_bytes(*word)));
      for name in words.chain(sliced) {
        count(&mut found, name, 1);
      }
      found
    }
  }

  /// One run of all operations with the inputs of `seed`.
  #[derive(Default)]
  struct Run {
    seed: u64,
    rows: BTreeMap<String, Found>,
  }

  impl Run {
    /// The input `tag`: 0 is the key, 1 the nonce, 2 the plaintext, and 3 the AAD. `input` gives the
    /// streams of neighboring arguments the same bytes, so the factor keeps these four apart.
    fn bytes(&self, tag: u64, length: usize) -> Vec<u8> {
      (0..)
        .flat_map(|index| input(self.seed.strict_mul(4).strict_add(tag).strict_mul(8), index))
        .take(length)
        .collect()
    }

    fn array<const N: usize>(&self, tag: u64) -> [u8; N] {
      self.bytes(tag, N).try_into().expect("an exact length")
    }

    fn row(&mut self, name: String, secrets: &Secrets, stack: &[u8]) {
      let row = self.rows.entry(name).or_default();
      for (secret, words) in secrets.find(stack) {
        count(row, secret, words);
      }
    }

    /// Setup, and each seal, open, and rejected open. `tag` is the oracle: it returns the tag of an AAD, a
    /// plaintext, and a ciphertext.
    fn aead<C>(
      &mut self,
      name: &str,
      key: &C::Key,
      secrets: &Secrets,
      tag: impl Fn(&[u8], &[u8], &[u8]) -> [u8; 16],
    ) -> C
    where
      C: AeadWithNonce<Nonce = Nonce96>,
    {
      let nonce = Nonce96::from_bytes(self.array(1));
      let mut cipher = C::new(key);
      let stack = measure(|| cipher = C::new(black_box(key)));
      self.row(format!("{name} setup"), secrets, &stack);
      for (length, aad_length) in LENGTHS
        .into_iter()
        .flat_map(|length| AAD_LENGTHS.map(|aad| (length, aad)))
      {
        let (plaintext, aad) = (self.bytes(2, length), self.bytes(3, aad_length));
        let mut text = plaintext.clone();
        let mut sealed = None;
        let stack = measure(|| sealed = Some(cipher.encrypt_in_place(&nonce, black_box(&aad), black_box(&mut text))));
        let sealed = sealed.expect("the call ran").expect("a short message");
        let mut expected = tag(&aad, &plaintext, &text);
        assert_eq!(sealed.as_ref(), expected, "{name}: the oracle disagrees");
        let mut secrets = secrets.with_message(&plaintext, &text);
        // The tag of an empty message without AAD is its own mask.
        secrets.publish(&expected);
        self.row(format!("{name} seal"), &secrets, &stack);

        let mut rejected = text.clone();
        let mut result = None;
        let stack = measure(|| {
          result = Some(cipher.decrypt_in_place(&nonce, black_box(&aad), black_box(&mut text), black_box(&sealed)))
        });
        assert!(result == Some(Ok(())) && text == plaintext, "{name}: open failed");
        self.row(format!("{name} open"), &secrets, &stack);
        expected[0] ^= 1;
        let wrong = C::tag_from_slice(&expected).expect("a 16-byte tag");
        let stack = measure(|| {
          result = Some(cipher.decrypt_in_place(&nonce, black_box(&aad), black_box(&mut rejected), black_box(&wrong)))
        });
        assert!(
          result.is_some_and(|result| result.is_err()),
          "{name}: a wrong tag passed"
        );
        self.row(format!("{name} rejected open"), &secrets, &stack);
      }
      cipher
    }

    /// Seals and opens of a message in two pieces.
    fn pieces<C>(&mut self, name: &str, cipher: &C, secrets: &Secrets)
    where
      C: AeadGather + AeadWithNonce<Nonce = Nonce96>,
    {
      let (nonce, aad) = (Nonce96::from_bytes(self.array(1)), self.bytes(3, 13));
      for (length, cut) in LENGTHS
        .into_iter()
        .flat_map(|length| [1, 5, 16, 100, 700].map(|cut| (length, cut)))
      {
        if cut >= length {
          continue;
        }
        let plaintext = self.bytes(2, length);
        let (first, second) = plaintext.split_at(cut);
        let mut text = vec![0; length];
        let mut sealed = None;
        let stack = measure(|| {
          sealed = Some(cipher.encrypt_gather(
            &nonce,
            black_box(&aad),
            black_box([first, second]),
            black_box(&mut text),
          ))
        });
        let sealed = sealed.expect("the call ran").expect("a short message");
        let secrets = secrets.with_message(&plaintext, &text);
        self.row(format!("{name} gather seal"), &secrets, &stack);
        let (first, second) = text.split_at_mut(cut);
        let mut result = None;
        let stack = measure(|| {
          result = Some(cipher.decrypt_in_place_segments(
            &nonce,
            black_box(&aad),
            black_box(&mut [&mut *first, &mut *second]),
            black_box(&sealed),
          ));
        });
        assert!(
          result == Some(Ok(())) && text == plaintext,
          "{name}: segmented open failed"
        );
        self.row(format!("{name} segmented open"), &secrets, &stack);
      }
    }

    fn gcm<C>(&mut self, name: &str, raw: &[u8], key: &C::Key)
    where
      C: AeadGather + AeadWithNonce<Nonce = Nonce96>,
    {
      // The hash key of GHASH as a POLYVAL key (RFC 8452 appendix A).
      let h = u128::from_be_bytes(encrypt(raw, [0; 16]));
      let h = (h << 1)
        ^ if h >> 127 == 1 {
          (0b11 << 126) | (1 << 121) | 1
        } else {
          0
        };
      let mut j0 = [0; 16];
      j0[..12].copy_from_slice(&self.array::<12>(1));
      j0[15] = 1;
      let mask = u128::from_be_bytes(encrypt(raw, j0));
      let mut secrets = Secrets::default();
      secrets.add_key("key", raw);
      secrets.add_hash_key(h);
      secrets.add("tag mask", &mask.to_be_bytes());
      let cipher = self.aead::<C>(name, key, &secrets, |aad, _, ciphertext| {
        let lengths = [aad, ciphertext].map(|part| bits(part).to_be_bytes());
        (mask ^ polyval(h, [aad, ciphertext, lengths.as_flattened()], u128::from_be_bytes)).to_be_bytes()
      });
      self.pieces(name, &cipher, &secrets);
    }

    fn gcm_siv<C>(&mut self, name: &str, raw: &[u8], key: &C::Key)
    where
      C: AeadWithNonce<Nonce = Nonce96>,
    {
      // The message keys (RFC 8452 section 4).
      let nonce = self.array::<12>(1);
      let derived = (0u8..).flat_map(|counter| {
        let mut block = [0; 16];
        block[0] = counter;
        block[4..].copy_from_slice(&nonce);
        encrypt(raw, block).into_iter().take(8)
      });
      let derived: Vec<u8> = derived.take(raw.len().strict_add(16)).collect();
      let (h, message_key) = derived.split_first_chunk().expect("48 bytes at most");
      let h = u128::from_le_bytes(*h);
      let mut secrets = Secrets::default();
      secrets.add_key("key", raw);
      secrets.add_key("message key", message_key);
      secrets.add_hash_key(h);
      self.aead::<C>(name, key, &secrets, |aad, plaintext, _| {
        let lengths = [aad, plaintext].map(|part| bits(part).to_le_bytes());
        let mut block = polyval(h, [aad, plaintext, lengths.as_flattened()], u128::from_le_bytes).to_le_bytes();
        for (byte, nonce) in block.iter_mut().zip(nonce) {
          *byte ^= nonce;
        }
        block[15] &= 0x7f;
        encrypt(message_key, block)
      });
    }

    fn siv(&mut self) {
      let raw: [u8; 32] = self.array(0);
      let (mac_key, counter_key) = raw.split_at(16);
      let mut secrets = Secrets::default();
      secrets.add_key("MAC key", mac_key);
      secrets.add_key("counter key", counter_key);
      // The subkeys (SP 800-38B section 6.1) and the CMAC of the zero block, in both byte orders.
      let double = |block: u128| (block << 1) ^ if block >> 127 == 1 { 0x87 } else { 0 };
      let l = u128::from_be_bytes(encrypt(mac_key, [0; 16]));
      let zero_mac = u128::from_be_bytes(encrypt(mac_key, double(l).to_be_bytes()));
      for subkey in [l, double(l), double(double(l)), zero_mac] {
        secrets.add("CMAC subkeys", &subkey.to_be_bytes());
        secrets.add("CMAC subkeys", &subkey.to_le_bytes());
      }

      let key = AesSivCmac256Key::from_bytes(raw);
      let mut cipher = AesSivCmac256::new(&key);
      let stack = measure(|| cipher = AesSivCmac256::new(black_box(&key)));
      self.row("aes-siv setup".into(), &secrets, &stack);
      let nonce = self.bytes(1, 12);
      let nonce = AesSivCmac256Nonce::try_from(&nonce[..]).expect("a nonempty nonce");
      for (length, aad_length) in LENGTHS
        .into_iter()
        .flat_map(|length| AAD_LENGTHS.map(|aad| (length, aad)))
      {
        let (plaintext, aad) = (self.bytes(2, length), self.bytes(3, aad_length));
        let mut text = plaintext.clone();
        let mut tag = None;
        let stack = measure(|| tag = Some(cipher.seal_in_place(nonce, black_box(&aad), black_box(&mut text))));
        let tag = tag.expect("the call ran");
        let secrets = secrets.with_message(&plaintext, &text);
        self.row("aes-siv seal".into(), &secrets, &stack);
        let mut result = None;
        let stack = measure(|| {
          result = Some(cipher.open_in_place(nonce, black_box(&aad), black_box(&mut text), black_box(&tag)))
        });
        assert!(result == Some(Ok(())) && text == plaintext, "aes-siv: open failed");
        self.row("aes-siv open".into(), &secrets, &stack);
      }
    }

    /// One header-protection context and one mask.
    fn header<C>(&mut self, name: &str, raw: &[u8], new: impl Fn() -> C, mask: impl Fn(&C, &[u8; 16]) -> [u8; 5]) {
      let sample = self.array(1);
      let output = encrypt(raw, sample);
      let mut secrets = Secrets::default();
      secrets.add_key("key", raw);
      // The caller gets the first five bytes.
      secrets.add("rest of the output", &output[8..]);
      let mut context = new();
      let stack = measure(|| context = new());
      self.row(format!("{name} setup"), &secrets, &stack);
      let mut result = [0; 5];
      let stack = measure(|| result = mask(&context, black_box(&sample)));
      assert_eq!(result, output[..5], "{name}: the oracle disagrees");
      self.row(format!("{name} mask"), &secrets, &stack);
    }

    /// The one-block and the four-pass form of QUIC-LB.
    fn quic_lb(&mut self) {
      let raw: [u8; 16] = self.array(0);
      let key = QuicLbKey::from_bytes(raw);
      let mut secrets = Secrets::default();
      secrets.add_key("key", &raw);
      for (name, server_id, nonce) in [
        ("quic-lb one block", 8, 8),
        ("quic-lb four passes", 4, 6),
        ("quic-lb four passes", 9, 6),
      ] {
        let new = || QuicLbCipher::new(black_box(&key), server_id, nonce).expect("QUIC-LB lengths");
        let mut cipher = new();
        let stack = measure(|| cipher = new());
        self.row(format!("{name} setup"), &secrets, &stack);
        let plaintext: [u8; 19] = self.array(2);
        let mut block = plaintext;
        let mut secrets = secrets.clone();
        secrets.add("server ID", &plaintext[..server_id]);
        let stack = measure(|| cipher.encrypt(black_box(&mut block)));
        self.row(format!("{name} encrypt"), &secrets, &stack);
        let stack = measure(|| cipher.decrypt_server_id(black_box(&mut block)));
        assert_eq!(block[..server_id], plaintext[..server_id], "{name}: decryption failed");
        self.row(format!("{name} decrypt"), &secrets, &stack);
      }
    }

    fn all(seed: u64) -> Self {
      let mut run = Self {
        seed,
        ..Self::default()
      };
      let (short, long) = (run.array(0), run.array(0));
      run.gcm::<Aes128Gcm>("aes-128-gcm", &short, &Aes128GcmKey::from_bytes(short));
      run.gcm::<Aes256Gcm>("aes-256-gcm", &long, &Aes256GcmKey::from_bytes(long));
      run.gcm_siv::<Aes128GcmSiv>("aes-128-gcm-siv", &short, &Aes128GcmSivKey::from_bytes(short));
      run.gcm_siv::<Aes256GcmSiv>("aes-256-gcm-siv", &long, &Aes256GcmSivKey::from_bytes(long));
      run.siv();
      let key = Aes128HeaderProtectionKey::from_bytes(short);
      run.header(
        "aes-128 header",
        &short,
        || Aes128HeaderProtection::new(black_box(&key)),
        Aes128HeaderProtection::mask,
      );
      let key = Aes256HeaderProtectionKey::from_bytes(long);
      run.header(
        "aes-256 header",
        &long,
        || Aes256HeaderProtection::new(black_box(&key)),
        Aes256HeaderProtection::mask,
      );
      run.quic_lb();
      run
    }
  }

  fn select_kernels(arguments: &[String]) {
    #[cfg(target_arch = "x86_64")]
    if arguments == ["--without-avx512"] {
      use rscrypto::platform::{Detected, caps::x86, expert};
      let host = expert::detect_uncached();
      let caps = host.caps.difference(x86::AVX512_READY);
      return expert::try_set_override(Some(Detected { caps, arch: host.arch }))
        .expect("the override precedes detection");
    }
    assert!(arguments.is_empty(), "unknown arguments: {arguments:?}");
  }

  pub(super) fn run_all() -> bool {
    select_kernels(&std::env::args().skip(1).collect::<Vec<_>>());

    // Controls: the search finds a planted secret, and it finds nothing after a clear.
    let secret = schedule(&input(0, 0));
    let mut control = Secrets::default();
    control.add("control", secret.as_flattened());
    assert!(control.find(&measure(|| plant(secret.as_flattened(), false)))["control"] >= secret.len());
    assert!(control.find(&measure(|| plant(secret.as_flattened(), true))).is_empty());

    let [first, second] = [1, 2].map(|seed| Run::all(seed).rows);
    let mut passed = true;
    for (name, found) in first {
      let found: Vec<_> = found
        .into_iter()
        .filter_map(|(secret, count)| Some(format!("{secret} {}", count.min(*second[&name].get(secret)?))))
        .collect();
      let judged = !name.ends_with("setup");
      passed &= found.is_empty() || !judged;
      let verdict = if found.is_empty() {
        "none".into()
      } else {
        found.join(", ")
      };
      println!("{name}: {verdict}{}", if judged { "" } else { " (report only)" });
    }
    passed
  }
}

#[cfg(all(
  any(target_arch = "aarch64", target_arch = "x86_64"),
  any(target_os = "macos", target_os = "linux")
))]
fn main() {
  std::process::exit(if native::run_all() { 0 } else { 1 });
}

#[cfg(not(all(
  any(target_arch = "aarch64", target_arch = "x86_64"),
  any(target_os = "macos", target_os = "linux")
)))]
fn main() {
  eprintln!("the native AES residue measurement requires macOS or Linux on AArch64 or x86-64");
  std::process::exit(2);
}
