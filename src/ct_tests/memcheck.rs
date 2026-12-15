//! Valgrind Memcheck evidence for the constant-time roots.
//!
//! A case marks each secret input undefined, calls one root, and marks each declared public output
//! defined. Memcheck then reports each branch, memory address, and system-call argument that depends
//! on a secret. `ct.toml` declares the names that each case marks, and the CT runner compares them
//! with the record that the case prints. Each case calls its root through an opaque pointer, so
//! Memcheck runs the linked root, not a copy that the compiler inlined and specialized. Setup runs
//! before the marks, or with error reporting off, so each report belongs to the root. The client
//! requests are the sequences of Valgrind 3.28.1 `valgrind.h`. On hardware they leave every register
//! unchanged and return zero.

use core::hint::black_box;
use core::ops::Range;
use std::io::Write as _;

use rscrypto::aead::expert::AeadWithNonce as _;
use rscrypto::aead::{Nonce96, Nonce128, Nonce192, Nonce256};
use rscrypto::{
  Aegis256, Aegis256Key, Aes128Gcm, Aes128GcmKey, Aes128GcmSiv, Aes128GcmSivKey, Aes256Gcm, Aes256GcmKey, Aes256GcmSiv,
  Aes256GcmSivKey, AesSivCmac256, AesSivCmac256Key, AesSivCmac256Nonce, AsconAead128, AsconAead128Key, Blake3,
  ChaCha20Poly1305, ChaCha20Poly1305Key, HmacSha256, HmacSha384, HmacSha512, Kmac256, MlDsa44, MlDsa65, MlDsa87,
  MlKem512, MlKem512DecapsulationKey, MlKem768, MlKem768DecapsulationKey, MlKem1024, MlKem1024DecapsulationKey,
  RsaEncryptionError, RsaOaepProfile, RsaPrivateKey, RsaPublicKeyPolicy, SlhDsaSha2_128s, SlhDsaSha2_128sSecretKey,
  XChaCha20Poly1305, XChaCha20Poly1305Key, XWing,
};

use super::{leaves, mldsa, operations};

const RUNNING_ON_VALGRIND: usize = 0x1001;
const CHANGE_ERR_DISABLEMENT: usize = 0x1801;
const MAKE_MEM_UNDEFINED: usize = 0x4d43_0001;
const MAKE_MEM_DEFINED: usize = 0x4d43_0002;
const STATUS_OK: u8 = 1;
const MESSAGE: &[u8] = b"rscrypto Memcheck evidence message";

/// Issue one client request with two arguments and return its result.
#[inline(always)]
fn request(code: usize, first: usize, second: usize) -> usize {
  let args = [code, first, second, 0, 0, 0];
  let result: usize;
  // SAFETY: Each sequence reads the six-word argument block, which lives across the call. The
  // preamble rotates one register by 128 bits or writes the zero register, so it leaves each
  // register unchanged. Valgrind replaces the marker instruction with the request and writes only
  // the result register. On hardware the marker is a no-op and the result keeps its zero default.
  unsafe {
    #[cfg(target_arch = "x86_64")]
    core::arch::asm!(
      "rol rdi, 3", "rol rdi, 13", "rol rdi, 61", "rol rdi, 51", "xchg rbx, rbx",
      in("rax") args.as_ptr(), inout("rdx") 0usize => result, options(nostack),
    );
    #[cfg(target_arch = "aarch64")]
    core::arch::asm!(
      "ror x12, x12, #3", "ror x12, x12, #13", "ror x12, x12, #51", "ror x12, x12, #61", "orr x10, x10, x10",
      inout("x3") 0usize => result, in("x4") args.as_ptr(), options(nostack),
    );
    #[cfg(target_arch = "powerpc64")]
    core::arch::asm!(
      "rotldi 0, 0, 3", "rotldi 0, 0, 13", "rotldi 0, 0, 61", "rotldi 0, 0, 51", "or 1, 1, 1",
      inout("r3") 0usize => result, in("r4") args.as_ptr(), options(nostack),
    );
    #[cfg(target_arch = "s390x")]
    core::arch::asm!(
      "lr %r15, %r15", "lr %r1, %r1", "lr %r2, %r2", "lr %r3, %r3", "lr %r2, %r2",
      in("r2") args.as_ptr(), inout("r3") 0usize => result, options(nostack),
    );
    #[cfg(target_arch = "riscv64")]
    core::arch::asm!(
      ".option push", ".option norvc",
      "srli zero, zero, 3", "srli zero, zero, 13", "srli zero, zero, 51", "srli zero, zero, 61",
      "or a0, a0, a0", ".option pop",
      inout("a3") 0usize => result, in("a4") args.as_ptr(), options(nostack),
    );
  }
  result
}

/// Run setup on marked bytes with error reporting off, so only the root's reports count.
fn quietly<R>(setup: impl FnOnce() -> R) -> R {
  request(CHANGE_ERR_DISABLEMENT, 1, 0);
  let result = setup();
  request(CHANGE_ERR_DISABLEMENT, usize::MAX, 0);
  result
}

/// Call a root through an opaque pointer, so the case runs the linked root.
macro_rules! root {
  ($root:expr $(, $arg:expr)* $(,)?) => {{
    let root = black_box::<unsafe extern "C" fn($(root!(@any $arg)),*) -> _>($root);
    // SAFETY: Each case passes buffers that live across the call and have the lengths that the root's
    // contract names. Output buffers are exclusive. An RSA key comes from the fixture import root.
    unsafe { root($($arg),*) }
  }};
  (@any $arg:expr) => { _ };
}

/// The names that one case marks, each once, in first-mark order.
#[derive(Default)]
struct Marks {
  secret: Vec<&'static str>,
  public: Vec<&'static str>,
}

impl Marks {
  /// Make the bytes undefined: Memcheck reports each later branch, address, or system call on them.
  /// The exclusive borrow makes the compiler reload the bytes, so no constant copy escapes the mark.
  fn secret<T: ?Sized>(&mut self, name: &'static str, value: &mut T) {
    let len = size_of_val(value);
    request(
      MAKE_MEM_UNDEFINED,
      core::ptr::from_mut(value).cast::<u8>().expose_provenance(),
      len,
    );
    if !self.secret.contains(&name) {
      self.secret.push(name);
    }
  }

  /// Make a declared public output defined, then return it.
  fn public<T: Copy>(&mut self, name: &'static str, value: T) -> T {
    let value = black_box(value);
    request(
      MAKE_MEM_DEFINED,
      (&raw const value).cast::<u8>().expose_provenance(),
      size_of::<T>(),
    );
    if !self.public.contains(&name) {
      self.public.push(name);
    }
    black_box(value)
  }

  /// Declassify a root's status and require success.
  fn ok(&mut self, status: u8) {
    assert_eq!(self.public("status", status), STATUS_OK);
  }
}

/// Distinct deterministic bytes.
fn bytes<const N: usize>(seed: u8) -> [u8; N] {
  core::array::from_fn(|index| seed ^ index.to_le_bytes()[0].wrapping_mul(29))
}

/// Canonical coefficients below `modulus`.
fn coefficients<const N: usize>(seed: u32, modulus: u32) -> [u32; N] {
  core::array::from_fn(|index| {
    let index = u32::try_from(index).expect("polynomial index fits u32");
    seed
      .wrapping_mul(2_654_435_761)
      .wrapping_add(index.wrapping_mul(7919))
      .strict_rem(modulus)
  })
}

fn mlkem_coefficients<const N: usize>(seed: u32) -> [u16; N] {
  coefficients::<N>(seed, 3329).map(|value| u16::try_from(value).expect("ML-KEM coefficient fits u16"))
}

/// The byte range of `needle` in `haystack`.
fn find(haystack: &[u8], needle: &[u8]) -> Range<usize> {
  let start = haystack
    .windows(needle.len())
    .position(|window| window == needle)
    .expect("the encoding holds the key bytes");
  start..start.strict_add(needle.len())
}

/// A secret-dependent loop bound: Memcheck must report a conditional jump.
#[inline(never)]
fn canary_branch(marks: &mut Marks) {
  let mut secret = [5u8];
  marks.secret("byte", &mut secret);
  let mut sum = 0u8;
  for step in 0..black_box(secret)[0] {
    sum = black_box(sum ^ step);
  }
  black_box(sum);
}

/// A secret table index: Memcheck must report an undefined address.
#[inline(never)]
fn canary_address(marks: &mut Marks) {
  static TABLE: [u8; 256] = [0; 256];
  let mut secret = [5u8];
  marks.secret("byte", &mut secret);
  black_box(black_box(&TABLE)[usize::from(black_box(secret)[0])]);
}

/// A secret system-call argument: Memcheck must report an undefined buffer.
#[inline(never)]
fn canary_syscall(marks: &mut Marks) {
  let mut secret = [5u8; 16];
  marks.secret("bytes", &mut secret);
  let mut sink = std::fs::OpenOptions::new()
    .write(true)
    .open("/dev/null")
    .expect("open /dev/null");
  sink.write_all(&secret).expect("write /dev/null");
}

// Owner equality, MACs, keyed hashes, and verification.

fn owner_eq<const N: usize>(marks: &mut Marks, entry: unsafe extern "C" fn(*const u8, *const u8) -> u8) {
  let (mut left, mut right) = ([0x11u8; N], [0x11u8; N]);
  marks.secret("left", &mut left);
  marks.secret("right", &mut right);
  assert_eq!(
    marks.public("equal", root!(entry, left.as_ptr(), right.as_ptr())),
    STATUS_OK
  );
}

type VerifyEntry = unsafe extern "C" fn(*const u8, usize, *const u8, usize, *const u8) -> u8;

/// Verify one valid and one forged tag.
fn verify_tag<const N: usize>(marks: &mut Marks, entry: VerifyEntry, tag: [u8; N], key: &mut [u8]) {
  marks.secret("key", key);
  for (accept, mut tag) in [(true, tag), (false, [0u8; N])] {
    marks.secret("expected_tag", &mut tag);
    let status = root!(
      entry,
      key.as_ptr(),
      key.len(),
      MESSAGE.as_ptr(),
      MESSAGE.len(),
      tag.as_ptr()
    );
    assert_eq!(marks.public("verified", status) == STATUS_OK, accept);
  }
}

fn hmac_sha256_verify(marks: &mut Marks) {
  let mut key = bytes::<32>(0x0b);
  let tag = HmacSha256::mac(&key, MESSAGE).to_bytes();
  verify_tag(marks, operations::ct_entry_hmac_sha256_verify, tag, &mut key);
}

fn hmac_sha256_verify_truncated_64(marks: &mut Marks) {
  let mut key = bytes::<32>(0x0c);
  let tag: [u8; 8] = HmacSha256::mac(&key, MESSAGE).to_bytes()[..8]
    .try_into()
    .expect("eight tag bytes");
  verify_tag(
    marks,
    operations::ct_entry_hmac_sha256_verify_truncated_64,
    tag,
    &mut key,
  );
}

fn hmac_sha384_verify(marks: &mut Marks) {
  let mut key = bytes::<48>(0x0d);
  let tag = HmacSha384::mac(&key, MESSAGE).to_bytes();
  verify_tag(marks, operations::ct_entry_hmac_sha384_verify, tag, &mut key);
}

fn hmac_sha512_verify(marks: &mut Marks) {
  let mut key = bytes::<64>(0x0e);
  let tag = HmacSha512::mac(&key, MESSAGE).to_bytes();
  verify_tag(marks, operations::ct_entry_hmac_sha512_verify, tag, &mut key);
}

fn kmac256_verify(marks: &mut Marks) {
  let (mut key, customization) = (bytes::<32>(0x0f), *b"ct");
  let tag = Kmac256::mac_array::<32>(&key, &customization, MESSAGE);
  marks.secret("key", &mut key);
  for (accept, mut tag) in [(true, tag), (false, [0u8; 32])] {
    marks.secret("expected_tag", &mut tag);
    let status = root!(
      operations::ct_entry_kmac256_verify,
      key.as_ptr(),
      key.len(),
      customization.as_ptr(),
      customization.len(),
      MESSAGE.as_ptr(),
      MESSAGE.len(),
      tag.as_ptr(),
      tag.len(),
    );
    assert_eq!(marks.public("verified", status) == STATUS_OK, accept);
  }
}

fn blake3_verify_keyed(marks: &mut Marks) {
  let mut key = bytes::<32>(0x10);
  let tag = Blake3::keyed_digest(&key, MESSAGE).to_bytes();
  marks.secret("key", &mut key);
  for (accept, mut tag) in [(true, tag), (false, [0u8; 32])] {
    marks.secret("expected_tag", &mut tag);
    let status = root!(
      operations::ct_entry_blake3_verify_keyed,
      key.as_ptr(),
      MESSAGE.as_ptr(),
      MESSAGE.len(),
      tag.as_ptr()
    );
    assert_eq!(marks.public("verified", status) == STATUS_OK, accept);
  }
}

type KeyedEntry = unsafe extern "C" fn(*const u8, usize, *const u8, usize, *mut u8) -> u8;

fn blake2_keyed<const KEY: usize, const OUT: usize>(marks: &mut Marks, entry: KeyedEntry) {
  let (mut key, mut out) = (bytes::<KEY>(0x11), [0u8; OUT]);
  marks.secret("key", &mut key);
  marks.ok(root!(
    entry,
    key.as_ptr(),
    key.len(),
    MESSAGE.as_ptr(),
    MESSAGE.len(),
    out.as_mut_ptr()
  ));
}

type DigestEntry = unsafe extern "C" fn(*const u8, *const u8, usize, *mut u8) -> u8;

fn keyed_digest<const KEY: usize, const OUT: usize>(marks: &mut Marks, entry: DigestEntry) {
  let (mut key, mut out) = (bytes::<KEY>(0x12), [0u8; OUT]);
  marks.secret("key", &mut key);
  marks.ok(root!(
    entry,
    key.as_ptr(),
    MESSAGE.as_ptr(),
    MESSAGE.len(),
    out.as_mut_ptr()
  ));
}

fn chacha20_rng_fill(marks: &mut Marks) {
  let (mut seed, mut out) = (bytes::<32>(0x15), [0u8; 1000]);
  marks.secret("seed", &mut seed);
  marks.ok(root!(
    operations::ct_entry_chacha20_rng_fill,
    seed.as_ptr(),
    out.as_mut_ptr(),
    out.len()
  ));
}

// AEAD opening: an authentic record and a forged one.

type OpenEntry = unsafe extern "C" fn(*const u8, *const u8, *const u8, usize, *mut u8, usize, *const u8) -> u8;

fn open(marks: &mut Marks, entry: OpenEntry, key: &mut [u8], nonce: &[u8], sealed: &[u8], tag: [u8; 16]) {
  marks.secret("key", key);
  for (accept, mut tag) in [(true, tag), (false, [0u8; 16])] {
    let mut buffer = sealed.to_vec();
    marks.secret("expected_tag", &mut tag);
    let status = root!(
      entry,
      key.as_ptr(),
      nonce.as_ptr(),
      MESSAGE.as_ptr(),
      MESSAGE.len(),
      buffer.as_mut_ptr(),
      buffer.len(),
      tag.as_ptr()
    );
    assert_eq!(marks.public("verified", status) == STATUS_OK, accept);
  }
}

macro_rules! aead_open_case {
  ($name:ident, $entry:path, $cipher:ty, $key:ty, $nonce:ty, $key_len:literal, $nonce_len:literal) => {
    fn $name(marks: &mut Marks) {
      let (mut key, nonce) = (bytes::<$key_len>(0x20), bytes::<$nonce_len>(0x21));
      let mut sealed = *b"Memcheck opens this record plaintext";
      let tag = <$cipher>::new(&<$key>::from_bytes(key))
        .encrypt_in_place(&<$nonce>::from_bytes(nonce), MESSAGE, &mut sealed)
        .expect("seal the evidence record")
        .to_bytes();
      open(marks, $entry, &mut key, &nonce, &sealed, tag);
    }
  };
}

aead_open_case!(
  aes128gcm_open,
  operations::ct_entry_aes128gcm_open,
  Aes128Gcm,
  Aes128GcmKey,
  Nonce96,
  16,
  12
);
aead_open_case!(
  aes256gcm_open,
  operations::ct_entry_aes256gcm_open,
  Aes256Gcm,
  Aes256GcmKey,
  Nonce96,
  32,
  12
);
aead_open_case!(
  aes128gcmsiv_open,
  operations::ct_entry_aes128gcmsiv_open,
  Aes128GcmSiv,
  Aes128GcmSivKey,
  Nonce96,
  16,
  12
);
aead_open_case!(
  aes256gcmsiv_open,
  operations::ct_entry_aes256gcmsiv_open,
  Aes256GcmSiv,
  Aes256GcmSivKey,
  Nonce96,
  32,
  12
);
aead_open_case!(
  chacha20poly1305_open,
  operations::ct_entry_chacha20poly1305_open,
  ChaCha20Poly1305,
  ChaCha20Poly1305Key,
  Nonce96,
  32,
  12
);
aead_open_case!(
  xchacha20poly1305_open,
  operations::ct_entry_xchacha20poly1305_open,
  XChaCha20Poly1305,
  XChaCha20Poly1305Key,
  Nonce192,
  32,
  24
);
aead_open_case!(
  aegis256_open,
  operations::ct_entry_aegis256_open,
  Aegis256,
  Aegis256Key,
  Nonce256,
  32,
  32
);
aead_open_case!(
  ascon_aead128_open,
  operations::ct_entry_ascon_aead128_open,
  AsconAead128,
  AsconAead128Key,
  Nonce128,
  16,
  16
);

/// One AES-SIV message, sealed with its inputs.
struct AesSivSealed {
  key: [u8; 32],
  nonce: [u8; 16],
  aad: [u8; 32],
  sealed: [u8; 48],
  tag: [u8; 16],
}

fn aes_siv_sealed() -> AesSivSealed {
  let (key, nonce, aad, mut sealed) = (
    bytes::<32>(0x22),
    bytes::<16>(0x23),
    bytes::<32>(0x24),
    bytes::<48>(0x25),
  );
  let nonce_owner = AesSivCmac256Nonce::try_from(nonce.as_slice()).expect("a non-empty SIV nonce");
  let tag = AesSivCmac256::new(&AesSivCmac256Key::from_bytes(key))
    .seal_in_place(nonce_owner, &aad, &mut sealed)
    .to_bytes();
  AesSivSealed {
    key,
    nonce,
    aad,
    sealed,
    tag,
  }
}

fn aes_siv_cmac256_open(marks: &mut Marks) {
  let AesSivSealed {
    mut key,
    nonce,
    aad,
    sealed,
    tag,
  } = aes_siv_sealed();
  marks.secret("key", &mut key);
  for (accept, mut tag) in [(true, tag), (false, [0u8; 16])] {
    let mut buffer = sealed;
    marks.secret("expected_tag", &mut tag);
    let status = root!(
      operations::ct_entry_aes_siv_cmac256_open,
      key.as_ptr(),
      nonce.as_ptr(),
      nonce.len(),
      aad.as_ptr(),
      aad.len(),
      buffer.as_mut_ptr(),
      buffer.len(),
      tag.as_ptr()
    );
    assert_eq!(marks.public("verified", status) == STATUS_OK, accept);
  }
}

fn aes_siv_cmac256_open_portable(marks: &mut Marks) {
  let AesSivSealed {
    mut key,
    nonce,
    aad,
    sealed,
    tag,
  } = aes_siv_sealed();
  marks.secret("key", &mut key);
  for (accept, mut tag) in [(true, tag), (false, [0u8; 16])] {
    marks.secret("expected_tag", &mut tag);
    let status = root!(
      leaves::ct_entry_aes_siv_cmac256_open_portable,
      key.as_ptr(),
      nonce.as_ptr(),
      aad.as_ptr(),
      sealed.as_ptr(),
      tag.as_ptr()
    );
    black_box((accept, status));
  }
}

/// QUIC-LB with a 9-octet server ID and a 6-octet nonce. Encryption takes both as secret input.
fn quic_lb(marks: &mut Marks, entry: unsafe extern "C" fn(*const u8, usize, usize, *mut u8) -> u8, encrypt: bool) {
  let (mut key, mut block) = (bytes::<16>(0x26), bytes::<19>(0x27));
  marks.secret("key", &mut key);
  if encrypt {
    marks.secret("block", &mut block);
  }
  marks.ok(root!(entry, key.as_ptr(), 9, 6, block.as_mut_ptr()));
}

// Key derivation and password hashing.

type HkdfEntry = unsafe extern "C" fn(*const u8, usize, *const u8, usize, *const u8, usize, *mut u8, usize) -> u8;

fn hkdf_derive(marks: &mut Marks, entry: HkdfEntry) {
  let (salt, mut ikm, mut out) = (bytes::<16>(0x30), bytes::<32>(0x31), [0u8; 42]);
  marks.secret("input_key_material", &mut ikm);
  let status = root!(
    entry,
    salt.as_ptr(),
    salt.len(),
    ikm.as_ptr(),
    ikm.len(),
    MESSAGE.as_ptr(),
    MESSAGE.len(),
    out.as_mut_ptr(),
    out.len()
  );
  marks.ok(status);
}

/// The policy minimums of the PBKDF2 roots, so each case does the least accepted work.
const PBKDF2_SHA256_ITERATIONS: u32 = 600_000;
const PBKDF2_SHA512_ITERATIONS: u32 = 220_000;

type PasswordEntry = unsafe extern "C" fn(*const u8, usize, *const u8, usize, u32, *mut u8, usize) -> u8;
type PasswordVerifyEntry = unsafe extern "C" fn(*const u8, usize, *const u8, usize, u32, *const u8, usize) -> u8;

fn pbkdf2_derive(marks: &mut Marks, entry: PasswordEntry, iterations: u32) {
  let (mut password, salt, mut out) = (bytes::<24>(0x32), bytes::<16>(0x33), [0u8; 32]);
  marks.secret("password", &mut password);
  let status = root!(
    entry,
    password.as_ptr(),
    password.len(),
    salt.as_ptr(),
    salt.len(),
    iterations,
    out.as_mut_ptr(),
    out.len()
  );
  marks.ok(status);
}

fn pbkdf2_verify(marks: &mut Marks, derive: PasswordEntry, verify: PasswordVerifyEntry, iterations: u32) {
  let (mut password, salt, mut expected) = (bytes::<24>(0x34), bytes::<16>(0x35), [0u8; 32]);
  let derived = root!(
    derive,
    password.as_ptr(),
    password.len(),
    salt.as_ptr(),
    salt.len(),
    iterations,
    expected.as_mut_ptr(),
    expected.len()
  );
  assert_eq!(derived, STATUS_OK);
  marks.secret("password", &mut password);
  for (accept, mut expected) in [(true, expected), (false, [0u8; 32])] {
    marks.secret("expected_key", &mut expected);
    let status = root!(
      verify,
      password.as_ptr(),
      password.len(),
      salt.as_ptr(),
      salt.len(),
      iterations,
      expected.as_ptr(),
      expected.len()
    );
    assert_eq!(marks.public("verified", status) == STATUS_OK, accept);
  }
}

type Argon2Entry = unsafe extern "C" fn(*const u8, usize, *const u8, usize, u32, u32, *mut u8, usize) -> u8;
type Argon2VerifyEntry = unsafe extern "C" fn(*const u8, usize, *const u8, usize, u32, u32, *const u8, usize) -> u8;

/// Argon2i with 32 KiB and one pass, the DudeCT profile.
fn argon2i_hash(marks: &mut Marks) {
  let (mut password, salt, mut out) = (bytes::<24>(0x36), bytes::<16>(0x37), [0u8; 32]);
  marks.secret("password", &mut password);
  let entry: Argon2Entry = operations::ct_entry_argon2i_hash;
  let status = root!(
    entry,
    password.as_ptr(),
    password.len(),
    salt.as_ptr(),
    salt.len(),
    32,
    1,
    out.as_mut_ptr(),
    out.len()
  );
  marks.ok(status);
}

fn argon2i_verify(marks: &mut Marks) {
  let (mut password, salt, mut expected) = (bytes::<24>(0x38), bytes::<16>(0x39), [0u8; 32]);
  let derive: Argon2Entry = operations::ct_entry_argon2i_hash;
  let derived = root!(
    derive,
    password.as_ptr(),
    password.len(),
    salt.as_ptr(),
    salt.len(),
    32,
    1,
    expected.as_mut_ptr(),
    expected.len()
  );
  assert_eq!(derived, STATUS_OK);
  marks.secret("password", &mut password);
  let verify: Argon2VerifyEntry = operations::ct_entry_argon2i_verify;
  for (accept, mut expected) in [(true, expected), (false, [0u8; 32])] {
    marks.secret("expected_key", &mut expected);
    let status = root!(
      verify,
      password.as_ptr(),
      password.len(),
      salt.as_ptr(),
      salt.len(),
      32,
      1,
      expected.as_ptr(),
      expected.len()
    );
    assert_eq!(marks.public("verified", status) == STATUS_OK, accept);
  }
}

// Key exchange.

type PublicKeyEntry = unsafe extern "C" fn(*mut u8, *const u8) -> u8;
type AgreeEntry = unsafe extern "C" fn(*mut u8, *const u8, *const u8) -> u8;

fn public_key<const SCALAR: usize, const POINT: usize>(marks: &mut Marks, name: &'static str, entry: PublicKeyEntry) {
  let (mut scalar, mut point) = (bytes::<SCALAR>(0x42), [0u8; POINT]);
  marks.secret(name, &mut scalar);
  marks.ok(root!(entry, point.as_mut_ptr(), scalar.as_ptr()));
}

fn agree<const SCALAR: usize, const POINT: usize>(marks: &mut Marks, public_key: PublicKeyEntry, agree: AgreeEntry) {
  let (peer, mut point) = (bytes::<SCALAR>(0x43), [0u8; POINT]);
  assert_eq!(root!(public_key, point.as_mut_ptr(), peer.as_ptr()), STATUS_OK);
  let (mut scalar, mut shared) = (bytes::<SCALAR>(0x44), [0u8; SCALAR]);
  marks.secret("scalar", &mut scalar);
  marks.ok(root!(agree, shared.as_mut_ptr(), scalar.as_ptr(), point.as_ptr()));
}

// Key encapsulation. ML-KEM decapsulation keys hold the public encapsulation key and its hash;
// only the secret vector and the implicit-rejection seed are marked.

fn mark_mlkem(marks: &mut Marks, name: &'static str, key: &mut [u8], k: usize) {
  let tail = key.len().strict_sub(32);
  marks.secret(name, &mut key[..k.strict_mul(384)]);
  marks.secret(name, &mut key[tail..]);
}

macro_rules! kem_cases {
  ($module:ident, $profile:ty, $keygen:path, $encapsulate:path, $decapsulate:path, $mark:expr) => {
    mod $module {
      use super::*;

      pub(super) fn keys() -> (
        [u8; <$profile>::ENCAPSULATION_KEY_SIZE],
        [u8; <$profile>::DECAPSULATION_KEY_SIZE],
      ) {
        let (mut encapsulation, mut decapsulation) = (
          [0u8; <$profile>::ENCAPSULATION_KEY_SIZE],
          [0u8; <$profile>::DECAPSULATION_KEY_SIZE],
        );
        let random = bytes::<{ <$profile>::KEY_GENERATION_RANDOM_SIZE }>(0x50);
        let status = root!(
          $keygen,
          encapsulation.as_mut_ptr(),
          decapsulation.as_mut_ptr(),
          random.as_ptr()
        );
        assert_eq!(status, STATUS_OK);
        (encapsulation, decapsulation)
      }

      pub(super) fn keygen(marks: &mut Marks) {
        let (mut encapsulation, mut decapsulation) = (
          [0u8; <$profile>::ENCAPSULATION_KEY_SIZE],
          [0u8; <$profile>::DECAPSULATION_KEY_SIZE],
        );
        let mut random = bytes::<{ <$profile>::KEY_GENERATION_RANDOM_SIZE }>(0x51);
        marks.secret("random", &mut random);
        marks.ok(root!(
          $keygen,
          encapsulation.as_mut_ptr(),
          decapsulation.as_mut_ptr(),
          random.as_ptr()
        ));
      }

      pub(super) fn encapsulate(marks: &mut Marks) {
        let (encapsulation, _) = keys();
        let mut ciphertext = [0u8; <$profile>::CIPHERTEXT_SIZE];
        let mut shared = [0u8; <$profile>::SHARED_SECRET_SIZE];
        let mut random = bytes::<{ <$profile>::ENCAPSULATION_RANDOM_SIZE }>(0x52);
        marks.secret("random", &mut random);
        let status = root!(
          $encapsulate,
          ciphertext.as_mut_ptr(),
          shared.as_mut_ptr(),
          encapsulation.as_ptr(),
          random.as_ptr()
        );
        marks.ok(status);
      }

      pub(super) fn decapsulate(marks: &mut Marks) {
        let (encapsulation, mut decapsulation) = keys();
        let mut ciphertext = [0u8; <$profile>::CIPHERTEXT_SIZE];
        let mut shared = [0u8; <$profile>::SHARED_SECRET_SIZE];
        let random = bytes::<{ <$profile>::ENCAPSULATION_RANDOM_SIZE }>(0x53);
        let status = root!(
          $encapsulate,
          ciphertext.as_mut_ptr(),
          shared.as_mut_ptr(),
          encapsulation.as_ptr(),
          random.as_ptr()
        );
        assert_eq!(status, STATUS_OK);
        ($mark)(marks, "decapsulation_key", decapsulation.as_mut_slice());
        marks.ok(root!(
          $decapsulate,
          shared.as_mut_ptr(),
          decapsulation.as_ptr(),
          ciphertext.as_ptr()
        ));
      }
    }
  };
}

kem_cases!(
  mlkem512,
  MlKem512,
  operations::ct_entry_mlkem512_keygen,
  operations::ct_entry_mlkem512_encapsulate,
  operations::ct_entry_mlkem512_decapsulate,
  |marks: &mut Marks, name, key: &mut [u8]| mark_mlkem(marks, name, key, 2)
);
kem_cases!(
  mlkem768,
  MlKem768,
  operations::ct_entry_mlkem768_keygen,
  operations::ct_entry_mlkem768_encapsulate,
  operations::ct_entry_mlkem768_decapsulate,
  |marks: &mut Marks, name, key: &mut [u8]| mark_mlkem(marks, name, key, 3)
);
kem_cases!(
  mlkem1024,
  MlKem1024,
  operations::ct_entry_mlkem1024_keygen,
  operations::ct_entry_mlkem1024_encapsulate,
  operations::ct_entry_mlkem1024_decapsulate,
  |marks: &mut Marks, name, key: &mut [u8]| mark_mlkem(marks, name, key, 4)
);
kem_cases!(
  xwing,
  XWing,
  operations::ct_entry_xwing_keygen,
  operations::ct_entry_xwing_encapsulate,
  operations::ct_entry_xwing_decapsulate,
  |marks: &mut Marks, name, key: &mut [u8]| marks.secret(name, key)
);

macro_rules! mlkem_owner_cases {
  ($module:ident, $kem:ident, $owner:ty, $k:literal, $eq:path, $check:path) => {
    mod $module {
      use super::*;

      pub(super) fn owner_eq(marks: &mut Marks) {
        let (_, mut left) = $kem::keys();
        let mut right = left;
        mark_mlkem(marks, "left", &mut left, $k);
        mark_mlkem(marks, "right", &mut right, $k);
        assert_eq!(
          marks.public("equal", root!($eq, left.as_ptr(), right.as_ptr())),
          STATUS_OK
        );
      }

      pub(super) fn check_key_pair(marks: &mut Marks) {
        let (_, key) = $kem::keys();
        let mut der = [0u8; <$owner>::PKCS8_DER_LENGTH];
        <$owner>::try_from_slice(&key)
          .expect("generated decapsulation key")
          .to_pkcs8_der_into(&mut der);
        let range = find(&der, &key);
        mark_mlkem(marks, "decapsulation_key", &mut der[range], $k);
        marks.ok(root!($check, der.as_ptr()));
      }
    }
  };
}

mlkem_owner_cases!(
  mlkem512_owner,
  mlkem512,
  MlKem512DecapsulationKey,
  2,
  operations::ct_entry_owner_eq_1632,
  operations::ct_entry_mlkem512_check_key_pair
);
mlkem_owner_cases!(
  mlkem768_owner,
  mlkem768,
  MlKem768DecapsulationKey,
  3,
  operations::ct_entry_owner_eq_2400,
  operations::ct_entry_mlkem768_check_key_pair
);
mlkem_owner_cases!(
  mlkem1024_owner,
  mlkem1024,
  MlKem1024DecapsulationKey,
  4,
  operations::ct_entry_owner_eq_3168,
  operations::ct_entry_mlkem1024_check_key_pair
);

// HPKE: the recipient key comes from the matching key-pair root.

const HPKE_PLAINTEXT: [u8; 32] = *b"Memcheck seals this HPKE message";
type HpkeSealEntry = unsafe extern "C" fn(*mut u8, *mut u8, *const u8, *const u8, *const u8) -> u8;
type HpkeOpenEntry = unsafe extern "C" fn(*mut u8, *const u8, *const u8, *const u8) -> u8;

fn hpke_derive_keypair<const PUBLIC: usize>(marks: &mut Marks, entry: PublicKeyEntry) {
  let (mut ikm, mut public) = (bytes::<32>(0x60), [0u8; PUBLIC]);
  marks.secret("ikm", &mut ikm);
  marks.ok(root!(entry, public.as_mut_ptr(), ikm.as_ptr()));
}

fn x25519_keys() -> ([u8; 32], [u8; 32]) {
  let (private, mut public) = (bytes::<32>(0x61), [0u8; 32]);
  assert_eq!(
    root!(
      operations::ct_entry_x25519_public_key,
      public.as_mut_ptr(),
      private.as_ptr()
    ),
    STATUS_OK
  );
  (public, private)
}

fn hpke_seal<const PUBLIC: usize, const RANDOM: usize, const ENCAPSULATION: usize>(
  marks: &mut Marks,
  public: [u8; PUBLIC],
  seal: HpkeSealEntry,
) {
  let (mut random, mut plaintext) = (bytes::<RANDOM>(0x62), HPKE_PLAINTEXT);
  let (mut encapsulation, mut ciphertext) = ([0u8; ENCAPSULATION], [0u8; 48]);
  marks.secret("random", &mut random);
  marks.secret("plaintext", &mut plaintext);
  let status = root!(
    seal,
    encapsulation.as_mut_ptr(),
    ciphertext.as_mut_ptr(),
    public.as_ptr(),
    random.as_ptr(),
    plaintext.as_ptr()
  );
  marks.ok(status);
}

fn hpke_open<const PUBLIC: usize, const RANDOM: usize, const ENCAPSULATION: usize>(
  marks: &mut Marks,
  (public, mut private): ([u8; PUBLIC], [u8; 32]),
  seal: HpkeSealEntry,
  open: HpkeOpenEntry,
) {
  let random = bytes::<RANDOM>(0x63);
  let (mut encapsulation, mut ciphertext) = ([0u8; ENCAPSULATION], [0u8; 48]);
  let status = root!(
    seal,
    encapsulation.as_mut_ptr(),
    ciphertext.as_mut_ptr(),
    public.as_ptr(),
    random.as_ptr(),
    HPKE_PLAINTEXT.as_ptr()
  );
  assert_eq!(status, STATUS_OK);
  let mut plaintext = [0u8; 32];
  marks.secret("private_key", &mut private);
  marks.ok(root!(
    open,
    plaintext.as_mut_ptr(),
    private.as_ptr(),
    encapsulation.as_ptr(),
    ciphertext.as_ptr()
  ));
}

// Signatures.

type BlindedPublicKeyEntry = unsafe extern "C" fn(*mut u8, *const u8, *const u8) -> u8;
type BlindedSignEntry = unsafe extern "C" fn(*mut u8, *const u8, *const u8, *const u8, usize) -> u8;
type SignEntry = unsafe extern "C" fn(*mut u8, *const u8, *const u8, usize) -> u8;

fn sign<const SECRET: usize, const SIGNATURE: usize>(marks: &mut Marks, entry: SignEntry) {
  let (mut secret, mut signature) = (bytes::<SECRET>(0x70), [0u8; SIGNATURE]);
  marks.secret("secret_key", &mut secret);
  marks.ok(root!(
    entry,
    signature.as_mut_ptr(),
    secret.as_ptr(),
    MESSAGE.as_ptr(),
    MESSAGE.len()
  ));
}

fn ecdsa_public_key<const SCALAR: usize, const BLIND: usize, const POINT: usize>(
  marks: &mut Marks,
  entry: BlindedPublicKeyEntry,
) {
  let (mut secret, mut blind, mut public) = (bytes::<SCALAR>(0x71), bytes::<BLIND>(0x72), [0u8; POINT]);
  marks.secret("secret_key", &mut secret);
  marks.secret("coordinate_blinding", &mut blind);
  marks.ok(root!(entry, public.as_mut_ptr(), secret.as_ptr(), blind.as_ptr()));
}

fn ecdsa_sign<const SCALAR: usize, const BLIND: usize, const SIGNATURE: usize>(
  marks: &mut Marks,
  entry: BlindedSignEntry,
) {
  let (mut secret, mut blind, mut signature) = (bytes::<SCALAR>(0x73), bytes::<BLIND>(0x74), [0u8; SIGNATURE]);
  marks.secret("secret_key", &mut secret);
  marks.secret("coordinate_blinding", &mut blind);
  let status = root!(
    entry,
    signature.as_mut_ptr(),
    secret.as_ptr(),
    blind.as_ptr(),
    MESSAGE.as_ptr(),
    MESSAGE.len()
  );
  marks.ok(status);
}

/// SLH-DSA key-generation seeds: `SK.seed || SK.prf || PK.seed`. The first two are secret.
const SLHDSA_SEEDS: [u8; 48] = [0x77; 48];

fn slhdsa_keygen(marks: &mut Marks, entry: PublicKeyEntry) {
  let (mut seeds, mut public) = (SLHDSA_SEEDS, [0u8; 32]);
  marks.secret("secret_seeds", &mut seeds[..32]);
  marks.ok(root!(entry, public.as_mut_ptr(), seeds.as_ptr()));
}

/// An SLH-DSA secret key: `SK.seed || SK.prf || PK.seed || PK.root`.
fn slhdsa_secret_key() -> [u8; 64] {
  let mut public = [0u8; 32];
  let status = root!(
    operations::ct_entry_slhdsa_sha2_128s_keygen,
    public.as_mut_ptr(),
    SLHDSA_SEEDS.as_ptr()
  );
  assert_eq!(status, STATUS_OK);
  let mut secret = [0u8; 64];
  secret[..32].copy_from_slice(&SLHDSA_SEEDS[..32]);
  secret[32..].copy_from_slice(&public);
  secret
}

fn slhdsa_pkcs8_import_in(marks: &mut Marks) {
  let (_, key) = SlhDsaSha2_128s::generate_keypair(|out| {
    out.copy_from_slice(&SLHDSA_SEEDS);
    Ok(())
  })
  .expect("SLH-DSA key generation from fixed seeds");
  let mut der = [0u8; SlhDsaSha2_128sSecretKey::PKCS8_DER_LENGTH];
  key.to_pkcs8_der_into(&mut der);
  let start = find(&der, &slhdsa_secret_key()).start;
  let mut public = [0u8; 32];
  marks.secret("secret_seeds", &mut der[start..start.strict_add(32)]);
  let status = root!(
    operations::ct_entry_slhdsa_sha2_128s_pkcs8_import_in,
    public.as_mut_ptr(),
    der.as_ptr(),
    der.len()
  );
  marks.ok(status);
}

fn slhdsa_sign(marks: &mut Marks) {
  let mut secret = slhdsa_secret_key();
  let mut signature = vec![0u8; SlhDsaSha2_128s::SIGNATURE_LENGTH];
  marks.secret("secret_seeds", &mut secret[..32]);
  let status = root!(
    operations::ct_entry_slhdsa_sha2_128s_sign,
    signature.as_mut_ptr(),
    secret.as_ptr(),
    MESSAGE.as_ptr(),
    MESSAGE.len()
  );
  marks.ok(status);
}

fn slhdsa_sign_hedged(marks: &mut Marks) {
  let (mut secret, mut random) = (slhdsa_secret_key(), bytes::<16>(0x78));
  let mut signature = vec![0u8; SlhDsaSha2_128s::SIGNATURE_LENGTH];
  marks.secret("secret_seeds", &mut secret[..32]);
  marks.secret("random", &mut random);
  let status = root!(
    operations::ct_entry_slhdsa_sha2_128s_sign_hedged,
    signature.as_mut_ptr(),
    secret.as_ptr(),
    MESSAGE.as_ptr(),
    MESSAGE.len(),
    random.as_ptr()
  );
  marks.ok(status);
}

// RSA private operations. The key's private integers are marked in its PKCS #8 encoding, and the
// fixture import runs quietly: the import is setup, and its own validation root covers it.

/// The content range of the DER element at `at`, and the offset after it.
fn der_element(der: &[u8], at: usize) -> (Range<usize>, usize) {
  let first = der[at.strict_add(1)];
  let (len, start) = if first < 0x80 {
    (usize::from(first), at.strict_add(2))
  } else {
    let start = at.strict_add(2).strict_add(usize::from(first & 0x7f));
    let len = der[at.strict_add(2)..start]
      .iter()
      .fold(0usize, |len, &byte| (len << 8) | usize::from(byte));
    (len, start)
  };
  (start..start.strict_add(len), start.strict_add(len))
}

/// The content ranges of d, p, q, dP, dQ, and qInv in a PKCS #8 RSA private key.
fn rsa_private_ranges(der: &[u8]) -> Vec<Range<usize>> {
  let (outer, _) = der_element(der, 0);
  let (_, algorithm) = der_element(der, outer.start);
  let (_, octets) = der_element(der, algorithm);
  let (key, _) = der_element(der, octets);
  let (inner, _) = der_element(der, key.start);
  let mut ranges = Vec::new();
  let mut at = inner.start;
  for index in 0..9 {
    let (content, next) = der_element(der, at);
    if index >= 3 {
      ranges.push(content);
    }
    at = next;
  }
  ranges
}

struct RsaFixture {
  key: *mut RsaPrivateKey,
  public: RsaPrivateKey,
  factor: Vec<u8>,
  inverse: Vec<u8>,
}

impl Drop for RsaFixture {
  fn drop(&mut self) {
    root!(operations::ct_entry_rsa_fixture_key_release, self.key);
  }
}

fn rsa_fixture(marks: &mut Marks) -> RsaFixture {
  let mut der = super::dudect::rsa_pkcs8_der(0);
  let public = RsaPrivateKey::from_pkcs8_der_with_policy(&der, &RsaPublicKeyPolicy::modulus_2048_to_8192())
    .expect("bundled RSA fixture key");
  let (mut factor, mut inverse) = super::dudect::rsa_blinding_pair(&public);
  // The modulus fixes the byte length of each private integer, so its leading byte stays defined.
  for range in rsa_private_ranges(&der) {
    let leading = der[range.clone()]
      .iter()
      .position(|&byte| byte != 0)
      .expect("a nonzero private integer");
    marks.secret(
      "private_key",
      &mut der[range.start.strict_add(leading).strict_add(1)..range.end],
    );
  }
  marks.secret("blinding_pair", factor.as_mut_slice());
  marks.secret("blinding_pair", inverse.as_mut_slice());
  let key = quietly(|| root!(operations::ct_entry_rsa_fixture_key_import, der.as_ptr(), der.len()));
  assert!(!key.is_null(), "the marked RSA fixture imports");
  RsaFixture {
    key,
    public,
    factor,
    inverse,
  }
}

fn rsa_pkcs1v15_sign(marks: &mut Marks) {
  let rsa = rsa_fixture(marks);
  let mut signature = vec![0u8; rsa.public.signature_len()];
  marks.ok(root!(
    operations::ct_entry_rsa_pkcs1v15_sign_fixed_blinding,
    signature.as_mut_ptr(),
    signature.len(),
    rsa.key.cast_const(),
    MESSAGE.as_ptr(),
    MESSAGE.len(),
    rsa.factor.as_ptr(),
    rsa.factor.len(),
    rsa.inverse.as_ptr(),
    rsa.inverse.len()
  ));
}

fn rsa_pss_sign(marks: &mut Marks) {
  let rsa = rsa_fixture(marks);
  let mut signature = vec![0u8; rsa.public.signature_len()];
  let mut salt = bytes::<32>(0x80);
  marks.secret("salt", &mut salt);
  marks.ok(root!(
    operations::ct_entry_rsa_pss_sign_fixed_blinding,
    signature.as_mut_ptr(),
    signature.len(),
    rsa.key.cast_const(),
    MESSAGE.as_ptr(),
    MESSAGE.len(),
    salt.as_ptr(),
    salt.len(),
    rsa.factor.as_ptr(),
    rsa.factor.len(),
    rsa.inverse.as_ptr(),
    rsa.inverse.len()
  ));
}

fn rsa_oaep_decrypt(marks: &mut Marks) {
  let rsa = rsa_fixture(marks);
  let (label, seed) = (b"rscrypto-ct-oaep", bytes::<32>(0x81));
  let mut ciphertext = vec![0u8; rsa.public.signature_len()];
  rsa
    .public
    .public_key()
    .encrypt_oaep_with_random_fill(
      RsaOaepProfile::Sha256,
      label,
      &bytes::<32>(0x82),
      &mut ciphertext,
      |out| {
        if out.len() != seed.len() {
          return Err(RsaEncryptionError::InvalidLength);
        }
        out.copy_from_slice(&seed);
        Ok(())
      },
    )
    .expect("OAEP fixture encryption");
  let mut plaintext = vec![0u8; rsa.public.signature_len()];
  let len = root!(
    operations::ct_entry_rsa_oaep_decrypt_fixed_blinding,
    plaintext.as_mut_ptr(),
    plaintext.len(),
    rsa.key.cast_const(),
    label.as_ptr(),
    label.len(),
    ciphertext.as_ptr(),
    ciphertext.len(),
    rsa.factor.as_ptr(),
    rsa.factor.len(),
    rsa.inverse.as_ptr(),
    rsa.inverse.len()
  );
  assert_eq!(marks.public("length", len), 32);
}

fn rsa_pkcs1v15_decrypt(marks: &mut Marks) {
  let rsa = rsa_fixture(marks);
  let mut ciphertext = vec![0u8; rsa.public.signature_len()];
  rsa
    .public
    .public_key()
    .encrypt_pkcs1v15_with_random_fill(&bytes::<32>(0x83), &mut ciphertext, |out| {
      out.fill(0x5d);
      Ok(())
    })
    .expect("PKCS #1 v1.5 fixture encryption");
  let mut plaintext = vec![0u8; rsa.public.signature_len()];
  let len = root!(
    operations::ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding,
    plaintext.as_mut_ptr(),
    plaintext.len(),
    rsa.key.cast_const(),
    ciphertext.as_ptr(),
    ciphertext.len(),
    rsa.factor.as_ptr(),
    rsa.factor.len(),
    rsa.inverse.as_ptr(),
    rsa.inverse.len()
  );
  assert_eq!(marks.public("length", len), 32);
}

fn rsa_private_window_select(marks: &mut Marks) {
  let mut table: [u64; 128] = core::array::from_fn(|index| {
    u64::try_from(index)
      .expect("index fits u64")
      .wrapping_mul(0x9e37_79b9_7f4a_7c15)
  });
  let mut window = [5u8];
  marks.secret("table", &mut table);
  marks.secret("window", &mut window);
  black_box(black_box::<fn(_, _) -> _>(leaves::ct_entry_rsa_private_window_select)(
    &table, window[0],
  ));
}

fn rsa_private_component_validation_32(marks: &mut Marks) {
  let (mut component, upper_bound, mut other) = ([0x43u8; 32], [0xffu8; 32], [0xa5u8; 32]);
  marks.secret("component", &mut component);
  marks.secret("other", &mut other);
  let status = root!(
    leaves::ct_entry_rsa_private_component_validation_32,
    component.as_ptr(),
    upper_bound.as_ptr(),
    other.as_ptr()
  );
  black_box(status);
}

// ML-DSA secret kernels. Their digests stay secret; no case reads them.

type PolynomialEntry = unsafe extern "C" fn(*const [u32; 256]) -> u32;
type SeedEntry = unsafe extern "C" fn(*const [u8; 64]) -> u32;
const MLDSA_Q: u32 = 8_380_417;

fn mldsa_polynomial(marks: &mut Marks, entry: PolynomialEntry) {
  let mut input = coefficients::<256>(0x90, MLDSA_Q);
  marks.secret("coefficients", &mut input);
  black_box(root!(entry, &raw const input));
}

fn mldsa_seed(marks: &mut Marks, entry: SeedEntry) {
  let mut seed = bytes::<64>(0x91);
  marks.secret("seed", &mut seed);
  black_box(root!(entry, &raw const seed));
}

fn mldsa_product(marks: &mut Marks) {
  let (mut left, mut right) = (coefficients::<256>(0x92, MLDSA_Q), coefficients::<256>(0x93, MLDSA_Q));
  marks.secret("coefficients", &mut left);
  marks.secret("coefficients", &mut right);
  black_box(root!(mldsa::ct_entry_mldsa_product, &raw const left, &raw const right));
}

fn mldsa_accumulate(marks: &mut Marks) {
  let mut inputs = [0x94, 0x95, 0x96].map(|seed| coefficients::<256>(seed, MLDSA_Q));
  marks.secret("coefficients", &mut inputs);
  let [accumulator, left, right] = &inputs;
  black_box(root!(mldsa::ct_entry_mldsa_accumulate, accumulator, left, right));
}

fn mldsa_row_product(marks: &mut Marks) {
  let mut entries = [0x97, 0x98, 0x99, 0x9a, 0x9b].map(|seed| coefficients::<256>(seed, MLDSA_Q));
  let mut inputs = [0x9c, 0x9d, 0x9e, 0x9f, 0xa0].map(|seed| coefficients::<256>(seed, MLDSA_Q));
  marks.secret("coefficients", &mut entries);
  marks.secret("coefficients", &mut inputs);
  black_box(root!(
    mldsa::ct_entry_mldsa_row_product,
    &raw const entries,
    &raw const inputs
  ));
}

/// ML-DSA secret keys are `rho || K || tr || s1 || s2 || t0`; `rho` and `tr` are public.
macro_rules! mldsa_prepare_case {
  ($name:ident, $profile:ty, $entry:path) => {
    fn $name(marks: &mut Marks) {
      let (_, secret) = <$profile>::keypair_from_seed(&[0x42; 32]).expect("ML-DSA key from a fixed seed");
      let mut encoded = *secret.expose_secret().as_bytes();
      marks.secret("secret_key", &mut encoded[32..64]);
      marks.secret("secret_key", &mut encoded[128..]);
      marks.ok(root!($entry, &raw const encoded));
    }
  };
}

mldsa_prepare_case!(mldsa_prepare44, MlDsa44, mldsa::ct_entry_mldsa_prepare44);
mldsa_prepare_case!(mldsa_prepare65, MlDsa65, mldsa::ct_entry_mldsa_prepare65);
mldsa_prepare_case!(mldsa_prepare87, MlDsa87, mldsa::ct_entry_mldsa_prepare87);

// ML-KEM secret kernels.

fn mlkem_polynomial(marks: &mut Marks, entry: unsafe extern "C" fn(*const u16) -> u16) {
  let mut poly = mlkem_coefficients::<256>(0xb0);
  marks.secret("coefficients", &mut poly);
  black_box(root!(entry, poly.as_ptr()));
}

fn mlkem_compress_decompress(marks: &mut Marks) {
  let mut values = mlkem_coefficients::<4>(0xb1);
  marks.secret("coefficients", &mut values);
  black_box(root!(leaves::ct_entry_mlkem_diag_compress_decompress, values.as_ptr()));
}

type MultiplyEntry = unsafe extern "C" fn(*const u16, *const u16, *const u16) -> u16;

fn mlkem_multiply<const N: usize>(marks: &mut Marks, entry: MultiplyEntry) {
  let (mut a, mut b) = (mlkem_coefficients::<N>(0xb2), mlkem_coefficients::<N>(0xb3));
  let mut accumulator = mlkem_coefficients::<256>(0xb4);
  marks.secret("coefficients", &mut a);
  marks.secret("coefficients", &mut b);
  marks.secret("coefficients", &mut accumulator);
  black_box(root!(entry, a.as_ptr(), b.as_ptr(), accumulator.as_ptr()));
}

type Case = (&'static str, fn(&mut Marks));

const CASES: &[Case] = &[
  ("memcheck_canary_branch", canary_branch),
  ("memcheck_canary_address", canary_address),
  ("memcheck_canary_syscall", canary_syscall),
  ("ct_entry_owner_eq_16", |marks| {
    owner_eq::<16>(marks, operations::ct_entry_owner_eq_16)
  }),
  ("ct_entry_owner_eq_28", |marks| {
    owner_eq::<28>(marks, operations::ct_entry_owner_eq_28)
  }),
  ("ct_entry_owner_eq_32", |marks| {
    owner_eq::<32>(marks, operations::ct_entry_owner_eq_32)
  }),
  ("ct_entry_owner_eq_48", |marks| {
    owner_eq::<48>(marks, operations::ct_entry_owner_eq_48)
  }),
  ("ct_entry_owner_eq_64", |marks| {
    owner_eq::<64>(marks, operations::ct_entry_owner_eq_64)
  }),
  ("ct_entry_owner_eq_1632", mlkem512_owner::owner_eq),
  ("ct_entry_owner_eq_2400", mlkem768_owner::owner_eq),
  ("ct_entry_owner_eq_3168", mlkem1024_owner::owner_eq),
  ("ct_entry_hmac_sha256_verify", hmac_sha256_verify),
  (
    "ct_entry_hmac_sha256_verify_truncated_64",
    hmac_sha256_verify_truncated_64,
  ),
  ("ct_entry_hmac_sha384_verify", hmac_sha384_verify),
  ("ct_entry_hmac_sha512_verify", hmac_sha512_verify),
  ("ct_entry_kmac256_verify", kmac256_verify),
  ("ct_entry_blake3_verify_keyed", blake3_verify_keyed),
  ("ct_entry_blake2b256_keyed_digest", |marks| {
    blake2_keyed::<32, 32>(marks, operations::ct_entry_blake2b256_keyed_digest);
  }),
  ("ct_entry_blake2b512_keyed_digest", |marks| {
    blake2_keyed::<64, 64>(marks, operations::ct_entry_blake2b512_keyed_digest);
  }),
  ("ct_entry_blake2s128_keyed_digest", |marks| {
    blake2_keyed::<16, 16>(marks, operations::ct_entry_blake2s128_keyed_digest);
  }),
  ("ct_entry_blake2s256_keyed_digest", |marks| {
    blake2_keyed::<32, 32>(marks, operations::ct_entry_blake2s256_keyed_digest);
  }),
  ("ct_entry_blake3_keyed_digest", |marks| {
    keyed_digest::<32, 32>(marks, operations::ct_entry_blake3_keyed_digest)
  }),
  ("ct_entry_poly1305_authenticate", |marks| {
    keyed_digest::<32, 16>(marks, operations::ct_entry_poly1305_authenticate);
  }),
  ("ct_entry_siphash_hash", |marks| {
    keyed_digest::<16, 16>(marks, operations::ct_entry_siphash_hash)
  }),
  ("ct_entry_chacha20_rng_fill", chacha20_rng_fill),
  ("ct_entry_aes128gcm_open", aes128gcm_open),
  ("ct_entry_aes256gcm_open", aes256gcm_open),
  ("ct_entry_aes128gcmsiv_open", aes128gcmsiv_open),
  ("ct_entry_aes256gcmsiv_open", aes256gcmsiv_open),
  ("ct_entry_aes_siv_cmac256_open", aes_siv_cmac256_open),
  ("ct_entry_aes_siv_cmac256_open_portable", aes_siv_cmac256_open_portable),
  ("ct_entry_chacha20poly1305_open", chacha20poly1305_open),
  ("ct_entry_xchacha20poly1305_open", xchacha20poly1305_open),
  ("ct_entry_aegis256_open", aegis256_open),
  ("ct_entry_ascon_aead128_open", ascon_aead128_open),
  ("ct_entry_quic_lb_encrypt", |marks| {
    quic_lb(marks, operations::ct_entry_quic_lb_encrypt, true)
  }),
  ("ct_entry_quic_lb_decrypt", |marks| {
    quic_lb(marks, operations::ct_entry_quic_lb_decrypt, false)
  }),
  ("ct_entry_hkdf_sha256_derive", |marks| {
    hkdf_derive(marks, operations::ct_entry_hkdf_sha256_derive)
  }),
  ("ct_entry_hkdf_sha384_derive", |marks| {
    hkdf_derive(marks, operations::ct_entry_hkdf_sha384_derive)
  }),
  ("ct_entry_pbkdf2_sha256_derive", |marks| {
    pbkdf2_derive(
      marks,
      operations::ct_entry_pbkdf2_sha256_derive,
      PBKDF2_SHA256_ITERATIONS,
    )
  }),
  ("ct_entry_pbkdf2_sha512_derive", |marks| {
    pbkdf2_derive(
      marks,
      operations::ct_entry_pbkdf2_sha512_derive,
      PBKDF2_SHA512_ITERATIONS,
    )
  }),
  ("ct_entry_pbkdf2_sha256_verify", |marks| {
    pbkdf2_verify(
      marks,
      operations::ct_entry_pbkdf2_sha256_derive,
      operations::ct_entry_pbkdf2_sha256_verify,
      PBKDF2_SHA256_ITERATIONS,
    );
  }),
  ("ct_entry_pbkdf2_sha256_verify_full", |marks| {
    pbkdf2_verify(
      marks,
      operations::ct_entry_pbkdf2_sha256_derive,
      operations::ct_entry_pbkdf2_sha256_verify_full,
      PBKDF2_SHA256_ITERATIONS,
    );
  }),
  ("ct_entry_pbkdf2_sha512_verify", |marks| {
    pbkdf2_verify(
      marks,
      operations::ct_entry_pbkdf2_sha512_derive,
      operations::ct_entry_pbkdf2_sha512_verify,
      PBKDF2_SHA512_ITERATIONS,
    );
  }),
  ("ct_entry_argon2i_hash", argon2i_hash),
  ("ct_entry_argon2i_verify", argon2i_verify),
  ("ct_entry_x25519", |marks| {
    let (point, _) = x25519_keys();
    let (mut scalar, mut shared) = (bytes::<32>(0x40), [0u8; 32]);
    marks.secret("scalar", &mut scalar);
    marks.ok(root!(
      operations::ct_entry_x25519,
      shared.as_mut_ptr(),
      scalar.as_ptr(),
      point.as_ptr()
    ));
  }),
  ("ct_entry_x25519_public_key", |marks| {
    public_key::<32, 32>(marks, "scalar", operations::ct_entry_x25519_public_key)
  }),
  ("ct_entry_p256_ecdh_public_key", |marks| {
    public_key::<32, 65>(marks, "scalar", operations::ct_entry_p256_ecdh_public_key)
  }),
  ("ct_entry_p256_ecdh_agree", |marks| {
    agree::<32, 65>(
      marks,
      operations::ct_entry_p256_ecdh_public_key,
      operations::ct_entry_p256_ecdh_agree,
    );
  }),
  ("ct_entry_p384_ecdh_public_key", |marks| {
    public_key::<48, 97>(marks, "scalar", operations::ct_entry_p384_ecdh_public_key)
  }),
  ("ct_entry_p384_ecdh_agree", |marks| {
    agree::<48, 97>(
      marks,
      operations::ct_entry_p384_ecdh_public_key,
      operations::ct_entry_p384_ecdh_agree,
    );
  }),
  ("ct_entry_mlkem512_keygen", mlkem512::keygen),
  ("ct_entry_mlkem512_encapsulate", mlkem512::encapsulate),
  ("ct_entry_mlkem512_decapsulate", mlkem512::decapsulate),
  ("ct_entry_mlkem512_check_key_pair", mlkem512_owner::check_key_pair),
  ("ct_entry_mlkem768_keygen", mlkem768::keygen),
  ("ct_entry_mlkem768_encapsulate", mlkem768::encapsulate),
  ("ct_entry_mlkem768_decapsulate", mlkem768::decapsulate),
  ("ct_entry_mlkem768_check_key_pair", mlkem768_owner::check_key_pair),
  ("ct_entry_mlkem1024_keygen", mlkem1024::keygen),
  ("ct_entry_mlkem1024_encapsulate", mlkem1024::encapsulate),
  ("ct_entry_mlkem1024_decapsulate", mlkem1024::decapsulate),
  ("ct_entry_mlkem1024_check_key_pair", mlkem1024_owner::check_key_pair),
  ("ct_entry_xwing_keygen", xwing::keygen),
  ("ct_entry_xwing_encapsulate", xwing::encapsulate),
  ("ct_entry_xwing_decapsulate", xwing::decapsulate),
  ("ct_entry_hpke_x25519_derive_keypair", |marks| {
    hpke_derive_keypair::<32>(marks, operations::ct_entry_hpke_x25519_derive_keypair);
  }),
  ("ct_entry_hpke_x25519_seal", |marks| {
    hpke_seal::<32, 32, 32>(marks, x25519_keys().0, operations::ct_entry_hpke_x25519_seal);
  }),
  ("ct_entry_hpke_x25519_open", |marks| {
    let keys = x25519_keys();
    hpke_open::<32, 32, 32>(
      marks,
      keys,
      operations::ct_entry_hpke_x25519_seal,
      operations::ct_entry_hpke_x25519_open,
    );
  }),
  ("ct_entry_hpke_xwing_derive_keypair", |marks| {
    hpke_derive_keypair::<{ XWing::ENCAPSULATION_KEY_SIZE }>(marks, operations::ct_entry_hpke_xwing_derive_keypair);
  }),
  ("ct_entry_hpke_xwing_seal", |marks| {
    hpke_seal::<{ XWing::ENCAPSULATION_KEY_SIZE }, { XWing::ENCAPSULATION_RANDOM_SIZE }, { XWing::CIPHERTEXT_SIZE }>(
      marks,
      xwing::keys().0,
      operations::ct_entry_hpke_xwing_seal,
    );
  }),
  ("ct_entry_hpke_xwing_open", |marks| {
    hpke_open::<{ XWing::ENCAPSULATION_KEY_SIZE }, { XWing::ENCAPSULATION_RANDOM_SIZE }, { XWing::CIPHERTEXT_SIZE }>(
      marks,
      xwing::keys(),
      operations::ct_entry_hpke_xwing_seal,
      operations::ct_entry_hpke_xwing_open,
    );
  }),
  ("ct_entry_ed25519_sign", |marks| {
    sign::<32, 64>(marks, operations::ct_entry_ed25519_sign)
  }),
  ("ct_entry_ecdsa_p256_public_key", |marks| {
    ecdsa_public_key::<32, 64, 65>(marks, operations::ct_entry_ecdsa_p256_public_key);
  }),
  ("ct_entry_ecdsa_p256_sign", |marks| {
    ecdsa_sign::<32, 64, 64>(marks, operations::ct_entry_ecdsa_p256_sign)
  }),
  ("ct_entry_ecdsa_p256_default_public_key", |marks| {
    public_key::<32, 65>(marks, "secret_key", operations::ct_entry_ecdsa_p256_default_public_key);
  }),
  ("ct_entry_ecdsa_p256_default_sign", |marks| {
    sign::<32, 64>(marks, operations::ct_entry_ecdsa_p256_default_sign)
  }),
  ("ct_entry_ecdsa_p384_public_key", |marks| {
    ecdsa_public_key::<48, 96, 97>(marks, operations::ct_entry_ecdsa_p384_public_key);
  }),
  ("ct_entry_ecdsa_p384_sign", |marks| {
    ecdsa_sign::<48, 96, 96>(marks, operations::ct_entry_ecdsa_p384_sign)
  }),
  ("ct_entry_ecdsa_p384_default_public_key", |marks| {
    public_key::<48, 97>(marks, "secret_key", operations::ct_entry_ecdsa_p384_default_public_key);
  }),
  ("ct_entry_ecdsa_p384_default_sign", |marks| {
    sign::<48, 96>(marks, operations::ct_entry_ecdsa_p384_default_sign)
  }),
  ("ct_entry_slhdsa_sha2_128s_keygen", |marks| {
    slhdsa_keygen(marks, operations::ct_entry_slhdsa_sha2_128s_keygen)
  }),
  ("ct_entry_slhdsa_sha2_128s_keygen_in", |marks| {
    slhdsa_keygen(marks, operations::ct_entry_slhdsa_sha2_128s_keygen_in);
  }),
  ("ct_entry_slhdsa_sha2_128s_pkcs8_import_in", slhdsa_pkcs8_import_in),
  ("ct_entry_slhdsa_sha2_128s_sign", slhdsa_sign),
  ("ct_entry_slhdsa_sha2_128s_sign_hedged", slhdsa_sign_hedged),
  ("ct_entry_rsa_pkcs1v15_sign_fixed_blinding", rsa_pkcs1v15_sign),
  ("ct_entry_rsa_pss_sign_fixed_blinding", rsa_pss_sign),
  ("ct_entry_rsa_oaep_decrypt_fixed_blinding", rsa_oaep_decrypt),
  ("ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding", rsa_pkcs1v15_decrypt),
  ("ct_entry_rsa_private_window_select", rsa_private_window_select),
  (
    "ct_entry_rsa_private_component_validation_32",
    rsa_private_component_validation_32,
  ),
  ("ct_entry_mldsa_ntt", |marks| {
    mldsa_polynomial(marks, mldsa::ct_entry_mldsa_ntt)
  }),
  ("ct_entry_mldsa_montgomery", |marks| {
    mldsa_polynomial(marks, mldsa::ct_entry_mldsa_montgomery)
  }),
  ("ct_entry_mldsa_inverse_ntt", |marks| {
    mldsa_polynomial(marks, mldsa::ct_entry_mldsa_inverse_ntt)
  }),
  ("ct_entry_mldsa_inverse_ntt_portable", |marks| {
    mldsa_polynomial(marks, mldsa::ct_entry_mldsa_inverse_ntt_portable);
  }),
  ("ct_entry_mldsa_norm", |marks| {
    mldsa_polynomial(marks, mldsa::ct_entry_mldsa_norm)
  }),
  ("ct_entry_mldsa_rounding44", |marks| {
    mldsa_polynomial(marks, mldsa::ct_entry_mldsa_rounding44)
  }),
  ("ct_entry_mldsa_rounding65", |marks| {
    mldsa_polynomial(marks, mldsa::ct_entry_mldsa_rounding65)
  }),
  ("ct_entry_mldsa_product", mldsa_product),
  ("ct_entry_mldsa_accumulate", mldsa_accumulate),
  ("ct_entry_mldsa_row_product", mldsa_row_product),
  ("ct_entry_mldsa_noise_eta2", |marks| {
    mldsa_seed(marks, mldsa::ct_entry_mldsa_noise_eta2)
  }),
  ("ct_entry_mldsa_noise_eta4", |marks| {
    mldsa_seed(marks, mldsa::ct_entry_mldsa_noise_eta4)
  }),
  ("ct_entry_mldsa_challenge44", |marks| {
    mldsa_seed(marks, mldsa::ct_entry_mldsa_challenge44)
  }),
  ("ct_entry_mldsa_challenge65", |marks| {
    mldsa_seed(marks, mldsa::ct_entry_mldsa_challenge65)
  }),
  ("ct_entry_mldsa_challenge87", |marks| {
    mldsa_seed(marks, mldsa::ct_entry_mldsa_challenge87)
  }),
  ("ct_entry_mldsa_mask17", |marks| {
    mldsa_seed(marks, mldsa::ct_entry_mldsa_mask17)
  }),
  ("ct_entry_mldsa_mask19", |marks| {
    mldsa_seed(marks, mldsa::ct_entry_mldsa_mask19)
  }),
  ("ct_entry_mldsa_prepare44", mldsa_prepare44),
  ("ct_entry_mldsa_prepare65", mldsa_prepare65),
  ("ct_entry_mldsa_prepare87", mldsa_prepare87),
  ("ct_entry_mlkem_diag_ntt", |marks| {
    mlkem_polynomial(marks, leaves::ct_entry_mlkem_diag_ntt)
  }),
  ("ct_entry_mlkem_diag_inverse_ntt", |marks| {
    mlkem_polynomial(marks, leaves::ct_entry_mlkem_diag_inverse_ntt)
  }),
  ("ct_entry_mlkem_diag_to_product_domain", |marks| {
    mlkem_polynomial(marks, leaves::ct_entry_mlkem_diag_to_product_domain);
  }),
  ("ct_entry_mlkem_diag_from_product_domain", |marks| {
    mlkem_polynomial(marks, leaves::ct_entry_mlkem_diag_from_product_domain);
  }),
  ("ct_entry_mlkem_diag_multiply_ntts_add_assign", |marks| {
    mlkem_multiply::<256>(marks, leaves::ct_entry_mlkem_diag_multiply_ntts_add_assign);
  }),
  ("ct_entry_mlkem_diag_multiply_ntts_accumulate_k3", |marks| {
    mlkem_multiply::<768>(marks, leaves::ct_entry_mlkem_diag_multiply_ntts_accumulate_k3);
  }),
  ("ct_entry_mlkem_diag_multiply_ntts_accumulate_k4", |marks| {
    mlkem_multiply::<1024>(marks, leaves::ct_entry_mlkem_diag_multiply_ntts_accumulate_k4);
  }),
  ("ct_entry_mlkem_diag_compress_decompress", mlkem_compress_decompress),
];

/// Run the root that `RSCRYPTO_CT_MEMCHECK_ROOT` names and print its record. Outside Valgrind,
/// print only the capabilities, which the runner compares with those that Valgrind reports.
#[test]
#[ignore = "Run through the CT campaign under Valgrind Memcheck"]
fn run() {
  let caps: Vec<&str> = rscrypto::platform::caps().feature_names().collect();
  if request(RUNNING_ON_VALGRIND, 0, 0) == 0 {
    writeln!(
      std::io::stdout().lock(),
      "RSCRYPTO_CT_MEMCHECK={{\"valgrind\":false,\"caps\":{caps:?}}}"
    )
    .expect("write the Memcheck record");
    return;
  }
  let root = std::env::var("RSCRYPTO_CT_MEMCHECK_ROOT").expect("RSCRYPTO_CT_MEMCHECK_ROOT");
  let (_, case) = CASES
    .iter()
    .find(|(name, _)| *name == root)
    .expect("known Memcheck root");
  let mut marks = Marks::default();
  case(&mut marks);
  writeln!(
    std::io::stdout().lock(),
    "RSCRYPTO_CT_MEMCHECK={{\"valgrind\":true,\"caps\":{caps:?},\"root\":{root:?},\"secret\":{:?},\"public\":{:?}}}",
    marks.secret,
    marks.public
  )
  .expect("write the Memcheck record");
}
