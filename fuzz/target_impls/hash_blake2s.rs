use blake2::{
  Blake2sMac,
  digest::{
    FixedOutput as _, Update as _,
    consts::{U16, U32},
  },
};
use rscrypto::{Blake2s128, Blake2s256, Blake2sKey, Blake2sParams, Digest as _};
use rscrypto_fuzz::{FuzzInput, assert_stream, pad_salt_to, some_or_return};

include!("common/blake2.rs");

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let key_len = some_or_return!(input.byte());
  let salt: [u8; 8] = some_or_return!(input.bytes());
  let personal: [u8; 8] = some_or_return!(input.bytes());
  let message = input.rest();

  // A key has 1 to 32 bytes. The message without a key is the other half of the test.
  let key = pad_salt_to::<33>(message, key_len);
  let key = Blake2sKey::new(&key[..usize::from(key_len % 34)]);
  assert_eq!(key.is_ok(), !matches!(key_len % 34, 0 | 33));
  let key = key.ok();
  let params = Blake2sParams::new().salt(salt).personal(personal);
  let params = match key {
    Some(key) => params.key(key),
    None => params,
  };

  macro_rules! oracle {
    ($size:ty) => {
      |[salt, personal]: [&[u8]; 2]| {
        let mut oracle = Blake2sMac::<$size>::new_with_salt_and_personal(key.map(Blake2sKey::as_bytes), salt, personal)
          .expect("the lengths are valid");
        oracle.update(message);
        oracle.finalize_fixed().to_vec()
      }
    };
  }
  let case = (key, message, &cuts);
  let oracle_128 = oracle!(U16);
  let oracle_256 = oracle!(U32);
  check_digest!(
    Blake2s128,
    build_128,
    hash_128,
    case,
    (&params, [&salt, &personal]),
    oracle_128
  );
  check_digest!(
    Blake2s256,
    build_256,
    hash_256,
    case,
    (&params, [&salt, &personal]),
    oracle_256
  );
}
