use blake2::{
  Blake2bMac,
  digest::{
    FixedOutput as _, Update as _,
    consts::{U1, U20, U32, U48, U64},
  },
};
use rscrypto::{Blake2Error, Blake2b, Blake2b256, Blake2b512, Blake2bKey, Blake2bParams, Digest as _};
use rscrypto_fuzz::{FuzzInput, assert_stream, pad_salt_to, some_or_return};

include!("common/blake2.rs");

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let [key_len, output_len, chunk_len] = some_or_return!(input.bytes());
  let salt: [u8; 16] = some_or_return!(input.bytes());
  let personal: [u8; 16] = some_or_return!(input.bytes());
  let message = input.rest();

  // A key has 1 to 64 bytes. The message without a key is the other half of the test.
  let key = pad_salt_to::<65>(message, key_len);
  let key = Blake2bKey::new(&key[..usize::from(key_len % 66)]);
  assert_eq!(key.is_ok(), !matches!(key_len % 66, 0 | 65));
  let key = key.ok();
  let params = Blake2bParams::new().salt(salt).personal(personal);
  let params = match key {
    Some(key) => params.key(key),
    None => params,
  };

  macro_rules! oracle {
    ($size:ty) => {
      |[salt, personal]: [&[u8]; 2]| {
        let mut oracle = Blake2bMac::<$size>::new_with_salt_and_personal(key.map(Blake2bKey::as_bytes), salt, personal)
          .expect("the lengths are valid");
        oracle.update(message);
        oracle.finalize_fixed().to_vec()
      }
    };
  }
  let case = (key, message, &cuts);
  let oracle_256 = oracle!(U32);
  let oracle_512 = oracle!(U64);
  check_digest!(
    Blake2b256,
    build_256,
    hash_256,
    case,
    (&params, [&salt, &personal]),
    oracle_256
  );
  check_digest!(
    Blake2b512,
    build_512,
    hash_512,
    case,
    (&params, [&salt, &personal]),
    oracle_512
  );

  // The oracle has one type for each output length.
  let none: [&[u8]; 2] = [&[], &[]];
  let all: [&[u8]; 2] = [&salt, &personal];
  let (output_len, expected) = match output_len % 7 {
    0 => (0, None),
    1 => (1, Some([none, all].map(oracle!(U1)))),
    2 => (20, Some([none, all].map(oracle!(U20)))),
    3 => (32, Some([none, all].map(oracle!(U32)))),
    4 => (48, Some([none, all].map(oracle!(U48)))),
    5 => (64, Some([none, all].map(oracle!(U64)))),
    _ => (65, None),
  };
  let mut outputs = [(); 2].map(|()| vec![0xa5; output_len]);
  let results = [
    match key {
      Some(key) => Blake2b::keyed_digest_into(key, message, &mut outputs[0]),
      None => Blake2b::digest_into(message, &mut outputs[0]),
    },
    params.hash_into(message, &mut outputs[1]),
  ];
  let hashers = [
    match key {
      Some(key) => Blake2b::new_keyed(output_len, key),
      None => Blake2b::new(output_len),
    },
    params.build(output_len),
  ];
  match expected {
    Some(expected) => {
      assert_eq!(results, [Ok(()); 2]);
      assert_eq!(outputs, expected);
      for (hasher, expected) in hashers.into_iter().zip(expected) {
        let mut hasher = hasher.expect("the output length is valid");
        for _ in 0..2 {
          cuts.parts(message).iter().for_each(|part| hasher.update(part));
          let mut output = vec![0xa5; output_len];
          assert_eq!(hasher.finalize_into(&mut output), Ok(()));
          assert_eq!(output, expected);
          let mut wrong = vec![0xa5; output_len.strict_add(1)];
          assert_eq!(hasher.finalize_into(&mut wrong), Err(Blake2Error::OutputLengthMismatch));
          hasher.reset();
        }
      }
    }
    None => {
      assert_eq!(results, [Err(Blake2Error::InvalidOutputLength); 2]);
      for hasher in hashers {
        assert_eq!(hasher.err(), Some(Blake2Error::InvalidOutputLength));
      }
    }
  }

  // A batch hashes messages of one length together.
  let messages: Vec<&[u8]> = message.chunks(usize::from(chunk_len).strict_add(1)).take(9).collect();
  let mut digests = vec![[0xa5; 32]; messages.len()];
  assert_eq!(Blake2b256::digest_batch(&messages, &mut digests), Ok(()));
  assert!(
    messages
      .iter()
      .zip(&digests)
      .all(|(message, digest)| Blake2b256::digest(message) == *digest)
  );
  let mut digests = vec![[0xa5; 64]; messages.len()];
  assert_eq!(Blake2b512::digest_batch(&messages, &mut digests), Ok(()));
  assert!(
    messages
      .iter()
      .zip(&digests)
      .all(|(message, digest)| Blake2b512::digest(message) == *digest)
  );
  digests.push([0xa5; 64]);
  assert_eq!(
    Blake2b512::digest_batch(&messages, &mut digests),
    Err(Blake2Error::OutputLengthMismatch)
  );
}
