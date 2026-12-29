//! Small Argon2id cases exercise the portable matrix under Miri. RustCrypto argon2 0.6.0 supplied the v1.3 tags.

#![cfg(feature = "argon2")]

use rscrypto::{Argon2Params, Argon2id};

#[test]
fn argon2id_minimal_p1_no_ub() {
  let params = Argon2Params::new(8, 1, 1).expect("minimal params are valid");

  let mut out = [0u8; 4];
  Argon2id::derive(&params, b"pw", b"abcdefgh", &mut out).expect("Argon2id hash must succeed");

  assert_eq!(out, [0xa1, 0xba, 0x7c, 0x81]);
}

/// Two lanes exercise the raw matrix views even when the fill runs sequentially.
#[test]
fn argon2id_minimal_p2_no_ub() {
  let params = Argon2Params::new(16, 1, 2).expect("p=2 params are valid");

  let mut out = [0u8; 4];
  Argon2id::derive(&params, b"pw", b"abcdefgh", &mut out).expect("p=2 hash must succeed");

  assert_eq!(out, [0x9e, 0xe5, 0x74, 0x4d]);
}

#[test]
fn argon2id_minimal_verify_no_ub() {
  let params = Argon2Params::new(8, 1, 1).expect("minimal params are valid");

  let mut hash = [0u8; 4];
  Argon2id::derive(&params, b"correct", b"saltsalt", &mut hash)
    .expect("Argon2id Miri verification fixture must derive");

  assert_eq!(hash, [0x05, 0xad, 0x56, 0xc3]);
  Argon2id::verify(&params, b"correct", b"saltsalt", &hash).expect("fresh Argon2id Miri hash must verify");
  Argon2id::verify(&params, b"wrong", b"saltsalt", &hash)
    .expect_err("Argon2id Miri verification must reject the wrong password");
}
