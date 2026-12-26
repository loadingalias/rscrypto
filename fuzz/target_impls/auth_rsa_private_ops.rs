use core::convert::Infallible;

use rsa::{
  Oaep, Pkcs1v15Encrypt,
  sha2::{Digest as _, Sha256},
};
use rscrypto::{
  RsaBlindingPair, RsaEncryptionError, RsaOaepProfile, RsaPrivateKey, RsaPrivateOpError, RsaSignatureProfile,
  auth::rsa::expert::RsaPkcs1v15Decrypt as _,
};
use rscrypto_fuzz::{BitMutation, FuzzInput, RsaKeyPair, oaep_encode, rsa_key, rsa_profile, some_or_return, with_sha2};

/// The oracle computes each signature and each message. Entropy, blinding, and ciphertexts come from the input.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [key, operation, salt_len, form, fail_at, paired, padded, encoded, sealed] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let (message, noise) = some_or_return!(input.split_rest());

  let key = rsa_key(key);
  let ours = some_or_return!(&key.ours);
  let factor = key.raw_public(&Random::new(noise, NEVER).bytes(key.modulus_len()));
  // Only one number is the inverse of a factor.
  let genuine = [key.inverse(&factor), factor];
  let mut pair = genuine.clone();
  key.change(&mutation, paired / 2, noise, &mut pair[usize::from(paired % 2)]);
  let case = Case {
    key,
    ours,
    hash: usize::from(operation / 4 % 3),
    form: form % 4,
    message,
    noise,
    fail_at: u32::from(fail_at % 8),
    has_wrong_pair: form % 4 >= 2 && pair != genuine,
    pair,
    mutation,
    changes: [padded, encoded, sealed],
  };
  match operation % 4 {
    0 => case.sign(Some(usize::from(salt_len))),
    1 => case.sign(None),
    2 => case.decrypt(true),
    _ => case.decrypt(false),
  }
}

struct Case<'a> {
  key: &'static RsaKeyPair,
  ours: &'static RsaPrivateKey,
  hash: usize,
  /// Selects one of four functions with the same result. The last two take the blinding pair.
  form: u8,
  message: &'a [u8],
  noise: &'a [u8],
  fail_at: u32,
  has_wrong_pair: bool,
  pair: [Vec<u8>; 2],
  mutation: BitMutation,
  /// Selects a change before the padding or the mask, a change after it, and a change of the ciphertext.
  changes: [u8; 3],
}

impl Case<'_> {
  /// Each source of blinding gives the signature of the oracle.
  fn sign(&self, salt_len: Option<usize>) {
    let (key, message) = (self.ours, self.message);
    // The salt is the first draw.
    let salt = salt_len.map(|len| Random::new(self.noise, NEVER).bytes(len));
    let expected = self.key.encode(self.hash, salt.as_deref(), message);
    let expected = expected.and_then(|encoded| self.key.raw_private(&encoded));
    let profile = rsa_profile(self.hash, salt_len);
    let salt = salt.unwrap_or_default();
    let pair = RsaBlindingPair::new(&self.pair[1], &self.pair[0]);
    let mut scratch = key.private_scratch();
    let mut workspace = key.signing_workspace();
    let len = self.key.modulus_len();
    self.check(len, expected.ok_or(RsaPrivateOpError::MessageTooLong), |out, random| {
      let fill = |out: &mut [u8]| random.fill(out);
      let result = match (self.form, profile) {
        (0, _) => key.sign_signature_with_random_fill_and_scratch(profile, message, out, &mut scratch, fill),
        (1, _) => {
          let fill_salt = |out: &mut [u8]| {
            out.copy_from_slice(&salt);
            Ok::<_, Infallible>(())
          };
          // The second signature squares the blinding pair of the first one.
          key.sign_signature_with_random_fill_and_workspace(profile, message, out, &mut workspace, fill_salt, fill)
        }
        (2, RsaSignatureProfile::Pss { profile, .. }) => {
          key.sign_pss_with_salt_and_blinding_factor(profile, message, &salt, pair, out)
        }
        (_, RsaSignatureProfile::Pss { profile, .. }) => {
          key.sign_pss_with_salt_and_blinding_factor_and_scratch(profile, message, &salt, pair, out, &mut scratch)
        }
        (2, RsaSignatureProfile::Pkcs1v15(profile)) => {
          key.sign_pkcs1v15_with_blinding_factor(profile, message, pair, out)
        }
        (_, RsaSignatureProfile::Pkcs1v15(profile)) => {
          key.sign_pkcs1v15_with_blinding_factor_and_scratch(profile, message, pair, out, &mut scratch)
        }
      };
      result.map(|()| len)
    });
  }

  /// The oracle opens each ciphertext of rscrypto, and judges a hostile one.
  fn decrypt(&self, is_oaep: bool) {
    let (key, len, label) = (self.key, self.key.modulus_len(), self.noise);
    let profile = [RsaOaepProfile::Sha256, RsaOaepProfile::Sha384, RsaOaepProfile::Sha512][self.hash];
    let overhead = if is_oaep {
      profile.digest_len().strict_mul(2).strict_add(2)
    } else {
      11
    };
    let longest = len.strict_sub(overhead);
    let open = |ciphertext: &[u8]| {
      if is_oaep {
        let message = with_sha2!(self.hash, D => key.oracle.decrypt(Oaep::<D>::new_with_label(label), ciphertext)).ok();
        // The oracle ignores the first byte of the encoded message, which must be zero (RFC 8017 section 7.1.2).
        message.filter(|_| {
          key
            .raw_private(ciphertext)
            .is_some_and(|encoded| encoded.starts_with(&[0]))
        })
      } else {
        // Both implementations reject a wrong padding with the same synthetic message.
        key.oracle.decrypt(Pkcs1v15Encrypt, ciphertext).ok()
      }
    };

    let public = self.ours.public_key();
    let mut random = Random::new(self.noise, self.fail_at);
    let fill = |out: &mut [u8]| random.fill(out);
    let mut out = vec![0xa5; len];
    let result = if is_oaep {
      public.encrypt_oaep_with_random_fill(profile, label, self.message, &mut out, fill)
    } else {
      public.encrypt_pkcs1v15_with_random_fill(self.message, &mut out, fill)
    };
    let expected = if random.has_failed {
      Err(RsaEncryptionError::EntropyUnavailable)
    } else if self.message.len() > longest {
      Err(RsaEncryptionError::MessageTooLong)
    } else {
      Ok(())
    };
    assert_eq!(result, expected, "encryption");
    match result {
      Ok(()) => assert_eq!(open(&out).as_deref(), Some(self.message), "a message of rscrypto"),
      Err(_) => assert_eq!(out, vec![0; len], "an error left bytes in the output"),
    }

    let [padded, encoded, sealed] = self.changes;
    let change = |kind, bytes: &mut [u8]| self.mutation.change(kind, self.noise, bytes);
    let mut random = Random::new(self.noise, NEVER);
    let mut representative = if is_oaep {
      let message = &self.message[..self.message.len().min(longest)];
      let seed = random.bytes(profile.digest_len());
      let encoded =
        with_sha2!(self.hash, D => oaep_encode::<D>(len, label, message, &seed, |block| change(padded, block)));
      encoded.expect("the message has a permitted length")
    } else {
      // The longest messages leave less than eight bytes for the padding.
      let message = &self.message[..self.message.len().min(len.strict_sub(3))];
      let mut padding = random.bytes(len.strict_sub(3).strict_sub(message.len()));
      padding.iter_mut().for_each(|byte| *byte = (*byte).max(1));
      let mut encoded = [&[0, 2][..], &padding, &[0], message].concat();
      change(padded, &mut encoded);
      encoded
    };
    change(encoded, &mut representative);
    let mut ciphertext = key.raw_public(&representative);
    key.change(&self.mutation, sealed, self.noise, &mut ciphertext);

    let expected = if ciphertext.len() != len {
      Err(RsaPrivateOpError::InvalidLength)
    } else if ciphertext[..] >= *public.modulus() {
      Err(RsaPrivateOpError::RepresentativeOutOfRange)
    } else {
      open(&ciphertext).ok_or(RsaPrivateOpError::DecryptionFailed)
    };
    let (key, ciphertext) = (self.ours, &ciphertext);
    let pair = RsaBlindingPair::new(&self.pair[1], &self.pair[0]);
    let mut scratch = key.private_scratch();
    self.check(longest, expected, |out, _| match (is_oaep, self.form) {
      (true, form) => {
        let len = match form {
          0 => key.decrypt_oaep(profile, label, ciphertext, out),
          1 => key.decrypt_oaep_with_scratch(profile, label, ciphertext, out, &mut scratch),
          2 => key.decrypt_oaep_with_blinding_factor(profile, label, ciphertext, pair, out),
          _ => key.decrypt_oaep_with_blinding_factor_and_scratch(profile, label, ciphertext, pair, out, &mut scratch),
        }?;
        // The rest of the output has no promise.
        out[len..].fill(0);
        Ok(len)
      }
      (false, 0) => key.decrypt_pkcs1v15(ciphertext, out),
      (false, 1) => key.decrypt_pkcs1v15_with_scratch(ciphertext, out, &mut scratch),
      (false, 2) => key.decrypt_pkcs1v15_with_blinding_factor(ciphertext, pair, out),
      (false, _) => key.decrypt_pkcs1v15_with_blinding_factor_and_scratch(ciphertext, pair, out, &mut scratch),
    });
  }

  /// Run one operation with an output that is too short, and two times with one of `len` bytes. The first of these can
  /// lose its entropy. The output holds the expected bytes and zeros.
  fn check(
    &self,
    len: usize,
    expected: Result<Vec<u8>, RsaPrivateOpError>,
    mut operation: impl FnMut(&mut [u8], &mut Random<'_>) -> Result<usize, RsaPrivateOpError>,
  ) {
    let mut out = vec![0xa5; len.strict_sub(1)];
    let error = operation(&mut out, &mut Random::new(self.noise, NEVER)).expect_err("the output is too short");
    if expected != Err(RsaPrivateOpError::MessageTooLong) {
      assert_eq!(error, RsaPrivateOpError::InvalidLength);
    }
    assert!(out.iter().all(|byte| *byte == 0), "an error left bytes in the output");

    for fail_at in [self.fail_at, NEVER] {
      let mut random = Random::new(self.noise, fail_at);
      let mut out = vec![0xa5; len];
      let result = operation(&mut out, &mut random).map_err(|error| match error {
        // The length, the range, or the product of a pair can be wrong.
        RsaPrivateOpError::InvalidLength | RsaPrivateOpError::RepresentativeOutOfRange if self.has_wrong_pair => {
          RsaPrivateOpError::InvalidBlindingFactor
        }
        error => error,
      });
      let expected = match &expected {
        _ if random.has_failed => Err(RsaPrivateOpError::EntropyUnavailable),
        Err(RsaPrivateOpError::MessageTooLong) => Err(RsaPrivateOpError::MessageTooLong),
        _ if self.has_wrong_pair => Err(RsaPrivateOpError::InvalidBlindingFactor),
        expected => expected.clone(),
      };
      assert_eq!(result, expected.as_ref().map(Vec::len).map_err(|error| *error));
      let mut bytes = expected.unwrap_or_default();
      bytes.resize(len, 0);
      assert_eq!(out, bytes);
    }
  }
}

const NEVER: u32 = u32::MAX;

/// Entropy from the input. One draw fails.
struct Random<'a> {
  seed: &'a [u8],
  draw: u32,
  fail_at: u32,
  has_failed: bool,
}

impl<'a> Random<'a> {
  fn new(seed: &'a [u8], fail_at: u32) -> Self {
    Self {
      seed,
      draw: 0,
      fail_at,
      has_failed: false,
    }
  }

  fn fill(&mut self, out: &mut [u8]) -> Result<(), RsaEncryptionError> {
    for (block, bytes) in (0u8..).zip(out.chunks_mut(32)) {
      let stream = Sha256::new()
        .chain_update(self.draw.to_be_bytes())
        .chain_update([block])
        .chain_update(self.seed)
        .finalize();
      bytes.copy_from_slice(&stream[..bytes.len()]);
    }
    let fails = self.draw == self.fail_at;
    self.has_failed |= fails;
    self.draw = self.draw.strict_add(1);
    if fails {
      Err(RsaEncryptionError::EntropyUnavailable)
    } else {
      Ok(())
    }
  }

  fn bytes(&mut self, len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    self.fill(&mut bytes).expect("this draw does not fail");
    bytes
  }
}
