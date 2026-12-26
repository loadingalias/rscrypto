use core::iter;

use rscrypto::RsaSignatureProfile::{Pkcs1v15, Pss};
use rscrypto_fuzz::{Der, FuzzInput, pkcs1v15_encode, pss_encode, rsa_key, rsa_profile, some_or_return, with_sha2};

/// Sign an encoded message with up to three changes: inside the encoding, after it, and in the signature. The oracle
/// judges the signature under each profile.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [key, scheme, salt_len, claimed_salt_len, inside, after, signed] = some_or_return!(input.bytes());
  let mut der = Der::new(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let (message, noise) = some_or_return!(input.split_rest());

  let key = rsa_key(key);
  let (hash, is_pss, is_typed) = (usize::from(scheme / 2 % 3), scheme % 2 == 0, scheme / 6 % 2 == 0);
  let salt: Vec<u8> = noise
    .iter()
    .copied()
    .chain(iter::repeat(0))
    .take(usize::from(salt_len))
    .collect();
  let encoded = with_sha2!(hash, D => if is_pss {
    pss_encode::<D>(key.bits(), message, &salt, |block| mutation.change(inside, noise, block))
  } else {
    let tail = &noise[..noise.len().min(usize::from(inside))];
    Some(pkcs1v15_encode::<D>(key.modulus_len(), message, &mut der, tail))
  });
  let mut encoded = some_or_return!(encoded);
  mutation.change(after, noise, &mut encoded);
  let unchanged = some_or_return!(key.raw_private(&encoded));
  let mut signature = unchanged.clone();
  key.change(&mutation, signed, noise, &mut signature);

  // The largest length is a claim that no key can hold.
  let claimed = if claimed_salt_len == u8::MAX {
    usize::MAX
  } else {
    usize::from(claimed_salt_len)
  };
  let is_genuine = signature == unchanged
    && key.encode(hash, is_pss.then_some(&salt), message) == Some(encoded)
    && (!is_pss || claimed == salt.len());
  // The public half of a private key has more precomputed numbers than an imported public key.
  let ours = key
    .ours
    .as_ref()
    .filter(|_| !is_typed)
    .map_or(&key.public, |private| private.public_key());
  let mut scratch = ours.public_scratch();
  let mut accepted = 0u8;
  for hash in 0..3 {
    for salt_len in [None, Some(claimed)] {
      let verdict = key.verify(hash, salt_len, message, &signature);
      let results = match rsa_profile(hash, salt_len) {
        profile if !is_typed => [
          ours.verify_signature(profile, message, &signature),
          ours.verify_signature_with_scratch(profile, message, &signature, &mut scratch),
        ],
        Pkcs1v15(profile) => [
          ours.verify_pkcs1v15(profile, message, &signature),
          ours.verify_pkcs1v15_with_scratch(profile, message, &signature, &mut scratch),
        ],
        Pss { profile, salt_len } if salt_len == profile.digest_len() => [
          ours.verify_pss(profile, message, &signature),
          ours.verify_pss_with_scratch(profile, message, &signature, &mut scratch),
        ],
        Pss { profile, salt_len } => [
          ours.verify_pss_with_salt_len(profile, salt_len, message, &signature),
          ours.verify_pss_with_salt_len_and_scratch(profile, salt_len, message, &signature, &mut scratch),
        ],
      };
      assert_eq!(
        results.map(|result| result.is_ok()),
        [verdict; 2],
        "hash {hash}, salt length {salt_len:?}"
      );
      accepted = accepted.strict_add(u8::from(verdict));
    }
  }
  assert_eq!(
    accepted,
    u8::from(is_genuine),
    "only a genuine signature is valid, for one profile"
  );
}
