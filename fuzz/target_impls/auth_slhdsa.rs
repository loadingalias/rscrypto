extern crate alloc;

use alloc::alloc::Global;
use std::sync::OnceLock;

use rscrypto::*;
use rscrypto_fuzz::{BitMutation, Der, FuzzInput, some_or_return};
use sha2::Digest as _;
use slh_dsa::{ParameterSet, Signature, SigningKey, VerifyingKey};
use tiny_keccak::Hasher as _;

/// What the signature of each process covers.
const MESSAGE: &[u8] = b"rscrypto SLH-DSA";
const CONTEXT: &[u8] = b"fuzz";

struct Case<'a> {
  oid: [u8; 9],
  part: u8,
  kind: u8,
  encoding: u8,
  form: u8,
  /// One input in 64 makes a signature and imports a private key, because the small sets need seconds for that.
  is_costly: bool,
  der: Der,
  mutation: BitMutation,
  random: [u8; 32],
  message: &'a [u8],
  noise: &'a [u8],
}

/// The oracle judges a signature and the encodings of the keys after one change each, for all profiles.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [profile, part, kind, encoding, form, cost] = some_or_return!(input.bytes());
  let der = Der::new(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let random = some_or_return!(input.bytes());
  let (message, noise) = some_or_return!(input.split_rest());
  let profile = profile % 24;
  // The identifiers 2.16.840.1.101.3.4.3.20 to .31, and .35 to .46 with a prehash (RFC 9909).
  let arc = if profile < 12 {
    profile.strict_add(20)
  } else {
    profile.strict_add(23)
  };
  let oid = [0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, arc];
  let is_costly = cost % 64 == 0;
  let case = Case {
    oid,
    part,
    kind,
    encoding,
    form,
    is_costly,
    der,
    mutation,
    random,
    message,
    noise,
  };
  match profile {
    0 => profile!(
      case,
      Sha2_128s,
      SlhDsaSha2_128s,
      SlhDsaSha2_128sPublicKey,
      SlhDsaSha2_128sSecretKey,
      None
    ),
    1 => profile!(
      case,
      Sha2_128f,
      SlhDsaSha2_128f,
      SlhDsaSha2_128fPublicKey,
      SlhDsaSha2_128fSecretKey,
      None
    ),
    2 => profile!(
      case,
      Sha2_192s,
      SlhDsaSha2_192s,
      SlhDsaSha2_192sPublicKey,
      SlhDsaSha2_192sSecretKey,
      None
    ),
    3 => profile!(
      case,
      Sha2_192f,
      SlhDsaSha2_192f,
      SlhDsaSha2_192fPublicKey,
      SlhDsaSha2_192fSecretKey,
      None
    ),
    4 => profile!(
      case,
      Sha2_256s,
      SlhDsaSha2_256s,
      SlhDsaSha2_256sPublicKey,
      SlhDsaSha2_256sSecretKey,
      None
    ),
    5 => profile!(
      case,
      Sha2_256f,
      SlhDsaSha2_256f,
      SlhDsaSha2_256fPublicKey,
      SlhDsaSha2_256fSecretKey,
      None
    ),
    6 => profile!(
      case,
      Shake128s,
      SlhDsaShake128s,
      SlhDsaShake128sPublicKey,
      SlhDsaShake128sSecretKey,
      None
    ),
    7 => profile!(
      case,
      Shake128f,
      SlhDsaShake128f,
      SlhDsaShake128fPublicKey,
      SlhDsaShake128fSecretKey,
      None
    ),
    8 => profile!(
      case,
      Shake192s,
      SlhDsaShake192s,
      SlhDsaShake192sPublicKey,
      SlhDsaShake192sSecretKey,
      None
    ),
    9 => profile!(
      case,
      Shake192f,
      SlhDsaShake192f,
      SlhDsaShake192fPublicKey,
      SlhDsaShake192fSecretKey,
      None
    ),
    10 => profile!(
      case,
      Shake256s,
      SlhDsaShake256s,
      SlhDsaShake256sPublicKey,
      SlhDsaShake256sSecretKey,
      None
    ),
    11 => profile!(
      case,
      Shake256f,
      SlhDsaShake256f,
      SlhDsaShake256fPublicKey,
      SlhDsaShake256fSecretKey,
      None
    ),
    12 => profile!(
      case,
      Sha2_128s,
      HashSlhDsaSha2_128sWithSha256,
      HashSlhDsaSha2_128sWithSha256PublicKey,
      HashSlhDsaSha2_128sWithSha256SecretKey,
      Some(sha256)
    ),
    13 => profile!(
      case,
      Sha2_128f,
      HashSlhDsaSha2_128fWithSha256,
      HashSlhDsaSha2_128fWithSha256PublicKey,
      HashSlhDsaSha2_128fWithSha256SecretKey,
      Some(sha256)
    ),
    14 => profile!(
      case,
      Sha2_192s,
      HashSlhDsaSha2_192sWithSha512,
      HashSlhDsaSha2_192sWithSha512PublicKey,
      HashSlhDsaSha2_192sWithSha512SecretKey,
      Some(sha512)
    ),
    15 => profile!(
      case,
      Sha2_192f,
      HashSlhDsaSha2_192fWithSha512,
      HashSlhDsaSha2_192fWithSha512PublicKey,
      HashSlhDsaSha2_192fWithSha512SecretKey,
      Some(sha512)
    ),
    16 => profile!(
      case,
      Sha2_256s,
      HashSlhDsaSha2_256sWithSha512,
      HashSlhDsaSha2_256sWithSha512PublicKey,
      HashSlhDsaSha2_256sWithSha512SecretKey,
      Some(sha512)
    ),
    17 => profile!(
      case,
      Sha2_256f,
      HashSlhDsaSha2_256fWithSha512,
      HashSlhDsaSha2_256fWithSha512PublicKey,
      HashSlhDsaSha2_256fWithSha512SecretKey,
      Some(sha512)
    ),
    18 => profile!(
      case,
      Shake128s,
      HashSlhDsaShake128sWithShake128,
      HashSlhDsaShake128sWithShake128PublicKey,
      HashSlhDsaShake128sWithShake128SecretKey,
      Some(shake128)
    ),
    19 => profile!(
      case,
      Shake128f,
      HashSlhDsaShake128fWithShake128,
      HashSlhDsaShake128fWithShake128PublicKey,
      HashSlhDsaShake128fWithShake128SecretKey,
      Some(shake128)
    ),
    20 => profile!(
      case,
      Shake192s,
      HashSlhDsaShake192sWithShake256,
      HashSlhDsaShake192sWithShake256PublicKey,
      HashSlhDsaShake192sWithShake256SecretKey,
      Some(shake256)
    ),
    21 => profile!(
      case,
      Shake192f,
      HashSlhDsaShake192fWithShake256,
      HashSlhDsaShake192fWithShake256PublicKey,
      HashSlhDsaShake192fWithShake256SecretKey,
      Some(shake256)
    ),
    22 => profile!(
      case,
      Shake256s,
      HashSlhDsaShake256sWithShake256,
      HashSlhDsaShake256sWithShake256PublicKey,
      HashSlhDsaShake256sWithShake256SecretKey,
      Some(shake256)
    ),
    _ => profile!(
      case,
      Shake256f,
      HashSlhDsaShake256fWithShake256,
      HashSlhDsaShake256fWithShake256PublicKey,
      HashSlhDsaShake256fWithShake256SecretKey,
      Some(shake256)
    ),
  }
}

macro_rules! profile {
  ($case:expr, $Set:ident, $Profile:ident, $Public:ident, $Secret:ident, $prehash:expr) => {{
    let Case {
      oid,
      part,
      kind,
      encoding,
      form,
      is_costly,
      mut der,
      mutation,
      random,
      message,
      noise,
    } = $case;
    static KEY: OnceLock<($Secret, Vec<u8>)> = OnceLock::new();
    let (secret, signature) = KEY.get_or_init(|| {
      let fill = |seeds: &mut [u8]| {
        seeds.iter_mut().zip(1..).for_each(|(byte, index)| *byte = index);
        Ok(())
      };
      let (_, secret) = $Profile::generate_keypair(fill).expect("the source does not fail");
      let mut signature = vec![0; $Profile::SIGNATURE_LENGTH];
      let output = signature.first_chunk_mut().expect("the buffer has the full length");
      secret
        .sign_deterministic(MESSAGE, CONTEXT, output)
        .expect("the context is short");
      (secret, signature)
    });
    let key = secret.public_key().as_bytes();

    let mut parts = [key.to_vec(), MESSAGE.to_vec(), CONTEXT.to_vec(), signature.clone()];
    mutation.change_any(kind, noise, &mut parts[usize::from(part % 4)]);
    let [public, signed, context, signature] = &parts;
    let ours = $Public::try_from_slice(public).ok();
    assert_eq!(ours.is_some(), public.len() == $Public::LENGTH);
    if let Some(ours) = ours {
      let verdict = |context| verifies::<slh_dsa::$Set>(public, formatted($prehash, context, signed), signature);
      assert_eq!(
        ours.verify_with_context(signed, context, signature).is_ok(),
        verdict(context)
      );
      assert_eq!(ours.verify(signed, signature).is_ok(), verdict(&[]));
    }

    let parameters = if form % 4 == 1 {
      der.element(0x05, &[])
    } else {
      Vec::new()
    };
    let algorithm = der.algorithm(&oid, &parameters);
    let mut spki = der.spki(&algorithm, public);
    mutation.change_any(encoding, noise, &mut spki);
    for der in [&spki[..], noise] {
      let ours = $Public::from_spki_der(der).ok();
      let oracle = read_public_key(&oid, der).filter(|key| key.len() == $Public::LENGTH);
      assert_eq!(ours.as_ref().map(|key| &key.as_bytes()[..]), oracle, "SPKI {der:02x?}");
      assert!(
        ours.is_none_or(|key| key.to_spki_der() == der),
        "SPKI has one form for each key"
      );
    }

    if is_costly {
      let oracle = secret.expose_secret();
      let mut ours = vec![0xa5; $Profile::SIGNATURE_LENGTH];
      let output = ours.first_chunk_mut().expect("the buffer has the full length");
      let random_fails = form % 8 == 7;
      let fill = |out: &mut [u8]| {
        out.copy_from_slice(&random[..out.len()]);
        if random_fails {
          Err(SlhDsaError::RandomGenerationFailed)
        } else {
          Ok(())
        }
      };
      let formatted = formatted($prehash, noise, message);
      let error = match formatted {
        None => Some(SlhDsaError::ContextTooLong),
        Some(_) => random_fails.then_some(SlhDsaError::RandomGenerationFailed),
      };
      assert_eq!(secret.sign_with(message, noise, fill, output).err(), error);
      let expected = formatted.filter(|_| !random_fails);
      let expected = expected.map(|message| signature_of::<slh_dsa::$Set>(oracle.as_bytes(), &message, &random));
      assert_eq!(
        ours,
        expected.unwrap_or_else(|| vec![0; $Profile::SIGNATURE_LENGTH]),
        "signature"
      );
      let is_valid = error.is_none() && noise.is_empty();
      assert_eq!(secret.public_key().verify(message, &ours).is_ok(), is_valid);

      let mut bytes = oracle.as_bytes().to_vec();
      mutation.change_any(kind, noise, &mut bytes);
      let encoded = |key: &$Secret| key.expose_secret().as_bytes().to_vec();
      let oracle = is_consistent::<slh_dsa::$Set>(&bytes).then(|| bytes.clone());
      assert_eq!(
        $Secret::try_from_slice(&bytes).ok().as_ref().map(encoded),
        oracle,
        "private key {bytes:02x?}"
      );
      let boxed = $Secret::try_from_slice_in(&bytes, Global).ok();
      assert_eq!(boxed.as_deref().map(encoded), oracle, "private key in one allocation");

      let mut public = key.to_vec();
      mutation.change(part, noise, &mut public);
      let mut pkcs8 = der.pkcs8(&algorithm, &bytes, (form & 16 != 0).then_some(&public));
      mutation.change_any(encoding, noise, &mut pkcs8);
      let oracle = read_private_key(&oid, &pkcs8, |key, public| key[key.len() / 2..] == *public)
        .filter(|key| is_consistent::<slh_dsa::$Set>(key));
      let ours = $Secret::from_pkcs8_der(&pkcs8).ok();
      assert_eq!(ours.as_ref().map(encoded).as_deref(), oracle, "PKCS #8 {pkcs8:02x?}");
      let boxed = $Secret::from_pkcs8_der_in(&pkcs8, Global).ok();
      assert_eq!(
        boxed.as_deref().map(encoded).as_deref(),
        oracle,
        "PKCS #8 in one allocation"
      );
      let mut exported = [0; $Secret::PKCS8_DER_LENGTH];
      secret.to_pkcs8_der_into(&mut exported);
      assert_eq!(
        read_private_key(&oid, &exported, |_, _| false),
        Some(&encoded(secret)[..]),
        "the oracle reads each export"
      );
    }
  }};
}
use profile;

/// The last arc of the identifier `2.16.840.1.101.3.4.2.n` of a hash, and the digest.
type Prehash = fn(&[u8]) -> (u8, Vec<u8>);

fn sha256(message: &[u8]) -> (u8, Vec<u8>) {
  (1, sha2::Sha256::digest(message).to_vec())
}

fn sha512(message: &[u8]) -> (u8, Vec<u8>) {
  (3, sha2::Sha512::digest(message).to_vec())
}

fn shake128(message: &[u8]) -> (u8, Vec<u8>) {
  let (mut shake, mut digest) = (tiny_keccak::Shake::v128(), vec![0; 32]);
  shake.update(message);
  shake.finalize(&mut digest);
  (11, digest)
}

fn shake256(message: &[u8]) -> (u8, Vec<u8>) {
  let (mut shake, mut digest) = (tiny_keccak::Shake::v256(), vec![0; 64]);
  shake.update(message);
  shake.finalize(&mut digest);
  (12, digest)
}

/// The formatted message of FIPS 205 algorithms 22 and 23. A context of more than 255 bytes has none.
fn formatted(prehash: Option<Prehash>, context: &[u8], message: &[u8]) -> Option<Vec<u8>> {
  let len = u8::try_from(context.len()).ok()?;
  Some(match prehash.map(|prehash| prehash(message)) {
    None => [&[0, len], context, message].concat(),
    Some((arc, digest)) => {
      let identifier = [0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, arc];
      [&[1, len], context, &identifier, &digest].concat()
    }
  })
}

fn verifies<P: ParameterSet>(key: &[u8], message: Option<Vec<u8>>, signature: &[u8]) -> bool {
  let key = VerifyingKey::<P>::try_from(key).expect("rscrypto accepted the length");
  let signature = Signature::try_from(signature).ok();
  let signed = message.zip(signature);
  signed.is_some_and(|(message, signature)| key.slh_verify_internal(&[&message], &signature).is_ok())
}

fn signature_of<P: ParameterSet>(key: &[u8], message: &[u8], random: &[u8; 32]) -> Vec<u8> {
  let random = &random[..key.len() / 4];
  let key = SigningKey::<P>::try_from(key).expect("rscrypto exports the full length");
  key.slh_sign_internal(&[message], Some(random)).to_vec()
}

/// The public root of a private key belongs to its seeds.
fn is_consistent<P: ParameterSet>(key: &[u8]) -> bool {
  let mut seeds = key.chunks(key.len().div_ceil(4).max(1));
  SigningKey::<P>::try_from(key).is_ok_and(|key| {
    let mut seed = || seeds.next().expect("a private key has four equal parts");
    key == SigningKey::slh_keygen_internal(seed(), seed(), seed())
  })
}

include!("common/pkix.rs");
