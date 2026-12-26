use ml_kem::kem::{Decapsulate as _, KeyExport as _};
use rscrypto_fuzz::{FuzzInput, some_or_return};
use rscrypto_rustls::kx_group::{
  MlKem768Group, MlKem1024Group, P256Group, P256MlKem768Group, P384Group, P384MlKem1024Group, X25519Group,
  X25519MlKem768Group,
};
use rustls::{
  Error,
  crypto::kx::{NamedGroup, StartedKeyExchange, SupportedKxGroup},
  error::PeerMisbehaved,
};

/// The oracle takes the other role of each exchange. It judges its share after one change.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [group, role, kind, draws_len] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let random: [u8; 144] = some_or_return!(input.bytes());
  let peer: [u8; 144] = some_or_return!(input.bytes());
  let noise = input.rest();

  let (ours, group) = &GROUPS[usize::from(group).rem_euclid(GROUPS.len())];
  let mut draws = &random[..random.len().min(usize::from(draws_len))];
  DRAWS.set(draws.to_vec());
  let mut peer = &peer[..];

  if role % 3 == 0 {
    let (share, _) = some_or_return!(group.start(&mut peer));
    let mut share = group.join(&share);
    mutation.change_any(kind, noise, &mut share);
    let result = ours.start_and_complete(&share).map(|completed| {
      assert_eq!(completed.group, ours.name());
      (completed.pub_key, completed.secret.secret_bytes().to_vec())
    });
    assert_eq!(result, group.respond(&share, &mut draws));
    return;
  }

  let (started, expected) = (ours.start(), group.start(&mut draws));
  let error = expected.is_none().then_some(Error::FailedToGetRandomBytes);
  assert_eq!(started.as_ref().err(), error.as_ref());
  let Some((started, (share, secrets))) = started.ok().zip(expected) else {
    return;
  };
  assert_eq!(
    (started.group(), started.pub_key()),
    (ours.name(), &group.join(&share)[..])
  );
  let (result, expected) = match (started, &group.curve) {
    // A server without the hybrid group can take the part of the curve.
    (StartedKeyExchange::Hybrid(hybrid), Some(curve)) if role % 3 == 1 => {
      assert_eq!(hybrid.component(), (curve.name, &share[0][..]));
      let (mut share, _) = some_or_return!(curve.start(&mut peer));
      mutation.change_any(kind, noise, &mut share);
      (hybrid.complete_component(&share), (curve.agree)(&secrets[0], &share))
    }
    (started, _) => {
      let (mut share, _) = some_or_return!(group.respond(&group.join(&share), &mut peer).ok());
      mutation.change_any(kind, noise, &mut share);
      (started.into_single().complete(&share), group.complete(&secrets, &share))
    }
  };
  let result = result.map(|secret| secret.secret_bytes().to_vec());
  assert_eq!(result, expected.ok_or_else(|| PeerMisbehaved::InvalidKeyShare.into()));
}

static GROUPS: [(&dyn SupportedKxGroup, Group); 8] = [
  (&X25519Group::new(&Draws), Group::new(Some(X25519), None, false)),
  (&P256Group::new(&Draws), Group::new(Some(P256), None, false)),
  (&P384Group::new(&Draws), Group::new(Some(P384), None, false)),
  (&MlKem768Group::new(&Draws), Group::new(None, Some(ML_KEM_768), false)),
  (&MlKem1024Group::new(&Draws), Group::new(None, Some(ML_KEM_1024), false)),
  // The orders of the two parts are in RFC 10024, section 4.
  (
    &X25519MlKem768Group::new(&Draws),
    Group::new(Some(X25519), Some(ML_KEM_768), true),
  ),
  (
    &P256MlKem768Group::new(&Draws),
    Group::new(Some(P256), Some(ML_KEM_768), false),
  ),
  (
    &P384MlKem1024Group::new(&Draws),
    Group::new(Some(P384), Some(ML_KEM_1024), false),
  ),
];

/// The part of the curve and the part of the KEM. A group without a part has it empty.
type Parts = [Vec<u8>; 2];

/// A share and its secret.
type Share = (Vec<u8>, Vec<u8>);

/// A group of the oracles.
struct Group {
  curve: Option<Curve>,
  kem: Option<Kem>,
  has_kem_first: bool,
}

impl Group {
  const fn new(curve: Option<Curve>, kem: Option<Kem>, has_kem_first: bool) -> Self {
    Self {
      curve,
      kem,
      has_kem_first,
    }
  }

  fn join(&self, [curve, kem]: &Parts) -> Vec<u8> {
    if self.has_kem_first {
      [&kem[..], curve].concat()
    } else {
      [&curve[..], kem].concat()
    }
  }

  fn split<'a>(&self, share: &'a [u8], kem_len: fn(&Kem) -> usize) -> Option<[&'a [u8]; 2]> {
    let curve_len = self.curve.as_ref().map_or(0, |curve| curve.share_len);
    let kem_len = self.kem.as_ref().map_or(0, kem_len);
    let (first, second) = share.split_at_checked(if self.has_kem_first { kem_len } else { curve_len })?;
    let parts = if self.has_kem_first {
      [second, first]
    } else {
      [first, second]
    };
    (parts.map(<[u8]>::len) == [curve_len, kem_len]).then_some(parts)
  }

  /// The shares and the secrets of a client.
  fn start(&self, draws: &mut &[u8]) -> Option<(Parts, Parts)> {
    let (curve, curve_secret) = self
      .curve
      .as_ref()
      .map_or_else(|| Some(Default::default()), |curve| curve.start(draws))?;
    let (kem, seed) = match &self.kem {
      Some(kem) => {
        let seed = draws.split_off(..64)?;
        ((kem.key)(seed), seed.to_vec())
      }
      None => Default::default(),
    };
    Some(([curve, kem], [curve_secret, seed]))
  }

  /// The share and the shared secret of a server. The provider judges the key of a KEM before the first draw.
  fn respond(&self, share: &[u8], draws: &mut &[u8]) -> Result<Share, Error> {
    let refused = Error::from(PeerMisbehaved::InvalidKeyShare);
    let share = self.split(share, |kem| kem.key_len);
    let is_key = |kem: &Kem| share.is_some_and(|[_, key]| (kem.encapsulate)(key, &[0; 32]).is_some());
    if !self.kem.as_ref().is_none_or(is_key) {
      return Err(refused);
    }
    let (mut shares, mut secrets) = ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()]);
    if let Some(curve) = &self.curve {
      let secret;
      (shares[0], secret) = curve.start(draws).ok_or(Error::FailedToGetRandomBytes)?;
      secrets[0] = share
        .and_then(|[share, _]| (curve.agree)(&secret, share))
        .ok_or(refused)?;
    }
    if let Some((kem, [_, key])) = self.kem.as_ref().zip(share) {
      let message = draws.split_off(..32).ok_or(Error::FailedToGetRandomBytes)?;
      (shares[1], secrets[1]) = (kem.encapsulate)(key, message).expect("the key is valid");
    }
    Ok((self.join(&shares), self.join(&secrets)))
  }

  /// The shared secret of a client.
  fn complete(&self, secrets: &Parts, share: &[u8]) -> Option<Vec<u8>> {
    let [curve_share, ciphertext] = self.split(share, |kem| kem.ciphertext_len)?;
    let agree = |curve: &Curve| (curve.agree)(&secrets[0], curve_share);
    let curve = self.curve.as_ref().map_or(Some(Vec::new()), agree)?;
    let kem = self
      .kem
      .as_ref()
      .map_or(Vec::new(), |kem| (kem.decapsulate)(&secrets[1], ciphertext));
    Some(self.join(&[curve, kem]))
  }
}

struct Curve {
  name: NamedGroup,
  secret_len: usize,
  share_len: usize,
  /// The public key. A group refuses zero and each secret above its order.
  public: fn(&[u8]) -> Option<Vec<u8>>,
  agree: fn(&[u8], &[u8]) -> Option<Vec<u8>>,
}

impl Curve {
  /// The share and the secret for the first valid draw.
  fn start(&self, draws: &mut &[u8]) -> Option<Share> {
    loop {
      let secret = draws.split_off(..self.secret_len)?;
      if let Some(share) = (self.public)(secret) {
        return Some((share, secret.to_vec()));
      }
    }
  }
}

const X25519: Curve = Curve {
  name: NamedGroup::X25519,
  secret_len: 32,
  share_len: 32,
  public: |secret| {
    Some(
      x25519_dalek::PublicKey::from(&x25519_secret(secret))
        .to_bytes()
        .to_vec(),
    )
  },
  agree: |secret, share| {
    let share = <[u8; 32]>::try_from(share).ok()?;
    let shared = x25519_secret(secret).diffie_hellman(&share.into());
    shared.was_contributory().then(|| shared.to_bytes().to_vec())
  },
};

fn x25519_secret(secret: &[u8]) -> x25519_dalek::StaticSecret {
  <[u8; 32]>::try_from(secret).expect("a secret has 32 bytes").into()
}

macro_rules! nist_curve {
  ($curve:ident, $name:ident, $len:literal) => {
    Curve {
      name: NamedGroup::$name,
      secret_len: $len,
      share_len: 2 * $len + 1,
      public: |secret| {
        let key = $curve::SecretKey::from_slice(secret).ok()?;
        Some($curve::Sec1Point::from(key.public_key()).as_bytes().to_vec())
      },
      agree: |secret, share| {
        // rscrypto accepts only the uncompressed form.
        let is_uncompressed = share.len() == 2 * $len + 1 && share[0] == 4;
        let peer = $curve::PublicKey::from_sec1_bytes(share)
          .ok()
          .filter(|_| is_uncompressed)?;
        let secret = $curve::SecretKey::from_slice(secret).expect("the secret has a share");
        let shared = $curve::ecdh::diffie_hellman(secret.to_nonzero_scalar(), peer.as_affine());
        Some(shared.raw_secret_bytes().to_vec())
      },
    }
  };
}

const P256: Curve = nist_curve!(p256, secp256r1, 32);
const P384: Curve = nist_curve!(p384, secp384r1, 48);

struct Kem {
  key_len: usize,
  ciphertext_len: usize,
  key: fn(&[u8]) -> Vec<u8>,
  encapsulate: fn(&[u8], &[u8]) -> Option<Share>,
  decapsulate: fn(&[u8], &[u8]) -> Vec<u8>,
}

macro_rules! ml_kem {
  ($Params:ident, $key_len:literal, $ciphertext_len:literal) => {
    Kem {
      key_len: $key_len,
      ciphertext_len: $ciphertext_len,
      key: |seed| {
        let seed = seed.try_into().expect("a seed has 64 bytes");
        ml_kem::DecapsulationKey::<ml_kem::$Params>::from_seed(seed)
          .encapsulation_key()
          .to_bytes()
          .to_vec()
      },
      encapsulate: |key, message| {
        let key = ml_kem::EncapsulationKey::<ml_kem::$Params>::new(key.try_into().ok()?).ok()?;
        let message = message.try_into().expect("a message has 32 bytes");
        let (ciphertext, secret) = key.encapsulate_deterministic(&message);
        Some((ciphertext.to_vec(), secret.to_vec()))
      },
      decapsulate: |seed, ciphertext| {
        let seed = seed.try_into().expect("a seed has 64 bytes");
        let ciphertext = ciphertext.try_into().expect("the length is valid");
        ml_kem::DecapsulationKey::<ml_kem::$Params>::from_seed(seed)
          .decapsulate(&ciphertext)
          .to_vec()
      },
    }
  };
}

const ML_KEM_768: Kem = ml_kem!(MlKem768, 1184, 1088);
const ML_KEM_1024: Kem = ml_kem!(MlKem1024, 1568, 1568);

include!("common/random.rs");
