use oracle::elliptic_curve::sec1::ToSec1Point as _;
use rscrypto_fuzz::{FuzzInput, some_or_return};

/// The oracle computes each key and each shared secret, and judges each point of a peer.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [form, kind] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let [scalar, peer]: [[u8; Secret::LENGTH]; 2] = [some_or_return!(input.bytes()), some_or_return!(input.bytes())];
  let noise = input.rest();

  // The first valid draw becomes the key. The source fails after the last draw of the input.
  let draws = [scalar].into_iter().chain(noise.as_chunks().0.iter().copied());
  let mut source = draws.clone();
  let secret = Secret::try_generate_with(|out| {
    *out = source.next().ok_or(())?;
    Ok(())
  });
  let expected = draws
    .clone()
    .take(32)
    .find_map(|draw| oracle::SecretKey::from_slice(&draw).ok());
  let Some(expected) = expected else {
    let is_exhausted = draws.count() >= 32;
    let error = if is_exhausted {
      GenerationError::ScalarSamplingExhausted
    } else {
      GenerationError::Random(())
    };
    assert_eq!(secret.err(), Some(error));
    return;
  };
  let secret = secret.expect("the oracle accepts a draw");
  assert_eq!(
    secret.public_key().to_sec1_bytes()[..],
    *expected.public_key().to_sec1_point(false).as_bytes()
  );

  // The point of the peer in one SEC1 form, with a change.
  let peer = oracle::SecretKey::from_slice(&peer).unwrap_or_else(|_| expected.clone());
  let mut point = peer.public_key().to_sec1_point(form % 4 == 1).as_bytes().to_vec();
  match form % 4 {
    // The hybrid form of X9.62.
    2 => point[0] = 6 | point.last().map_or(0, |byte| byte & 1),
    // The point at infinity.
    3 => point = vec![0],
    _ => {}
  }
  mutation.change_any(kind, noise, &mut point);

  // rscrypto accepts only the uncompressed form.
  let is_uncompressed = point.len() == PublicKey::SEC1_LENGTH && point[0] == 4;
  let peer = oracle::PublicKey::from_sec1_bytes(&point)
    .ok()
    .filter(|_| is_uncompressed);
  let ours = PublicKey::from_sec1_bytes(&point).ok();
  assert_eq!(
    ours.as_ref().map(|key| key.to_sec1_bytes().to_vec()),
    peer.map(|_| point.clone()),
    "point {point:02x?}"
  );
  if let Some((ours, peer)) = ours.zip(peer) {
    let shared = oracle::ecdh::diffie_hellman(expected.to_nonzero_scalar(), peer.as_affine());
    assert_eq!(
      secret.diffie_hellman(&ours).as_bytes()[..],
      shared.raw_secret_bytes()[..]
    );
  }
}
