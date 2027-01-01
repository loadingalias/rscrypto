//! `rscrypto-rustls`, which moves the secrets of each connection into the types of rustls.
//!
//! rustls calls it through tables of functions, so the program only has to hold these tables.

use alloc::sync::Arc;
use core::hint::black_box;

use rscrypto::ChaCha20Rng;
use rscrypto_rustls::{
  cipher_suite, default_provider, hpke, kx_group, quic, random::SECURE_RANDOM, replay, sign, ticket,
};
use rustls::{crypto::SecureRandom, time_provider::DefaultTimeProvider};

pub(crate) fn run() {
  // The TLS 1.3 suites with their QUIC keys, the default groups, the key loader, and the ticketer.
  black_box(default_provider());
  black_box(cipher_suite::ALL_TLS12_CIPHER_SUITES);
  black_box([kx_group::SECP256R1MLKEM768, kx_group::MLKEM768]);
  black_box(hpke::ALL_SUPPORTED_SUITES);

  let random = black_box(SECURE_RANDOM);
  let token_key = quic::AddressTokenKey::generate(random).expect("a token key");
  let mut token = [37; 100];
  token_key.seal(random, &mut token, b"frame review").expect("a token");
  black_box(token_key.open(&mut token, b"frame review")).expect("a valid token");
  black_box(quic::StatelessResetKey::generate(random)).expect("a reset key");
  let key = quic::LoadBalancerKey::generate(random).expect("a load balancer key");
  let rotation = quic::RotationId::new(0).expect("a rotation");
  black_box(quic::LoadBalancerConfig::new(
    rotation,
    black_box(9),
    6,
    quic::FirstOctet::Length,
    key,
  ))
  .expect("accepted lengths");

  // The generators of a recorded run.
  let generator = || ChaCha20Rng::from_seed(black_box([38; 32]));
  let stream = replay::Stream::new(generator());
  replay::scope(&stream, || replay::ScopedRandom.fill(&mut black_box([0; 32]))).expect("a draw");
  black_box(ticket::ticketer_with_rng(generator(), Arc::new(DefaultTimeProvider))).expect("a ticketer");
  black_box(&sign::Provider::scoped() as &dyn rustls::crypto::KeyProvider);
}
