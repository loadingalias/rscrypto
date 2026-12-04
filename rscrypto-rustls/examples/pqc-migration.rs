//! Require hybrid key exchange, then ML-DSA server authentication.

extern crate alloc;

use alloc::sync::Arc;
use core::{error::Error, slice, time::Duration};
use std::path::Path;

use rscrypto_rustls::{default_provider, post_quantum_required_provider};
use rustls::client::Resumption;
use rustls::crypto::{SignatureScheme, WebPkiSupportedAlgorithms, kx::NamedGroup};
use rustls::error::PeerIncompatible;
use rustls::pki_types::{ServerName, UnixTime};
use rustls::time_provider::TimeProvider;
use rustls::{ClientConfig, Connection, HandshakeKind, ServerConfig, SliceInput};

mod common;

#[derive(Debug)]
struct FixtureTime;

impl TimeProvider for FixtureTime {
  fn current_time(&self) -> Option<UnixTime> {
    Some(UnixTime::since_unix_epoch(Duration::from_secs(1_798_761_600))) // 2027-01-01 UTC
  }
}

fn handshake(client: &Arc<ClientConfig>, server: &Arc<ServerConfig>) -> Result<HandshakeKind, rustls::Error> {
  let mut to_server = Vec::new();
  let mut to_client = Vec::new();
  let mut plaintext = Vec::new();
  let name = ServerName::try_from("localhost").expect("fixture name");
  let mut client = client.connect(name).build(&mut to_server)?;
  let mut server = Connection::new(Arc::clone(server))?;
  // Deliver complete flights in memory, including the server's session tickets.
  for _ in 0..8 {
    server
      .read_tls(&mut SliceInput::new(&mut to_server), &mut to_client)
      .handle_all(&mut plaintext)?;
    to_server.clear();
    client
      .read_tls(&mut SliceInput::new(&mut to_client), &mut to_server)
      .handle_all(&mut plaintext)?;
    to_client.clear();
    if to_server.is_empty() && !client.is_handshaking() && !server.is_handshaking() {
      assert_eq!(
        client.negotiated_key_exchange_group().map(|group| group.name()),
        Some(NamedGroup::X25519MLKEM768)
      );
      return Ok(client.handshake_kind().expect("completed handshake"));
    }
  }
  Err(rustls::Error::General("fixture handshake did not complete".into()))
}

fn main() -> Result<(), Box<dyn Error>> {
  let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/credentials");
  let (mut roots, classical_id, classical_key) = common::credentials(&fixtures, "p256")?;
  let (pq_roots, pq_id, pq_key) = common::credentials(&fixtures, "mldsa65")?;
  roots.roots.extend(pq_roots.roots.iter().cloned());

  let hybrid = Arc::new(
    ClientConfig::builder_with_details(Arc::new(post_quantum_required_provider()), Arc::new(FixtureTime))
      .with_root_certificates(roots)
      .with_no_client_auth()?,
  );
  let server = |provider| ServerConfig::builder_with_details(provider, Arc::new(FixtureTime)).with_no_client_auth();
  let classical_kex = common::provider("TLS13_AES_128_GCM_SHA256", "X25519")?;
  let classical_only =
    Arc::new(server(classical_kex).with_single_cert(Arc::clone(&classical_id), classical_key.clone_key())?);
  let provider = Arc::new(default_provider());
  let classical = Arc::new(server(Arc::clone(&provider)).with_single_cert(classical_id, classical_key)?);
  let pq = Arc::new(server(provider).with_single_cert(pq_id, pq_key)?);

  assert_eq!(handshake(&hybrid, &classical)?, HandshakeKind::Full);
  assert!(matches!(
    handshake(&hybrid, &classical_only),
    Err(rustls::Error::PeerIncompatible(PeerIncompatible::NoKxGroupsInCommon))
  ));
  println!("Hybrid key exchange accepted. Classical-only key exchange refused.");

  let mut provider = post_quantum_required_provider();
  let mldsa65 = provider
    .signature_verification_algorithms
    .mapping()
    .iter()
    .find(|entry| entry.0 == SignatureScheme::ML_DSA_65)
    .expect("ml-dsa feature");
  provider.signature_verification_algorithms = WebPkiSupportedAlgorithms::new(mldsa65.1, slice::from_ref(mldsa65))?;
  let mut strict = ClientConfig::builder_with_details(Arc::new(provider), Arc::new(FixtureTime))
    .with_root_certificates(pq_roots)
    .with_no_client_auth()?;
  strict.resumption = Resumption::disabled();
  let strict = Arc::new(strict);

  assert!(matches!(
    handshake(&strict, &classical),
    Err(rustls::Error::PeerIncompatible(
      PeerIncompatible::NoSignatureSchemesInCommon
    ))
  ));
  assert_eq!(handshake(&hybrid, &pq)?, HandshakeKind::Full);
  assert_eq!(handshake(&hybrid, &pq)?, HandshakeKind::Resumed);
  assert_eq!(handshake(&strict, &pq)?, HandshakeKind::Full);
  println!("ML-DSA authentication completed a full handshake. Classical authentication refused.");
  Ok(())
}
