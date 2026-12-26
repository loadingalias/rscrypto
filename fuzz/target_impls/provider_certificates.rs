extern crate alloc;

use alloc::sync::Arc;
use core::time::Duration;
use std::sync::LazyLock;

use rscrypto_fuzz::{BitMutation, FuzzInput, some_or_return};
use rscrypto_rustls::{
  default_provider,
  verify::{PreparedClientVerifier, PreparedServerVerifier, SUPPORTED_ALGORITHMS},
};
use rustls::{
  ClientConfig, Connection, DistinguishedName, Error, RootCertStore, ServerConfig, SideData, Tcp, VecInput,
  client::{
    WebPkiServerVerifier,
    danger::{HandshakeSignatureValid, ServerIdentity, ServerVerifier as _, SignatureVerificationInput},
  },
  crypto::{
    CertificateIdentity, Credentials, CryptoProvider, Identity, SignatureScheme, SingleCredential, VerifiedIdentity,
    WebPkiSupportedAlgorithms,
  },
  error::CertificateError,
  pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, TrustAnchor, UnixTime},
  server::{
    WebPkiClientVerifier,
    danger::{ClientIdentity, ClientVerifier},
  },
  time_provider::TimeProvider,
};

/// Our verifier and the one of rustls with the same roots, lists, and policies. Both refuse the same lists.
macro_rules! verifiers {
  ($Ours:ident, $Stock:ident, $roots:ident, $crls:ident, $policies:ident) => {{
    static ORACLES: LazyLock<CryptoProvider> = LazyLock::new(|| {
      static ALL: LazyLock<Vec<&dyn SignatureVerificationAlgorithm>> =
        LazyLock::new(|| JUDGES.iter().map(|judge| judge as _).collect());
      let mut provider = default_provider();
      provider.signature_verification_algorithms =
        WebPkiSupportedAlgorithms::new(&ALL, SUPPORTED_ALGORITHMS.mapping()).expect("the mapping is valid");
      provider
    });
    let mut ours = $Ours::builder($roots.clone()).with_crls($crls.clone());
    let mut stock = $Stock::builder($roots, &ORACLES).with_crls($crls);
    if $policies & 1 != 0 {
      ours = ours.only_check_end_entity_revocation();
      stock = stock.only_check_end_entity_revocation();
    }
    if $policies & 2 != 0 {
      ours = ours.allow_unknown_revocation_status();
      stock = stock.allow_unknown_revocation_status();
    }
    if $policies & 4 != 0 {
      ours = ours.enforce_revocation_expiration();
      stock = stock.enforce_revocation_expiration();
    }
    let (ours, stock) = (ours.build(), stock.build());
    assert_eq!(
      format!("{:?}", ours.as_ref().err()),
      format!("{:?}", stock.as_ref().err())
    );
    let (Ok(ours), Ok(stock)) = (ours, stock) else { return };
    (ours, stock)
  }};
}

/// Rustls's own verifiers with the oracles judge a chain of three certificates and two revocation lists. The input
/// changes one part of them, before or after the signature.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [root, intermediate, claimed, part, kind, lists] = some_or_return!(input.bytes());
  let [key_usage, purposes, paths, policies, name, role] = some_or_return!(input.bytes());
  let now = Duration::from_secs(u32::from_le_bytes(some_or_return!(input.bytes())).into());
  let der = Der::new(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let seed: [u8; 32] = some_or_return!(input.bytes());
  let noise = input.rest();

  let [root, intermediate] = [root, intermediate].map(|index| &JUDGES[usize::from(index).rem_euclid(JUDGES.len())]);
  let root = Issuer {
    judge: root,
    seed,
    name: b"root",
  };
  let seed = seed.map(|byte| byte.wrapping_add(1));
  let intermediate = Issuer {
    judge: intermediate,
    seed,
    name: b"intermediate",
  };
  let claimed = JUDGES
    .get(usize::from(claimed))
    .map_or(noise, |judge| judge.signature.as_ref());
  let change = Change {
    part: part % 17,
    claimed,
    kind,
    mutation: &mutation,
    noise,
  };
  let mut writer = Writer {
    der,
    change: Some(change),
  };

  // The public key of an issuer comes from its first signature.
  let extensions = writer.leaf_extensions(purposes);
  let (leaf, public) = some_or_return!(writer.certificate(0, &intermediate, 1, b"leaf", &[], &extensions));
  let key = writer.key(intermediate.judge, &public);
  let extensions = writer.issuer_extensions(key_usage);
  let issue = |writer: &mut Writer<'_>| writer.certificate(1, &root, 2, intermediate.name, &key, &extensions);
  let (certificate, root_public) = some_or_return!(issue(&mut writer));
  let mut intermediates = vec![CertificateDer::from(certificate)];
  let has_two_paths = paths & 1 != 0;
  if has_two_paths {
    let (certificate, _) = some_or_return!(issue(&mut Writer {
      der: Der::valid(),
      change: None
    }));
    intermediates.push(certificate.into());
  }
  let mut crls = Vec::new();
  for (index, issuer, serial) in [(2, &intermediate, 1), (3, &root, 2)] {
    let form = lists >> index;
    if form & 1 != 0 {
      let revoked = if form & 4 != 0 { serial } else { 9 };
      crls.push(some_or_return!(writer.revocation_list(index, issuer, revoked)).into());
    }
  }
  let mut spki = writer.key(root.judge, &root_public);
  writer.change(16, &mut spki);
  // A second root with the same name has the key of the intermediate certificate.
  let keys = if paths & 2 != 0 { vec![key, spki] } else { vec![spki] };
  let anchor = |key: Vec<u8>| TrustAnchor {
    subject: root.name.into(),
    subject_public_key_info: key.into(),
    name_constraints: None,
  };
  let roots = Arc::new(RootCertStore {
    roots: keys.into_iter().map(anchor).collect(),
  });

  // A server of rustls refuses an empty certificate before it asks the verifier.
  let is_server = role % 2 == 1 && !leaf.is_empty() && !intermediates.iter().any(|certificate| certificate.is_empty());
  let identity = Identity::X509(CertificateIdentity::new(leaf.into(), intermediates));
  if is_server {
    let (ours, stock) = verifiers!(PreparedClientVerifier, WebPkiClientVerifier, roots, crls, policies);
    authenticate(
      Both {
        ours,
        stock,
        has_two_paths,
      },
      identity,
      now,
    );
  } else {
    let (ours, stock) = verifiers!(PreparedServerVerifier, WebPkiServerVerifier, roots, crls, policies);
    let name = ServerName::try_from(["localhost", "other"][usize::from(name % 2)]).expect("the name is valid");
    let input = ServerIdentity::new(&identity, &name, UnixTime::since_unix_epoch(now));
    assert_same(
      &ours.verify_identity(&input),
      &stock.verify_identity(&input),
      has_two_paths,
    );
  }
}

/// The two results are equal, with one exception. When revocation refuses the only valid path of two, webpki can report
/// the error of the other path.
fn assert_same(
  ours: &Result<VerifiedIdentity<'_>, Error>,
  stock: &Result<VerifiedIdentity<'_>, Error>,
  has_two_paths: bool,
) {
  let is_other = matches!(ours, Err(Error::InvalidCertificate(CertificateError::Other(_))));
  if !(has_two_paths && is_other && stock.is_err()) {
    assert_eq!(format!("{ours:?}"), format!("{stock:?}"));
  }
}

/// A key that signs certificates and revocation lists.
struct Issuer {
  judge: &'static Judge,
  seed: [u8; 32],
  name: &'static [u8],
}

/// One change, in the part with this number.
struct Change<'a> {
  part: u8,
  /// The contents of another algorithm identifier.
  claimed: &'a [u8],
  kind: u8,
  mutation: &'a BitMutation,
  noise: &'a [u8],
}

struct Writer<'a> {
  der: Der,
  change: Option<Change<'a>>,
}

impl Writer<'_> {
  fn change(&self, part: u8, bytes: &mut Vec<u8>) {
    if let Some(change) = self.change.as_ref().filter(|change| change.part == part) {
      change.mutation.change_any(change.kind, change.noise, bytes);
    }
  }

  /// A signed structure and the public key of its signer. The structure has the algorithm identifier two times.
  fn signed(&mut self, index: u8, issuer: &Issuer, head: &[u8], tail: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let change = self.change.as_ref().filter(|change| change.part == index);
    let algorithm = change.map_or_else(|| issuer.judge.signature.as_ref(), |change| change.claimed);
    let [inner, outer] = [(); 2].map(|()| self.der.element(0x30, &[algorithm]));
    let mut contents = self.der.element(0x30, &[head, &inner, tail]);
    self.change(index.strict_add(4), &mut contents);
    let (public, mut signature) = (issuer.judge.sign)(&issuer.seed, &contents)?;
    self.change(index.strict_add(8), &mut signature);
    let signature = self.der.element(0x03, &[&[0], &signature]);
    let mut signed = self.der.element(0x30, &[&contents, &outer, &signature]);
    self.change(index.strict_add(12), &mut signed);
    Some((signed, public))
  }

  /// `Certificate` (RFC 5280, section 4.1), valid from 2026 to 2036.
  fn certificate(
    &mut self,
    index: u8,
    issuer: &Issuer,
    serial: u8,
    subject: &[u8],
    key: &[u8],
    extensions: &[(u8, Vec<u8>)],
  ) -> Option<(Vec<u8>, Vec<u8>)> {
    let version = self.der.integer(&[2]);
    let head = [self.der.element(0xa0, &[&version]), self.der.integer(&[serial])];
    let validity = [b"26", b"36"].map(|year| self.new_year(year)).concat();
    let [issuer_name, validity, subject, key] =
      [issuer.name, &validity, subject, key].map(|contents| self.der.element(0x30, &[contents]));
    let extensions = self.extensions(0xa3, extensions);
    self.signed(
      index,
      issuer,
      &head.concat(),
      &[issuer_name, validity, subject, key, extensions].concat(),
    )
  }

  /// `CertificateList` (RFC 5280, section 5.1) with one revoked certificate. The next update is due in 2030.
  fn revocation_list(&mut self, index: u8, issuer: &Issuer, revoked: u8) -> Option<Vec<u8>> {
    let version = self.der.integer(&[1]);
    let name = self.der.element(0x30, &[issuer.name]);
    let updates = [b"26", b"30"].map(|year| self.new_year(year)).concat();
    let entry = [self.der.integer(&[revoked]), self.new_year(b"26")].concat();
    let entry = self.der.element(0x30, &[&entry]);
    let entries = self.der.element(0x30, &[&entry]);
    let number = self.der.integer(&[1]);
    let extensions = self.extensions(0xa0, &[(20, number)]);
    let (list, _) = self.signed(index, issuer, &version, &[name, updates, entries, extensions].concat())?;
    Some(list)
  }

  /// The contents of `SubjectPublicKeyInfo`.
  fn key(&mut self, judge: &Judge, public: &[u8]) -> Vec<u8> {
    let algorithm = self.der.element(0x30, &[judge.public_key.as_ref()]);
    [algorithm, self.der.element(0x03, &[&[0], public])].concat()
  }

  fn new_year(&mut self, year: &[u8; 2]) -> Vec<u8> {
    self.der.element(0x17, &[year, b"0101000000Z"])
  }

  /// Extensions with the last arcs of their identifiers `2.5.29.n`.
  fn extensions(&mut self, tag: u8, extensions: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let extensions = extensions.iter().map(|(arc, value)| {
      let id = self.der.element(0x06, &[&[0x55, 0x1d, *arc]]);
      let value = self.der.element(0x04, &[value]);
      self.der.element(0x30, &[&id, &value])
    });
    let extensions = extensions.collect::<Vec<_>>().concat();
    let extensions = self.der.element(0x30, &[&extensions]);
    self.der.element(tag, &[&extensions])
  }

  /// The name `localhost`, and the purposes of the key: servers, clients, both, or no limit.
  fn leaf_extensions(&mut self, purposes: u8) -> Vec<(u8, Vec<u8>)> {
    let name = self.der.element(0x82, &[b"localhost"]);
    let mut extensions = vec![(17, self.der.element(0x30, &[&name]))];
    if purposes % 4 != 0 {
      let purposes = (1..3).filter(|purpose| purposes & purpose != 0);
      let purposes = purposes.map(|purpose| self.der.element(0x06, &[&[0x2b, 6, 1, 5, 5, 7, 3, purpose]]));
      let purposes = purposes.collect::<Vec<_>>().concat();
      extensions.push((37, self.der.element(0x30, &[&purposes])));
    }
    extensions
  }

  /// The certificate of an issuer. Its key can sign certificates and lists, only certificates, or each structure.
  fn issuer_extensions(&mut self, key_usage: u8) -> Vec<(u8, Vec<u8>)> {
    let is_issuer = self.der.element(0x01, &[&[0xff]]);
    let mut extensions = vec![(19, self.der.element(0x30, &[&is_issuer]))];
    match key_usage % 4 {
      1 => extensions.push((15, self.der.element(0x03, &[&[1, 0b110]]))),
      2 => extensions.push((15, self.der.element(0x03, &[&[2, 0b100]]))),
      _ => {}
    }
    extensions
  }
}

/// Compares both verifiers in a handshake, because only rustls can make a `ClientIdentity`. The handshake ends there.
#[derive(Debug)]
struct Both {
  ours: PreparedClientVerifier,
  stock: WebPkiClientVerifier,
  has_two_paths: bool,
}

const COMPARED: Error = Error::HandshakeNotComplete;

impl ClientVerifier for Both {
  fn verify_identity<'a>(&self, identity: &ClientIdentity<'a, '_>) -> Result<VerifiedIdentity<'a>, Error> {
    assert_same(
      &self.ours.verify_identity(identity),
      &self.stock.verify_identity(identity),
      self.has_two_paths,
    );
    Err(COMPARED)
  }

  fn verify_tls12_signature(&self, input: &SignatureVerificationInput<'_>) -> Result<HandshakeSignatureValid, Error> {
    self.ours.verify_tls12_signature(input)
  }

  fn verify_tls13_signature(&self, input: &SignatureVerificationInput<'_>) -> Result<HandshakeSignatureValid, Error> {
    self.ours.verify_tls13_signature(input)
  }

  fn root_hint_subjects(&self) -> Arc<[DistinguishedName]> {
    self.ours.root_hint_subjects()
  }

  fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
    self.ours.supported_verify_schemes()
  }
}

/// Present the certificates to a server.
fn authenticate(verifier: Both, identity: Identity<'static>, now: Duration) {
  static PROVIDER: LazyLock<Arc<CryptoProvider>> = LazyLock::new(|| Arc::new(default_provider()));
  macro_rules! fixture {
    ($name:literal) => {
      &include_bytes!(concat!(
        "../../rscrypto-rustls/tests/vectors/credentials/p256-",
        $name,
        ".der"
      ))[..]
    };
  }
  let key = || PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(fixture!("leaf-key")));
  let server_identity = Identity::from_cert_chain(vec![CertificateDer::from(fixture!("leaf"))]);
  let server = ServerConfig::builder_with_details(PROVIDER.clone(), Arc::new(Clock(now)))
    .with_client_cert_verifier(Arc::new(verifier))
    .with_single_cert(Arc::new(server_identity.expect("the chain has one certificate")), key())
    .expect("the fixture is valid");
  let mut roots = RootCertStore::empty();
  roots
    .add(CertificateDer::from(fixture!("root")))
    .expect("the fixture is valid");
  let key = PROVIDER
    .key_provider
    .load_private_key(key())
    .expect("the fixture is valid");
  let credential = SingleCredential::from(Credentials::new_unchecked(Arc::new(identity), key));
  // The fixture is valid from 2026 to 2036.
  let client =
    ClientConfig::builder_with_details(PROVIDER.clone(), Arc::new(Clock(Duration::from_secs(1_800_000_000))))
      .with_root_certificates(roots)
      .with_client_credential_resolver(Arc::new(credential))
      .expect("the provider is complete");

  let (mut to_server, mut to_client) = (Vec::new(), Vec::new());
  let name = ServerName::try_from("localhost").expect("the name is valid");
  let mut client = Arc::new(client)
    .connect(name)
    .build(&mut to_server)
    .expect("the client starts");
  let mut server = Connection::new(Arc::new(server)).expect("the server starts");
  receive(&mut server, &to_server, &mut to_client).expect("the server accepts the hello");
  to_server.clear();
  receive(&mut client, &to_client, &mut to_server).expect("the client accepts the server");
  assert_eq!(receive(&mut server, &to_server, &mut to_client), Err(COMPARED));
}

fn receive<S: SideData>(peer: &mut Connection<S, Tcp>, mut flight: &[u8], output: &mut Vec<u8>) -> Result<(), Error> {
  let mut records = VecInput::default();
  while !flight.is_empty() {
    records.read(&mut flight).expect("a slice has no error");
    peer.read_tls(&mut records, output).handle_all(&mut Vec::new())?;
  }
  Ok(())
}

#[derive(Debug)]
struct Clock(Duration);

impl TimeProvider for Clock {
  fn current_time(&self) -> Option<UnixTime> {
    Some(UnixTime::since_unix_epoch(self.0))
  }
}

include!("common/signatures.rs");
