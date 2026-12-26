use ml_dsa::pkcs8::der::{
  Tag, TagNumber, Tagged as _,
  asn1::{AnyRef, OctetStringRef},
};
use rscrypto_fuzz::Der;

include!("pkix.rs");

/// A PKCS #8 private key with a seed, an expanded key, or both, and possibly with the public key (RFC 9881 section 6 and
/// RFC 9935 section 6).
fn write_private_key(der: &mut Der, oid: &[u8], form: u8, [seed, expanded, public]: &[Vec<u8>; 3]) -> Vec<u8> {
  let key = match form % 3 {
    0 => der.element(0x80, &[seed]),
    1 => der.element(0x04, &[expanded]),
    _ => {
      let [seed, expanded] = [seed, expanded].map(|key| der.element(0x04, &[key]));
      der.element(0x30, &[&seed, &expanded])
    }
  };
  let algorithm = der.algorithm(oid, &[]);
  der.pkcs8(&algorithm, &key, (form / 3 % 2 == 1).then_some(public))
}

/// The seed and the expanded key of a private key. At least one of them is present.
type Choice<'a> = (Option<&'a [u8]>, Option<&'a [u8]>);

fn read_choice(key: &[u8]) -> Option<Choice<'_>> {
  const SEED: Tag = Tag::ContextSpecific {
    constructed: false,
    number: TagNumber(0),
  };
  let choice = AnyRef::from_der(key).ok()?;
  match choice.tag() {
    SEED => Some((Some(choice.value()), None)),
    Tag::OctetString => Some((None, Some(choice.value()))),
    Tag::Sequence => {
      let fields = choice.sequence(|fields| {
        let mut field = || <&OctetStringRef>::decode(fields).map(OctetStringRef::as_bytes);
        Ok::<_, ml_dsa::pkcs8::der::Error>((Some(field()?), Some(field()?)))
      });
      fields.ok()
    }
    _ => None,
  }
}
