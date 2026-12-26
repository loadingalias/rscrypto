/// The point at the end of an encoding has no small order. The functions of RFC 7748 and RFC 9180 refuse a point of
/// small order, but some of the oracles accept it.
fn has_large_order(encoding: &[u8]) -> bool {
  let point = *encoding.last_chunk::<32>().expect("the encoding ends with a point");
  let secret = x25519_dalek::StaticSecret::from([1; 32]);
  secret.diffie_hellman(&point.into()).was_contributory()
}
