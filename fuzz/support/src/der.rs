//! A DER writer that can break the element that an input selects.

/// Writes DER, and gives the element that the input selects a wrong form.
pub struct Der {
  element: u8,
  fault: u8,
}

impl Der {
  /// A writer without a fault.
  pub fn valid() -> Self {
    Self::new([0, 0])
  }

  pub fn new([element, fault]: [u8; 2]) -> Self {
    Self { element, fault }
  }

  pub fn element(&mut self, mut tag: u8, parts: &[&[u8]]) -> Vec<u8> {
    let mut value = parts.concat();
    let fault = if self.element == 0 { self.fault % 16 } else { 0 };
    self.element = self.element.wrapping_sub(1);
    match fault {
      1 => value.insert(0, 0),
      2 => drop(value.drain(..value.len().min(1))),
      3 => value.clear(),
      4 => tag ^= 0x20,
      5 => tag = tag.wrapping_add(1),
      6 => value.extend([0, 0]),
      10 => value.iter_mut().take(1).for_each(|octet| *octet ^= 1),
      _ => {}
    }
    let octets = value.len().to_be_bytes();
    let zeros = octets.iter().take_while(|octet| **octet == 0).count();
    let mut octets = octets[zeros..].to_vec();
    if fault == 7 {
      octets.insert(0, 0);
    }
    let long = 0x80 | u8::try_from(octets.len()).expect("a length has at most eight octets and one zero");
    let header = match fault {
      // The indefinite form ends with the two zeros above.
      6 => vec![tag, 0x80],
      7 | 8 => [&[tag, long][..], &octets].concat(),
      _ if value.len() < 128 => vec![tag, octets.last().copied().unwrap_or(0)],
      _ => [&[tag, long][..], &octets].concat(),
    };
    // The next element is data after the end, or the empty attributes of a private key.
    let next: &[u8] = if fault == 9 { &[0xa0, 0] } else { &[] };
    [&header[..], &value, next].concat()
  }

  /// An INTEGER from big-endian bytes with any number of leading zeros.
  pub fn integer(&mut self, value: &[u8]) -> Vec<u8> {
    let zeros = value.iter().take_while(|byte| **byte == 0).count();
    let value = &value[zeros..];
    let sign: &[u8] = if value.first().is_none_or(|byte| *byte >= 0x80) {
      &[0]
    } else {
      &[]
    };
    self.element(0x02, &[sign, value])
  }

  /// `AlgorithmIdentifier` with encoded parameters.
  pub fn algorithm(&mut self, oid: &[u8], parameters: &[u8]) -> Vec<u8> {
    let oid = self.element(0x06, &[oid]);
    self.element(0x30, &[&oid, parameters])
  }

  /// `AlgorithmIdentifier` with NULL parameters.
  pub fn algorithm_with_null(&mut self, oid: &[u8]) -> Vec<u8> {
    let null = self.element(0x05, &[]);
    self.algorithm(oid, &null)
  }

  /// `SubjectPublicKeyInfo` (RFC 5280) with an encoded algorithm.
  pub fn spki(&mut self, algorithm: &[u8], key: &[u8]) -> Vec<u8> {
    let key = self.element(0x03, &[&[0], key]);
    self.element(0x30, &[algorithm, &key])
  }

  /// `OneAsymmetricKey` (RFC 5958) with an encoded algorithm. Only version 2 has a public key.
  pub fn pkcs8(&mut self, algorithm: &[u8], key: &[u8], public: Option<&[u8]>) -> Vec<u8> {
    let version = self.integer(&[u8::from(public.is_some())]);
    let key = self.element(0x04, &[key]);
    let public = public.map(|public| self.element(0x81, &[&[0], public]));
    self.element(0x30, &[&version, algorithm, &key, &public.unwrap_or_default()])
  }
}
