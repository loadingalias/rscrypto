//! Genuine and hostile AEAD messages, judged by an independent implementation.

use core::ops::Range;

use rscrypto::{
  Aead, AeadDirect, AeadGather,
  aead::{AeadNonce as _, OpenError, SealError, expert::AeadWithNonce as _},
};

use crate::{BitMutation, FuzzInput, some_or_return};

/// The result of one open, and the bytes that it left in its output.
pub type Opened = (Result<(), OpenError>, Vec<u8>);

/// The result that an open form owes for the verdict of the oracle: the plaintext, or one opaque error and a
/// cleared output of `len` bytes.
pub fn opened(verdict: Option<Vec<u8>>, len: usize) -> Opened {
  match verdict {
    Some(plaintext) => (Ok(()), plaintext),
    None => (Err(OpenError::verification()), vec![0; len]),
  }
}

/// Turn a genuine message into a hostile one. `control` selects the change, and `tag` is the position of the tag in
/// `sealed`.
pub fn tamper(
  control: u8,
  mutation: &BitMutation,
  nonce: &mut [u8],
  aad: &mut [u8],
  sealed: &mut Vec<u8>,
  tag: Range<usize>,
) {
  match control % 7 {
    0 if sealed.len() > tag.len() => {
      let text = if tag.start == 0 {
        tag.end..sealed.len()
      } else {
        0..tag.start
      };
      mutation.apply(&mut sealed[text]);
    }
    2 if !aad.is_empty() => mutation.apply(aad),
    3 => mutation.apply(nonce),
    4 => sealed.truncate(mutation.index(sealed.len())),
    5 => sealed.push(mutation.bit),
    6 => drop(sealed.remove(0)),
    _ => mutation.apply(&mut sealed[tag]),
  }
}

type AssertSeal<A> = fn(&A, &<A as Aead>::Nonce, &[u8], &[u8], &[u8], u8);
type Open<A> = fn(&A, &<A as Aead>::Nonce, &[u8], &[u8], &<A as Aead>::Tag, u8) -> Opened;

/// The seal and open forms that only some AEADs have.
pub struct AeadForms<A: Aead> {
  /// Compares each seal form with `ciphertext || tag`.
  assert_seal: AssertSeal<A>,
  open: Open<A>,
}

impl<A: AeadGather> AeadForms<A> {
  /// Plaintext slices and ciphertext segments.
  pub const GATHER: Self = Self {
    assert_seal: assert_gather_seal,
    open: open_segments,
  };
}

impl<A: AeadDirect> AeadForms<A> {
  /// A destination that is separate from the source.
  pub const DIRECT: Self = Self {
    assert_seal: assert_direct_seal,
    open: open_direct,
  };
}

/// Compare every seal and open form of `cipher` with an independent implementation.
///
/// `seal` and `open` are the oracle. They take the nonce, the AAD, and the text. `seal` returns
/// `ciphertext || tag`, and `open` returns `None` for a message that it rejects. The oracle judges the genuine
/// message, one hostile change of it, and the plaintext as if it were a sealed message.
pub fn assert_aead<A: Aead, const N: usize>(
  cipher: &A,
  nonce: [u8; N],
  mut input: FuzzInput<'_>,
  seal: impl Fn([u8; N], &[u8], &[u8]) -> Vec<u8>,
  open: impl Fn([u8; N], &[u8], &[u8]) -> Option<Vec<u8>>,
  forms: Option<AeadForms<A>>,
) {
  let control = some_or_return!(input.byte());
  let mutation = some_or_return!(input.bit_mutation());
  let (aad, plaintext) = some_or_return!(input.split_rest());

  let sealed = seal(nonce, aad, plaintext);
  let typed = A::Nonce::generate(|bytes| bytes.copy_from_slice(&nonce));
  assert_seal(cipher, &typed, aad, plaintext, &sealed);
  if let Some(forms) = &forms {
    (forms.assert_seal)(cipher, &typed, aad, plaintext, &sealed, control);
  }

  let (mut bad_nonce, mut bad_aad, mut bad) = (nonce, aad.to_vec(), sealed.clone());
  let tag = plaintext.len()..sealed.len();
  tamper(control, &mutation, &mut bad_nonce, &mut bad_aad, &mut bad, tag);

  for (nonce, aad, sealed) in [
    (nonce, aad, &sealed[..]),
    (bad_nonce, &bad_aad, &bad),
    (nonce, aad, plaintext),
  ] {
    let verdict = open(nonce, aad, sealed);
    let nonce = A::Nonce::generate(|bytes| bytes.copy_from_slice(&nonce));
    assert_open(cipher, &nonce, aad, sealed, verdict, forms.as_ref(), control);
  }
}

fn assert_seal<A: Aead>(cipher: &A, nonce: &A::Nonce, aad: &[u8], plaintext: &[u8], sealed: &[u8]) {
  let mut out = plaintext.to_vec();
  let tag = cipher
    .encrypt_in_place(nonce, aad, &mut out)
    .expect("the message is within the limits");
  out.extend_from_slice(tag.as_ref());
  assert_eq!(out, sealed, "in-place seal");
  assert_eq!(cipher.encrypt_to_vec(nonce, aad, plaintext).as_deref(), Ok(sealed));

  let mut wrong = vec![0; plaintext.len()];
  assert_eq!(
    cipher.encrypt(nonce, aad, plaintext, &mut wrong),
    Err(SealError::buffer())
  );
}

fn assert_open<A: Aead>(
  cipher: &A,
  nonce: &A::Nonce,
  aad: &[u8],
  sealed: &[u8],
  verdict: Option<Vec<u8>>,
  forms: Option<&AeadForms<A>>,
  control: u8,
) {
  let Ok(len) = A::plaintext_len(sealed.len()) else {
    assert_eq!(verdict, None, "the oracle opened a message that is shorter than a tag");
    assert_eq!(cipher.decrypt_to_vec(nonce, aad, sealed), Err(OpenError::buffer()));
    assert_eq!(cipher.decrypt(nonce, aad, sealed, &mut []), Err(OpenError::buffer()));
    return;
  };
  let (ciphertext, tag) = sealed.split_at(len);
  let tag = A::tag_from_slice(tag).expect("the rest of the message is one tag");
  let expected = opened(verdict, len);

  let in_vec = cipher.decrypt_to_vec(nonce, aad, sealed);
  assert_eq!(
    in_vec,
    expected.0.map(|()| expected.1.clone()),
    "open into a new vector"
  );
  let mut out = vec![0xa5; len];
  assert_eq!(
    (cipher.decrypt(nonce, aad, sealed, &mut out), out),
    expected,
    "combined open"
  );
  let mut out = ciphertext.to_vec();
  assert_eq!(
    (cipher.decrypt_in_place(nonce, aad, &mut out, &tag), out),
    expected,
    "in-place open"
  );
  if let Some(forms) = forms {
    assert_eq!(
      (forms.open)(cipher, nonce, aad, ciphertext, &tag, control),
      expected,
      "open in parts"
    );
  }

  let mut wrong = vec![0xa5; len.strict_add(1)];
  assert_eq!(cipher.decrypt(nonce, aad, sealed, &mut wrong), Err(OpenError::buffer()));
}

/// `text` in parts, each between two guard bytes.
fn guarded_parts(text: &[u8], control: u8) -> Vec<Vec<u8>> {
  const WIDTHS: [usize; 18] = [
    1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1024, 4096,
  ];
  let width = WIDTHS[usize::from(control).rem_euclid(WIDTHS.len())];
  let mut parts = Vec::new();
  let mut rest = text;
  while !rest.is_empty() {
    // A long last part bounds the allocations, and it can cross the capacity of a production batch.
    let len = if parts.len() < 64 {
      rest.len().min(width)
    } else {
      rest.len()
    };
    let (part, tail) = rest.split_at(len);
    parts.push([&[0xa5][..], part, &[0x5a]].concat());
    rest = tail;
  }
  parts
}

/// The bytes between the guards of one part.
fn unguarded(part: &[u8]) -> &[u8] {
  assert_eq!(
    (part.first(), part.last()),
    (Some(&0xa5), Some(&0x5a)),
    "a write outside a part"
  );
  &part[1..part.len().strict_sub(1)]
}

fn assert_gather_seal<A: AeadGather>(
  cipher: &A,
  nonce: &A::Nonce,
  aad: &[u8],
  plaintext: &[u8],
  sealed: &[u8],
  control: u8,
) {
  let parts = guarded_parts(plaintext, control);
  // Empty slices do not change the message.
  let mut slices = vec![&[][..]];
  for part in &parts {
    slices.extend([unguarded(part), &[]]);
  }
  let slices = || slices.iter().copied();
  let len = plaintext.len();
  let (ciphertext, tag) = sealed.split_at(len);

  let mut out = [&[0xa5][..], &vec![0; len], &[0x5a]].concat();
  let got = cipher
    .encrypt_gather(nonce, aad, slices(), &mut out[1..=len])
    .expect("the slices fill the output");
  assert_eq!((unguarded(&out), got.as_ref()), (ciphertext, tag), "gather seal");

  let mut out = Vec::with_capacity(len);
  let (got, written) = cipher
    .encrypt_gather_uninit(nonce, aad, slices(), &mut out.spare_capacity_mut()[..len])
    .expect("the slices fill the spare capacity");
  assert_eq!(
    (&*written, got.as_ref()),
    (ciphertext, tag),
    "gather seal into spare capacity"
  );

  let mut out = vec![0x25, 0x52];
  let got = cipher
    .encrypt_gather_append(nonce, aad, slices(), len, &mut out)
    .expect("the slices have the declared length");
  assert_eq!(
    (&out[..2], &out[2..], got.as_ref()),
    (&[0x25, 0x52][..], ciphertext, tag),
    "gather seal at the end"
  );

  let mut wrong = vec![0xa5; len.checked_sub(1).unwrap_or(1)];
  let error = cipher.encrypt_gather(nonce, aad, slices(), &mut wrong).err();
  assert_eq!(error, Some(SealError::buffer()));
  assert!(
    wrong.iter().all(|&byte| byte == 0),
    "a refused gather left bytes in its output"
  );
}

fn open_segments<A: AeadGather>(
  cipher: &A,
  nonce: &A::Nonce,
  aad: &[u8],
  ciphertext: &[u8],
  tag: &A::Tag,
  control: u8,
) -> Opened {
  let mut parts = guarded_parts(ciphertext, control);
  let mut segments: Vec<&mut [u8]> = vec![&mut []];
  for part in &mut parts {
    let end = part.len().strict_sub(1);
    segments.push(&mut part[1..end]);
  }
  let result = cipher.decrypt_in_place_segments(nonce, aad, &mut segments, tag);
  (result, parts.iter().flat_map(|part| unguarded(part)).copied().collect())
}

fn assert_direct_seal<A: AeadDirect>(cipher: &A, nonce: &A::Nonce, aad: &[u8], plaintext: &[u8], sealed: &[u8], _: u8) {
  let mut out = vec![0xa5; plaintext.len()];
  let tag = cipher
    .encrypt_into(nonce, aad, plaintext, &mut out)
    .expect("the output has the length of the plaintext");
  out.extend_from_slice(tag.as_ref());
  assert_eq!(out, sealed, "direct seal");

  let error = cipher.encrypt_into(nonce, aad, plaintext, &mut out).err();
  assert_eq!(error, Some(SealError::buffer()));
  assert_eq!(out, sealed, "a length error changed the output");
}

fn open_direct<A: AeadDirect>(
  cipher: &A,
  nonce: &A::Nonce,
  aad: &[u8],
  ciphertext: &[u8],
  tag: &A::Tag,
  _: u8,
) -> Opened {
  let mut out = vec![0xa5; ciphertext.len().strict_add(1)];
  let error = cipher.decrypt_into(nonce, aad, ciphertext, tag, &mut out);
  assert_eq!(error, Err(OpenError::buffer()));
  assert!(
    out.iter().all(|&byte| byte == 0xa5),
    "a length error changed the output"
  );
  out.pop();
  (cipher.decrypt_into(nonce, aad, ciphertext, tag, &mut out), out)
}

/// Define `run` for an AEAD fuzz target whose oracle implements the RustCrypto `aead` traits.
#[macro_export]
macro_rules! aead_target {
  ($cipher:ident, $oracle:ty, $forms:expr) => {
    pub(super) fn run(data: &[u8]) {
      use aes_gcm::aead::{Aead as _, KeyInit as _, Payload};
      use rscrypto::Aead;
      type Key = <rscrypto::$cipher as Aead>::Key;

      let mut input = $crate::FuzzInput::new(data);
      let key: [u8; Key::LENGTH] = $crate::some_or_return!(input.bytes());
      let nonce: [u8; <rscrypto::$cipher as Aead>::NONCE_SIZE] = $crate::some_or_return!(input.bytes());
      let oracle = <$oracle>::new(&key.into());
      $crate::assert_aead(
        &<rscrypto::$cipher as Aead>::new(&Key::from_bytes(key)),
        nonce,
        input,
        |nonce, aad, msg| {
          oracle
            .encrypt(&nonce.into(), Payload { msg, aad })
            .expect("the oracle seals each fuzz input")
        },
        |nonce, aad, msg| oracle.decrypt(&nonce.into(), Payload { msg, aad }).ok(),
        $forms,
      );
    }
  };
}
