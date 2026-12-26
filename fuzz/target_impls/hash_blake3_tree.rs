use blake3::hazmat::{
  self, HasherExt as _, Mode, hash_derive_key_context, merge_subtrees_non_root, merge_subtrees_root,
  merge_subtrees_root_xof,
};
use rscrypto::{
  Blake3DeriveContext, Xof as _,
  hashes::expert::blake3_tree::{Blake3ChainingValue, Blake3SubtreeError, Blake3Tree},
};
use rscrypto_fuzz::{Cuts, FuzzInput, PartReader, some_or_return};

const CONTEXT: &str = "rscrypto fuzz tree context";
const CHUNK: u64 = 1024;

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [mode, output_len, pairs, change, position] = some_or_return!(input.bytes());
  let key: [u8; 32] = some_or_return!(input.bytes());
  let cuts = some_or_return!(input.cuts());
  let numbers = some_or_return!(input.bytes::<12>());
  let splits = u64::from_le_bytes(some_or_return!(input.bytes()));
  let message = &some_or_return!(input.repeated_rest())[..];

  let context_key = hash_derive_key_context(CONTEXT);
  let (tree, mode, oracle) = match mode % 3 {
    0 => (Blake3Tree::new(), Mode::Hash, blake3::Hasher::new()),
    1 => (
      Blake3Tree::keyed(&key),
      Mode::KeyedHash(&key),
      blake3::Hasher::new_keyed(&key),
    ),
    _ => (
      Blake3Tree::derive_key(&Blake3DeriveContext::new(CONTEXT)),
      Mode::DeriveKeyMaterial(&context_key),
      blake3::Hasher::new_derive_key(CONTEXT),
    ),
  };
  let case = Case {
    tree,
    mode,
    oracle,
    cuts,
    output_len: usize::from(output_len),
  };

  // Values that a caller got from elsewhere can have any position and any length.
  let [offset, len, right_offset, right_len] = [0, 3, 6, 9].map(|start| number(&numbers[start..]));
  let left = case.value(key, offset, len);
  let adjacent = case.value([!key[0]; 32], offset.wrapping_add(len), right_len);
  let distant = case.value(key, right_offset, right_len);
  for right in [adjacent, distant] {
    if let (Some(left), Some(right)) = (&left, right) {
      case.merge(left, &right);
    }
  }
  case.merge_level(usize::from(pairs % 40), change, usize::from(position));

  for len in [offset, len, right_offset, right_len, message.len() as u64] {
    let expected = (len > CHUNK).then(|| left_len(len.into()));
    assert_eq!(Blake3Tree::left_subtree_len(len).map(u128::from), expected);
  }
  let left_len = some_or_return!(Blake3Tree::left_subtree_len(message.len() as u64));
  let (left, right) = message.split_at(usize::try_from(left_len).expect("the message is short"));
  let left = case.subtree(0, left, splits);
  let right = case.subtree(left_len, right, splits.rotate_right(32));
  case.merge(&left, &right);
}

/// A number near a multiple of any power of two.
fn number(bytes: &[u8]) -> u64 {
  let [factor, shift, delta] = [bytes[0], bytes[1], bytes[2]];
  (u64::from(factor) << (shift % 64)).wrapping_add_signed(i64::from(delta.cast_signed()))
}

/// The left child holds the largest power of two that leaves input for the right child (BLAKE3 section 2.1).
fn left_len(len: u128) -> u128 {
  len.div_ceil(2).next_power_of_two()
}

/// Whether a subtree with this length can start at this offset.
fn fits(offset: u64, len: u128) -> bool {
  let end = u128::from(offset).checked_add(len);
  let is_in_the_limit = end.is_some_and(|end| end <= u128::from(u64::MAX));
  is_in_the_limit && hazmat::max_subtree_len(offset).is_none_or(|longest| len <= u128::from(longest))
}

struct Case<'a> {
  tree: Blake3Tree,
  mode: Mode<'a>,
  oracle: blake3::Hasher,
  cuts: Cuts,
  output_len: usize,
}

impl Case<'_> {
  /// A chaining value with this position and length. The oracle knows the longest subtree at an offset.
  fn value(&self, bytes: [u8; 32], offset: u64, len: u64) -> Option<Blake3ChainingValue> {
    let is_aligned = offset.is_multiple_of(CHUNK);
    let error = match self.tree.subtree(offset) {
      Ok(subtree) => {
        assert!(is_aligned);
        assert!(fits(offset, subtree.max_len().into()) && !fits(offset, u128::from(subtree.max_len()).strict_add(1)));
        (!fits(offset, len.into())).then_some(Blake3SubtreeError::TooLong)
      }
      Err(error) => {
        assert!(!is_aligned);
        Some(error)
      }
    };
    let error = if is_aligned && len == 0 {
      Some(Blake3SubtreeError::Empty)
    } else {
      error
    };
    let result = self.tree.chaining_value(bytes, offset, len);
    assert_eq!(result.as_ref().err(), error.as_ref());
    result.ok()
  }

  /// Hash one subtree, and also from its two halves when a bit of `splits` asks for it.
  fn subtree(&self, offset: u64, input: &[u8], splits: u64) -> Blake3ChainingValue {
    let expected = self
      .oracle
      .clone()
      .set_input_offset(offset)
      .update(input)
      .finalize_non_root();
    let mut subtree = self.tree.subtree(offset).expect("the offset is a multiple of a chunk");
    let mut resumed = subtree.clone();
    assert_eq!(subtree.finalize().err(), Some(Blake3SubtreeError::Empty));
    for part in self.cuts.parts(input) {
      assert_eq!(subtree.update(part), Ok(()));
    }
    // A refused part changes nothing.
    let room = subtree.max_len().strict_sub(subtree.len());
    if room < 64 * CHUNK {
      let too_long = vec![0; usize::try_from(room).expect("the room is small").strict_add(1)];
      assert_eq!(subtree.update(&too_long), Err(Blake3SubtreeError::TooLong));
    }
    let mut parts = PartReader::new(input, &self.cuts);
    while let Err(error) = resumed.update_reader(&mut parts) {
      assert_eq!(error.kind(), std::io::ErrorKind::Other);
    }
    let len = input.len() as u64;
    let check = |value: &Blake3ChainingValue| {
      assert_eq!(*value.as_bytes(), expected);
      assert_eq!((value.input_offset(), value.len()), (offset, len));
    };
    check(&resumed.finalize().expect("the subtree has input"));
    let value = subtree.finalize().expect("the subtree has input");
    check(&value);

    if splits & 1 == 1
      && let Some(left_len) = Blake3Tree::left_subtree_len(len)
    {
      let (left, right) = input.split_at(usize::try_from(left_len).expect("the input is short"));
      let left = self.subtree(offset, left, splits >> 1);
      let right = self.subtree(offset.strict_add(left_len), right, splits >> 2);
      check(&self.tree.merge(&left, &right).expect("the halves form the subtree"));
    }
    value
  }

  /// Merge two values into a parent and into a root.
  fn merge(&self, left: &Blake3ChainingValue, right: &Blake3ChainingValue) {
    let len = u128::from(left.len()).strict_add(right.len().into());
    let is_parent = left.input_offset().checked_add(left.len()) == Some(right.input_offset())
      && left_len(len) == left.len().into()
      && fits(left.input_offset(), len);
    let bytes = [left.as_bytes(), right.as_bytes()];

    let parent = self.tree.merge(left, right);
    let parent = parent.map(|value| (*value.as_bytes(), value.input_offset(), u128::from(value.len())));
    let expected = (
      merge_subtrees_non_root(bytes[0], bytes[1], self.mode),
      left.input_offset(),
      len,
    );
    assert_eq!(
      parent,
      if is_parent {
        Ok(expected)
      } else {
        Err(Blake3SubtreeError::InvalidMerge)
      }
    );

    let is_root = is_parent && left.input_offset() == 0;
    let root = self.tree.merge_root(left, right);
    let expected = *merge_subtrees_root(bytes[0], bytes[1], self.mode).as_bytes();
    assert_eq!(
      root,
      if is_root {
        Ok(expected)
      } else {
        Err(Blake3SubtreeError::InvalidMerge)
      }
    );
    match self.tree.merge_root_xof(left, right) {
      Ok(mut reader) => {
        assert!(is_root);
        let mut expected = vec![0; self.output_len];
        merge_subtrees_root_xof(bytes[0], bytes[1], self.mode).fill(&mut expected);
        let mut output = vec![0xa5; self.output_len];
        reader.squeeze(&mut output);
        assert_eq!(output, expected);
      }
      Err(error) => assert_eq!((error, is_root), (Blake3SubtreeError::InvalidMerge, false)),
    }
  }

  /// Merge the chunks of a message in pairs, after one change of the children or of the outputs.
  fn merge_level(&self, pairs: usize, change: u8, position: usize) {
    let child = |tree: &Blake3Tree, index: u64| {
      let bytes = *blake3::hash(&index.to_le_bytes()).as_bytes();
      tree
        .chaining_value(bytes, index.strict_mul(CHUNK), CHUNK)
        .expect("a chunk is a subtree")
    };
    let count = u64::try_from(pairs.strict_mul(2)).expect("the level is short");
    let mut children: Vec<_> = (0..count).map(|index| child(&self.tree, index)).collect();
    let mut outputs = vec![child(&self.tree, 1); pairs];
    let position = position.checked_rem(children.len()).unwrap_or(0);
    let error = match change % 6 {
      1 => {
        children.push(child(&self.tree, count));
        Some(Blake3SubtreeError::OddChildCount)
      }
      2 => {
        outputs.push(child(&self.tree, 1));
        Some(Blake3SubtreeError::OutputLengthMismatch)
      }
      3 if pairs != 0 => {
        children.swap(position, position ^ 1);
        Some(Blake3SubtreeError::InvalidMerge)
      }
      4 if pairs != 0 => {
        let other = match self.mode {
          Mode::Hash => Blake3Tree::keyed(&[0; 32]),
          _ => Blake3Tree::new(),
        };
        children[position] = child(&other, position as u64);
        Some(Blake3SubtreeError::ModeMismatch)
      }
      _ => None,
    };
    let unchanged = outputs.clone();
    assert_eq!(self.tree.merge_level(&children, &mut outputs).err(), error);
    let expected: Vec<_> = match error {
      Some(_) => unchanged
        .iter()
        .map(|value| (*value.as_bytes(), value.input_offset(), value.len()))
        .collect(),
      None => (0..)
        .zip(children.as_chunks::<2>().0)
        .map(|(index, [left, right]): (u64, _)| {
          let bytes = merge_subtrees_non_root(left.as_bytes(), right.as_bytes(), self.mode);
          (bytes, index.strict_mul(2 * CHUNK), 2 * CHUNK)
        })
        .collect(),
    };
    let outputs: Vec<_> = outputs
      .iter()
      .map(|value| (*value.as_bytes(), value.input_offset(), value.len()))
      .collect();
    assert_eq!(outputs, expected);
  }
}
