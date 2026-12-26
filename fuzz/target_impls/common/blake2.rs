/// Compare one digest length with the oracle: with an optional key, and also with a salt and a personalization.
macro_rules! check_digest {
  ($digest:ident, $build:ident, $hash:ident, $case:expr, $params:expr, $oracle:ident) => {{
    let (key, message, cuts) = $case;
    let expected = $oracle([&[], &[]]);
    let (digest, hasher) = match key {
      Some(key) => ($digest::keyed_digest(key, message), $digest::new_keyed(key)),
      None => ($digest::digest(message), $digest::new()),
    };
    assert_eq!(&digest[..], expected);
    assert_stream(hasher, message, cuts, &expected);

    let (params, [salt, personal]) = $params;
    let expected = $oracle([salt, personal]);
    assert_eq!(&params.$hash(message)[..], expected);
    assert_stream(params.$build(), message, cuts, &expected);
  }};
}
