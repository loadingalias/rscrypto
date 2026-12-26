use rscrypto::{
  Pbkdf2Sha256, Pbkdf2Sha512, VerificationError,
  auth::{Pbkdf2Error, Pbkdf2Params, Pbkdf2VerifyPolicy},
};
use rscrypto_fuzz::{BitMutation, FuzzInput, some_or_return};

/// The functions that return an array fill more than one block of each hash.
const ARRAY_LEN: usize = 65;

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [
    hash,
    output_len,
    iterations,
    min_iterations,
    max_iterations,
    min_salt_len,
    change,
  ] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let (password, salt) = some_or_return!(input.split_rest());
  let case = Case {
    password,
    salt,
    output_len: usize::from(output_len % 130),
    iterations: u32::from(iterations % 33),
    policy: Pbkdf2VerifyPolicy::new(u32::from(min_iterations % 33), usize::from(min_salt_len % 33)),
    max_iterations: u32::from(max_iterations),
    mutation,
    change,
  };
  if hash % 2 == 0 { sha256(&case) } else { sha512(&case) }
}

struct Case<'a> {
  password: &'a [u8],
  salt: &'a [u8],
  output_len: usize,
  iterations: u32,
  policy: Pbkdf2VerifyPolicy,
  max_iterations: u32,
  mutation: BitMutation,
  change: u8,
}

macro_rules! target {
  ($name:ident, $pbkdf2:ident, $hash:ty) => {
    fn $name(case: &Case<'_>) {
      let Case {
        password,
        salt,
        output_len,
        iterations,
        policy,
        max_iterations,
        ..
      } = *case;
      let oracle = |len| {
        let mut output = vec![0; len];
        pbkdf2::pbkdf2_hmac::<$hash>(password, salt, iterations, &mut output);
        output
      };
      let state = $pbkdf2::new(password);

      let params = Pbkdf2Params::new_primitive(salt, iterations);
      let expected = if iterations == 0 {
        Err(Pbkdf2Error::InvalidIterations)
      } else {
        Ok(())
      };
      let mut output = [(); 4].map(|()| vec![0; output_len]);
      let [a, b, c, d] = &mut output;
      let results = [
        state.derive(salt, iterations, a),
        $pbkdf2::derive_key_primitive(password, salt, iterations, b),
        params.and_then(|params| state.derive_with_params(params, c)),
        params.and_then(|params| $pbkdf2::derive_key_with_params(password, params, d)),
      ];
      assert_eq!(results, [expected; 4]);
      let arrays = [
        state.derive_array(salt, iterations),
        $pbkdf2::derive_key_array_primitive(password, salt, iterations),
        params.and_then(|params| state.derive_array_with_params(params)),
        params.and_then(|params| $pbkdf2::derive_key_array_with_params(password, params)),
      ];
      match expected {
        Ok(()) => {
          assert_eq!(output, [(); 4].map(|()| oracle(output_len)));
          assert_eq!(
            arrays,
            [Ok::<[u8; ARRAY_LEN], _>(oracle(ARRAY_LEN).try_into().expect("the length is equal")); 4]
          );
        }
        Err(error) => assert_eq!(arrays, [Err(error); 4]),
      }

      // A policy has three limits. The number of output blocks multiplies the work of a verification.
      let lower = match iterations {
        0 => Err(Pbkdf2Error::InvalidIterations),
        _ if iterations < policy.min_iterations => Err(Pbkdf2Error::WeakIterations),
        _ if salt.len() < policy.min_salt_len => Err(Pbkdf2Error::SaltTooShort),
        _ => params,
      };
      let bounded = lower.and_then(|params| {
        if iterations > max_iterations {
          Err(Pbkdf2Error::ExcessiveIterations)
        } else {
          Ok(params)
        }
      });
      assert_eq!($pbkdf2::params_with_policy(salt, iterations, &policy), lower);
      assert_eq!(
        $pbkdf2::params_with_policy_bounded(salt, iterations, &policy, max_iterations),
        bounded
      );
      if let Ok(params) = params {
        assert_eq!(policy.allows(&params), lower.is_ok());
        assert_eq!(policy.allows_bounded(&params, max_iterations), bounded.is_ok());
      }

      let mut verifier = oracle(output_len);
      case.mutation.change_any(case.change, salt, &mut verifier);
      let verdict = |is_valid: bool| is_valid.then_some(()).ok_or(VerificationError::new());
      let is_genuine = iterations != 0 && !verifier.is_empty() && verifier == oracle(verifier.len());
      assert_eq!(state.verify_primitive(salt, iterations, &verifier), verdict(is_genuine));
      assert_eq!(
        $pbkdf2::verify_password_primitive(password, salt, iterations, &verifier),
        verdict(is_genuine)
      );
      let blocks = verifier.len().div_ceil($pbkdf2::OUTPUT_SIZE);
      let is_bounded =
        bounded.is_ok() && u32::try_from(blocks).is_ok_and(|blocks| blocks.strict_mul(iterations) <= max_iterations);
      assert_eq!(
        state.verify_with_policy_bounded(salt, iterations, &verifier, &policy, max_iterations),
        verdict(is_genuine && is_bounded)
      );
      assert_eq!(
        $pbkdf2::verify_password_with_policy_bounded(password, salt, iterations, &verifier, &policy, max_iterations),
        verdict(is_genuine && is_bounded)
      );

      // The default policy refuses few iterations, and it refuses the work of very many iterations before it starts.
      let weak = if iterations == 0 {
        Pbkdf2Error::InvalidIterations
      } else {
        Pbkdf2Error::WeakIterations
      };
      assert_eq!(
        $pbkdf2::derive_key(password, salt, iterations, &mut output[0]),
        Err(weak)
      );
      assert_eq!(
        $pbkdf2::derive_key_array::<ARRAY_LEN>(password, salt, iterations),
        Err(weak)
      );
      for iterations in [iterations, u32::MAX.strict_sub(iterations)] {
        assert_eq!(state.verify(salt, iterations, &verifier), verdict(false));
        assert_eq!(
          $pbkdf2::verify_password(password, salt, iterations, &verifier),
          verdict(false)
        );
      }
    }
  };
}

target!(sha256, Pbkdf2Sha256, sha2::Sha256);
target!(sha512, Pbkdf2Sha512, sha2::Sha512);
