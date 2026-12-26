use argon2::{
  Algorithm, Argon2, AssociatedData, ParamsBuilder, Version,
  password_hash::phc::{ParamsString, PasswordHash},
};
use rscrypto::{
  Argon2Block, Argon2Context, Argon2Error, Argon2Params, Argon2VerificationLimits, Argon2idPassword, PasswordHashError,
  PasswordStatus, ScryptBlock, ScryptError, ScryptParams, ScryptPassword, ScryptVerificationLimits, VerificationError,
};
use rscrypto_fuzz::{BitMutation, FuzzInput, pad_salt_to, some_or_return};

/// The lengths of a new salt and of each verifier.
const SALT_LEN: usize = 16;
const OUTPUT_LEN: usize = 32;

type Costs = [u32; 3];
type Verdict = Result<PasswordStatus, VerificationError>;

/// The oracle encodes the record that rscrypto must generate. It also judges each record that rscrypto verifies.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [scheme, kind, salt_len, output_len, memory_blocks, entropy, change] = some_or_return!(input.bytes());
  let generation = some_or_return!(input.bytes());
  let limit = some_or_return!(input.bytes());
  let stored = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let (password, noise) = some_or_return!(input.split_rest());
  let case = Case {
    password,
    noise,
    salt: pad_salt_to(noise, salt_len),
    kind,
    salt_len: usize::from(salt_len % 65),
    output_len: if output_len % 2 == 0 {
      OUTPUT_LEN
    } else {
      usize::from(output_len / 2 % 65)
    },
    memory_blocks: usize::from(memory_blocks),
    has_entropy: entropy % 4 != 3,
    mutation,
    change,
  };
  let costs = [generation, limit, stored];
  if scheme % 2 == 0 {
    case.argon2id(costs)
  } else {
    case.scrypt(costs)
  }
}

/// Derives an output from a salt, or gives `false` for an input that the oracle refuses.
type Derive<'a> = &'a dyn Fn(Costs, &[u8], &mut [u8]) -> bool;

/// The rules of one kind of record.
struct Format<'a> {
  /// The algorithm and the version.
  prefix: &'static str,
  names: [&'static str; 3],
  /// Memory blocks, work, and lanes: the resources that a verifier limits.
  usage: fn(Costs) -> Option<[u64; 3]>,
  derive: Derive<'a>,
}

impl Format<'_> {
  /// The one permitted encoding of a record. The salt and the verifier can have wrong lengths.
  fn encode(&self, prefix: &str, [x, y, z]: Costs, salt: &[u8], output: &[u8]) -> String {
    let [a, b, c] = self.names;
    let [salt, output] = [salt, output].map(|bytes| {
      let mut params = ParamsString::new();
      params.add_b64_bytes("b64", bytes).expect("the bytes are short");
      params.as_str().trim_start_matches("b64=").to_owned()
    });
    format!("{prefix}{a}={x},{b}={y},{c}={z}${salt}${output}")
  }

  /// A verifier with the limits of the profile `limit` admits `costs`.
  fn admits(&self, limit: Costs, costs: Costs) -> bool {
    let limit = (self.usage)(limit).expect("the profile is valid");
    (self.usage)(costs).is_some_and(|usage| usage.iter().zip(&limit).all(|(usage, limit)| usage <= limit))
  }

  /// Judge a text with the parser and the derivation of the oracle. Return the costs and the length of the salt.
  fn open(&self, limit: Costs, text: &str) -> Option<(Costs, usize)> {
    let record = PasswordHash::new(text).ok()?;
    let [a, b, c] = self.names.map(|name| record.params.get_decimal(name));
    let (costs, salt, output) = ([a?, b?, c?], record.salt?, record.hash?);
    let mut expected = [0; OUTPUT_LEN];
    let is_valid = text == self.encode(self.prefix, costs, &salt, output.as_bytes())
      && self.admits(limit, costs)
      && (self.derive)(costs, &salt, &mut expected)
      && output.as_bytes() == expected;
    is_valid.then_some((costs, salt.len()))
  }
}

struct Case<'a> {
  password: &'a [u8],
  noise: &'a [u8],
  salt: [u8; 64],
  /// Selects the prefix of the stored record, and the context of Argon2.
  kind: u8,
  salt_len: usize,
  output_len: usize,
  memory_blocks: usize,
  has_entropy: bool,
  mutation: BitMutation,
  change: u8,
}

impl Case<'_> {
  fn argon2id(&self, costs: [[u8; 3]; 3]) {
    let [generation, limit, stored] = costs.map(|[m, t, p]| {
      let lanes = u32::from(p % 4).strict_add(1);
      let memory = lanes.strict_mul(8).strict_add(u32::from(m % 32));
      [memory, u32::from(t % 3).strict_add(1), lanes]
    });
    let params = |[m, t, p]: Costs| Argon2Params::new(m, t, p).expect("the costs are valid");

    // The secret and the associated data are not part of a record.
    let context = if self.kind / 4 % 2 == 0 { &[] } else { self.noise };
    let (associated, secret) = context.split_at(context.len().min(AssociatedData::MAX_LEN));
    let argon2 = |algorithm, version, secret, associated, [m, t, p]: Costs, salt: &[u8], out: &mut [u8]| {
      let mut params = ParamsBuilder::new();
      params.m_cost(m).t_cost(t).p_cost(p).output_len(out.len());
      params.data(AssociatedData::new(associated)?);
      Argon2::new_with_secret(secret, algorithm, version, params.build()?)?.hash_password_into(self.password, salt, out)
    };
    let format = |derive| Format {
      prefix: "$argon2id$v=19$",
      names: ["m", "t", "p"],
      // RFC 9106 section 3.2.
      usage: |[m, t, p]| {
        let group = u64::from(p).strict_mul(4);
        let blocks = u64::from(m).checked_div(group)?.strict_mul(group);
        Some([blocks, blocks.strict_mul(u64::from(t)), u64::from(p)])
      },
      derive,
    };

    let derive = |costs, salt: &[u8], out: &mut [u8]| {
      argon2(Algorithm::Argon2id, Version::V0x13, &[], &[], costs, salt, out).is_ok()
    };
    let without_context = format(&derive);
    let policy = if limit == generation {
      Argon2idPassword::new(params(generation))
    } else {
      Argon2idPassword::with_limits(params(generation), Argon2VerificationLimits::for_profile(params(limit)))
    };
    if !without_context.admits(limit, generation) {
      assert_eq!(policy, Err(Argon2Error::VerificationLimitTooLow));
      return;
    }
    let policy = policy.expect("the limits admit the profile");
    let record = policy.hash_password_with(self.password, |salt| self.fill(salt));
    assert_eq!(record, self.generate(&without_context, generation));

    // A record of another algorithm or version has a correct verifier.
    let (prefix, algorithm, version) = match self.kind % 4 {
      0 => ("$argon2id$v=19$", Algorithm::Argon2id, Version::V0x13),
      1 => ("$argon2id$v=16$", Algorithm::Argon2id, Version::V0x10),
      2 => ("$argon2i$v=19$", Algorithm::Argon2i, Version::V0x13),
      _ => ("$argon2d$v=19$", Algorithm::Argon2d, Version::V0x13),
    };
    let mut output = vec![0; self.output_len];
    let salt = &self.salt[..self.salt_len];
    let is_derived = argon2(algorithm, version, secret, associated, stored, salt, &mut output).is_ok();
    assert_eq!(is_derived, salt.len() >= 8 && output.len() >= 4);

    let derive = |costs, salt: &[u8], out: &mut [u8]| {
      argon2(
        Algorithm::Argon2id,
        Version::V0x13,
        secret,
        associated,
        costs,
        salt,
        out,
      )
      .is_ok()
    };
    let format = format(&derive);
    let record = format.encode(prefix, stored, salt, &output);
    let context = (!context.is_empty()).then(|| Argon2Context::new(secret, associated));
    self.verify(&format, generation, limit, record, |text| {
      let mut memory = vec![Argon2Block::ZERO; self.memory_blocks];
      match context {
        Some(context) => [
          policy.verify_password_with_context(self.password, text, context),
          policy.verify_password_with_context_and_memory(self.password, text, context, &mut memory),
        ],
        None => [
          policy.verify_password(self.password, text),
          policy.verify_password_with_memory(self.password, text, &mut memory),
        ],
      }
    });
  }

  fn scrypt(&self, costs: [[u8; 3]; 3]) {
    let [generation, limit, stored] = costs.map(|costs| costs.map(|cost| u32::from(cost % 4).strict_add(1)));
    let params = |[log_n, r, p]: Costs| {
      let log_n = u8::try_from(log_n).expect("the cost is small");
      ScryptParams::new(log_n, r, p).expect("the costs are valid")
    };
    let derive = |[log_n, r, p]: Costs, salt: &[u8], out: &mut [u8]| {
      let params = u8::try_from(log_n)
        .ok()
        .and_then(|log_n| scrypt::Params::new(log_n, r, p).ok());
      params.is_some_and(|params| scrypt::scrypt(self.password, salt, &params, out).is_ok())
    };
    let format = Format {
      prefix: "$scrypt$",
      names: ["ln", "r", "p"],
      // RFC 7914 section 2: `N` blocks of the large array, two copies of `p` blocks, and one block of scratch.
      usage: |[log_n, r, p]| {
        let [n, r, p] = [1u64.checked_shl(log_n)?, u64::from(r), u64::from(p)];
        let blocks = n
          .checked_add(p.strict_mul(2).strict_add(1))?
          .checked_mul(r.strict_mul(2))?;
        Some([blocks, n.checked_mul(r)?.checked_mul(p)?, 0])
      },
      derive: &derive,
    };

    let policy = if limit == generation {
      ScryptPassword::new(params(generation))
    } else {
      ScryptPassword::with_limits(params(generation), ScryptVerificationLimits::for_profile(params(limit)))
    };
    if !format.admits(limit, generation) {
      assert_eq!(policy, Err(ScryptError::VerificationLimitTooLow));
      return;
    }
    let policy = policy.expect("the limits admit the profile");
    let record = policy.hash_password_with(self.password, |salt| self.fill(salt));
    assert_eq!(record, self.generate(&format, generation));

    let mut output = vec![0; self.output_len];
    let salt = &self.salt[..self.salt_len];
    assert_eq!(derive(stored, salt, &mut output), !output.is_empty());
    let prefix = ["$scrypt$", "$scrypt$v=19$"][usize::from(self.kind % 2)];
    let record = format.encode(prefix, stored, salt, &output);
    self.verify(&format, generation, limit, record, |text| {
      let mut memory = vec![ScryptBlock::ZERO; self.memory_blocks];
      [
        policy.verify_password(self.password, text),
        policy.verify_password_with_memory(self.password, text, &mut memory),
      ]
    });
  }

  fn fill(&self, salt: &mut [u8]) -> Result<(), &'static str> {
    salt.copy_from_slice(&self.salt[..SALT_LEN]);
    self.has_entropy.then_some(()).ok_or("no entropy")
  }

  /// The record that rscrypto must generate.
  fn generate<E>(&self, format: &Format<'_>, costs: Costs) -> Result<String, PasswordHashError<&'static str, E>> {
    let mut salt = [0; SALT_LEN];
    self.fill(&mut salt).map_err(PasswordHashError::Entropy)?;
    let mut output = [0; OUTPUT_LEN];
    assert!(
      (format.derive)(costs, &salt, &mut output),
      "the oracle accepts the input"
    );
    Ok(format.encode(format.prefix, costs, &salt, &output))
  }

  /// Verify a stored record after one change of its text, with owned memory and with memory of the caller.
  fn verify(
    &self,
    format: &Format<'_>,
    generation: Costs,
    limit: Costs,
    record: String,
    verdicts: impl Fn(&str) -> [Verdict; 2],
  ) {
    let mut text = record.into_bytes();
    self.mutation.change_any(self.change, self.noise, &mut text);
    let text = String::from_utf8_lossy(&text);
    let opened = format.open(limit, &text);
    let expected = opened.map(|record| {
      let is_current = record == (generation, SALT_LEN);
      if is_current {
        PasswordStatus::Current
      } else {
        PasswordStatus::NeedsRehash
      }
    });
    let needed = opened
      .and_then(|(costs, _)| (format.usage)(costs))
      .map_or(0, |[blocks, ..]| blocks);
    let has_memory = usize::try_from(needed).is_ok_and(|needed| needed <= self.memory_blocks);
    let expected = [expected, expected.filter(|_| has_memory)].map(|status| status.ok_or(VerificationError::new()));
    assert_eq!(verdicts(&text), expected, "{text}");
  }
}
