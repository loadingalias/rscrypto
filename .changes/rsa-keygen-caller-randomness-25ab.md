---
"rscrypto" = "major"
---

RSA key generation accepts caller randomness and works without `os-entropy`: `RsaPrivateKey::try_generate_with` takes the modulus size, a policy, and a closure that fills the 48-byte seed of the internal HMAC_DRBG.
`RsaKeyGenerationError` is now generic over the error of the random source, and `Random(error)` replaces `EntropyUnavailable`. `generate` and `generate_with_policy` return `RsaKeyGenerationError<EntropyError>`.
