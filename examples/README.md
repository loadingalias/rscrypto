# Examples

These programs show complete workflows.
One-call hashing, MAC, and checksum operations are in the API documentation.

Run them with the source revision that they come from.

Run every example with its minimum feature set:

```bash
just test-examples
```

## Workflows

| Example | Purpose | Features |
| --- | --- | --- |
| `aead_seal_open` | Seal and open a message with XChaCha20-Poly1305, associated data, and a random 192-bit nonce. | `alloc,xchacha20poly1305,os-entropy` |
| `argon2id_password_hashing` | Create a bounded Argon2id PHC record, then verify it in a reusable workspace from a caller-selected allocator. | `argon2,phc-strings,os-entropy` |
| `mldsa_sign_verify` | Generate ML-DSA-65 keys, sign with operating-system randomness and an explicit context, and verify. | `ml-dsa,os-entropy` |
| `slhdsa_update_verify` | Pin an SLH-DSA-SHA2-128s root key as an RFC 9909 SubjectPublicKeyInfo, sign an update manifest under a context, and verify it on the device side. | `slh-dsa,os-entropy` |
| `mlkem_encapsulation` | Generate ML-KEM-768 keys and confirm that encapsulation and decapsulation agree. | `ml-kem,os-entropy` |
| `ed25519_sign_verify` | Generate an Ed25519 keypair, sign a message, and verify the signature. | `ed25519,os-entropy` |
| `rsa_pss_verify` | Verify a packaged RSA-PSS/SHA-256 fixture. | `rsa` |
| `p384_ecdh` | Generate two ephemeral P-384 keys and confirm that both parties derive the same fixed-width ECC CDH output. | `p384-ecdh,os-entropy` |
| `p256_ecdh` | Generate two ephemeral P-256 keys and confirm that both parties derive the same fixed-width ECC CDH output. | `p256-ecdh,os-entropy` |
| `x25519_key_agreement` | Generate two X25519 keypairs and confirm that both parties derive the same raw secret. | `x25519,os-entropy` |
| `introspect` | Show platform capabilities and the selected CRC, SHA-256, and AEAD backends. | `crc32,sha2,chacha20poly1305` |

Run one example:

```bash
cargo run --example aead_seal_open --features alloc,xchacha20poly1305,os-entropy
```

Replace the example name and the feature list with the values from its row.

## Protocol notes

- P-256 ECDH, P-384 ECDH, and X25519 return raw shared secrets.
  A protocol must bind them to its transcript with a KDF.
  None of these operations authenticates the peer.
- ML-KEM encapsulation alone does not define a hybrid key-establishment protocol.
- Whole ML-DSA signing is not constant-time, and it needs tens of KiB of stack.
  See its [limits](../docs/mldsa.md#security-evidence-and-limits) and [stack use](../docs/mldsa.md#stack).
