---
"rscrypto" = "patch"
---

SHA-384, SHA-512, and SHA-512/256 are correct on x86-64 processors with the SHA-512 instructions, for example Intel Arrow Lake-S and Lunar Lake. Each release from 0.1.0 to 0.16.0 used an incorrect word order there and gave wrong digests. HMAC, HKDF, PBKDF2, Ed25519, P-384, and RSA with these hashes were also wrong, so valid certificate signatures failed.
Values that such a processor made with an earlier release do not match the new ones. Make these digests, tags, derived keys, Ed25519 public keys, and signatures again.
