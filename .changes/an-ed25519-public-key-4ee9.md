---
"rscrypto" = "patch"
---

An Ed25519 public key that a secret key derives holds only affine coordinates. Before, it kept the projective coordinates of the scalar multiplication. They can show bits of the secret scalar to code that reads the memory of the public key. Encoded keys and signatures stay the same.
