---
"rscrypto" = "patch"
---

Secret copies that the code left uncleared are now cleared: the AES-GCM GHASH key-power chain and POLYVAL-domain hash key, the HMAC and PBKDF2 prefix states that the key schedule moved out of its frame, the PBKDF2-SHA256 one-iteration tail block, the padded Keccak state of the cSHAKE and SHAKE readers, the MGF1 digest blocks of RSA-OAEP and RSA-PSS, the Argon2 H' chain blocks and their BLAKE2b state, the ECDSA nonce and blinding HMAC blocks, and the XChaCha20-Poly1305 subkey and HChaCha20 state on every exit.
