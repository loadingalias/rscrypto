# RSA keys of odd lengths

These two project-generated PKCS #8 keys have moduli of 2050 and 2114 bits and the public exponent 65537.
They are test data only. They are covered by rscrypto's `Apache-2.0` license and have no external retrieval source.
OpenSSL 4.1.1 generated each one on 2026-12-26 with this command:

```sh
openssl genpkey -quiet -algorithm RSA -pkeyopt rsa_keygen_bits:2050 -outform DER -out rsa2050_pkcs8.der
```

The RSA fuzz targets use them, because the other test keys have moduli of 2048, 3072, and 4096 bits:

- The two factors of the 2050-bit modulus have more limbs together than the modulus.
- The first byte of each modulus has unused bits.

Verify the files from this directory with `shasum -a 256 -c SHA256SUMS`.
