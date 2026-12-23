---
"rscrypto" = "patch"
---

AEAD gather encryption, segmented decryption, and the calls into uninitialized output no longer turn Arm data-independent timing (DIT) on and off for each call. The in-place calls never did. To use DIT, hold one `traits::ct::with_data_independent_timing` scope around the calls.
