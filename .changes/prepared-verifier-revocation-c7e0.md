---
"rscrypto-rustls" = "minor"
---

Prepared verifiers check certificate revocation lists. `PreparedServerVerifier::builder` and `PreparedClientVerifier::builder` take rustls's options: `with_crls`, `only_check_end_entity_revocation`, `allow_unknown_revocation_status`, and `enforce_revocation_expiration`. The client builder also takes `allow_unauthenticated`, `clear_root_hint_subjects`, and `add_root_hint_subjects`. A prepared verifier parses each list once. `with_algorithms` and `with_tls_signature_mapping` move from the verifiers to their builders.
