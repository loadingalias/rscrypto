---
"rscrypto" = "patch"
---

On Apple platforms, `os-entropy` reads `CCRandomGenerateBytes` in place of `getentropy`, because the App Store refuses `getentropy` on iOS, tvOS, watchOS, and visionOS. `EntropyError::raw_os_error` gives the CommonCrypto status there.
