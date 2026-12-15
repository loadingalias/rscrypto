---
"rscrypto" = "patch"
---

The [v0.15 benchmark record](https://github.com/loadingalias/rscrypto/blob/v0.15.0/benchmark_results/OVERVIEW.md#ratios-by-operation) lists all 1,165 medians that missed the 3% target across five platforms. In 1,113 of 11,186 comparisons, the full ratio interval fell below 0.97. Another 52 missed the target on the median alone. During v0.15 development, BLAKE3 losses fell from 825 to 75. TLS 1.3 handshake losses rose from 39 to 55.
