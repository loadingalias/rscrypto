---
"rscrypto" = "patch"
---

The [v0.16 development survey](https://github.com/loadingalias/rscrypto/blob/v0.16.0/benchmark_results/OVERVIEW.md#ratios-by-operation) lists 933 medians that missed the 3% target across 11,296 comparisons. In 884 cases the full ratio interval fell below 0.97. The other 49 missed the target on the median alone. The December 25 survey predates stack cleanup, MAC verification changes, RSA changes, caller-owned keys, certificate error handling and the Internet checksum. The separate TLS first-flight and verification checks give no performance ranking.
