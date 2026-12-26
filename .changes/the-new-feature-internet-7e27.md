---
"rscrypto" = "patch"
---

The new feature `internet-checksum`, a part of `checksums`, adds `InternetChecksum`. It computes and checks the checksum of an IPv4 header, and computes the checksum of a UDP datagram over IPv4 and IPv6 (RFC 1071). Use it in a program that builds or reads whole packets.
