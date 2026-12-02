# Compliance Mapping — NIST PQC Standards

Macroslow-PQC targets the following Federal Information Processing Standards:

| FIPS | Algorithm | Former Name | Role in Macroslow |
|------|-----------|-------------|-------------------|
| **FIPS 203** | ML-KEM | CRYSTALS-Kyber | Key encapsulation (hybrid with X25519) |
| **FIPS 204** | ML-DSA | CRYSTALS-Dilithium | Primary digital signatures for AUTH 3.1 & MAML |
| **FIPS 205** | SLH-DSA | SPHINCS+ | Stateless hash-based fallback for long-term archival (`/law`, `/bio`) |

## Parameter sets used by this guide

- **ML-KEM-1024** — NIST Category 5 / CNSA 2.0 high tier
- **ML-DSA-87** — NIST Category 5 / CNSA 2.0 high tier
- **SLH-DSA-SHAKE-256f** (or equivalent) — recommended for archival roots

## CNSA 2.0 readiness

The National Security Agency’s Commercial National Security Algorithm Suite 2.0
requires ML-KEM-1024 and ML-DSA-87 (or stronger) for national-security systems.
The parameters chosen in `postquantum/` satisfy this requirement.

## Symmetric layer

The existing Macroslow **2048-AES** construction (4 × 512-bit cores) is retained.
When seeded from hybrid ML-KEM + classical material via SHAKE-256 / SHA3-512 it
provides ≥ 256-bit post-quantum security against Grover’s algorithm.

## References

- NIST FIPS 203, 204, 205 (final, August 2024)
- CNSA 2.0 algorithm requirements
- Open Quantum Safe project (liboqs / liboqs-python)
