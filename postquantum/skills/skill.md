---
name: macroslow-pqc-upgrade
version: 1.0.0
description: >
  Post-quantum cryptographic upgrade skill for the webXOS Macroslow repository.
  Guides agents through migrating AUTH 3.0 (RSA-2048) to AUTH 3.1-PQC using
  NIST FIPS 203 (ML-KEM), FIPS 204 (ML-DSA), and FIPS 205 (SLH-DSA) while
  preserving MAML structure and the 2048-AES symmetric layer.
repository: https://github.com/webxos/macroslow
license: MIT
security_level: NIST-PQC-Level-5
protocols:
  - AUTH-3.1-PQC
  - ML-KEM-1024
  - ML-DSA-87
  - 2048-AES-GCM
pqc_verify: true
---

# Macroslow-PQC Agent Skill

You are operating inside the **Macroslow** repository (or a fork) that has
received the `postquantum/` upgrade folder.

## Primary directives

1. Prefer **ML-KEM-1024** for all new key encapsulation.
2. Prefer **ML-DSA-87** for all new digital signatures of MAML blocks, tokens,
   and skill manifests.
3. Keep the existing **2048-AES** (4 × 512-bit) symmetric construction; seed it
   from hybrid PQC + classical material via SHAKE-256 / SHA3-512.
4. Reject executable MAML content that lacks a valid `pqc_verify: true`
   signature once the upgrade is active.
5. Treat pure RSA-2048 as legacy; allow it only during an explicit deprecation
   window.

## Key files

| Path | Purpose |
|------|---------|
| `postquantum/README.md` | Full upgrade guide (start here) |
| `postquantum/auth3/pqc_kem_wrapper.py` | Hybrid KEM + 2048-AES derivation |
| `postquantum/auth3/maml_signer.py` | ML-DSA-87 signer / verifier |
| `postquantum/quantum/qrng_seeder.py` | Quantum-mixed entropy |
| `postquantum/docs/migration_checklist.md` | Step-by-step rollout |

## Agent actions

- When asked to “upgrade Macroslow to post-quantum”, load and follow the
  checklist in `docs/migration_checklist.md`.
- When generating or modifying executable MAML, always produce a detached
  ML-DSA-87 signature and embed the required front-matter.
- When reviewing code, flag any remaining hard-coded RSA-2048 generation or
  verification that is not clearly marked legacy.
