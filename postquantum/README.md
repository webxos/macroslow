```
▖  ▖▄▖▄▖▄▖▄▖▄▖▖ ▄▖▖  ▖
▛▖▞▌▌▌▌ ▙▘▌▌▚ ▌ ▌▌▌▞▖▌
▌▝ ▌▛▌▙▖▌▌▙▌▄▌▙▖▙▌▛ ▝▌
                      
```

# MACROSLOW-PQC: Post-Quantum Cryptographic Upgrade Guide

**Folder:** `postquantum/`  
**Target repo:** https://github.com/webxos/macroslow  
**MAML version:** 1.1.0  
**Security Level:** NIST-PQC-Level-5 (CNSA 2.0 ready)  
**License:** MIT  
**Author:** webXOS Architecture Team  

This folder upgrades Macroslow (`/auth3`, `/quantum`, `/skills`, `/law`) from classical **RSA-2048** asymmetric primitives to pure and hybrid **Post-Quantum Cryptography (PQC)** while preserving the existing **MAML (Markdown as a Medium Language)** structure and the **2048-AES** symmetric layer.

Because Shor’s algorithm breaks RSA-2048 on fault-tolerant quantum computers and Grover’s algorithm halves symmetric key security, full resilience requires upgrading key exchange, digital signatures, and symmetric entropy derivation simultaneously.

---

## Quick Start

```bash
# From the root of your macroslow clone
git clone https://github.com/webxos/macroslow.git
cd macroslow

# Copy this entire postquantum/ folder into the repo root
cp -r /path/to/postquantum .

# Install PQC stack (see Dockerfile.pqc or requirements-pqc.txt)
pip install -r postquantum/requirements-pqc.txt
```

Then follow the migration matrix and drop-in files below.

---

## 1. Cryptographic Migration Matrix

| Layer | Legacy Macroslow | Upgraded Macroslow-PQC | Quantum Threat Mitigated |
| :--- | :--- | :--- | :--- |
| **Key Encapsulation (KEM)** | RSA-2048 Key Transport | **ML-KEM-1024** (CRYSTALS-Kyber) + X25519 Hybrid | Shor’s Algorithm (Harvest Now, Decrypt Later) |
| **Digital Signatures** | RSA-2048 / ECDSA | **ML-DSA-87** (CRYSTALS-Dilithium) + **SLH-DSA** (SPHINCS+) | Forgery of MAML manifests & agent tokens |
| **Symmetric Encryption** | 2048-AES (4×512-bit cores) | **2048-AES-GCM** (HKDF-SHA3-512 seeded) | Grover’s Algorithm (maintains ≥256-bit post-quantum security) |
| **Hashing & KDF** | SHA-256 | **SHA3-512 / SHAKE-256** | Collision & preimage resistance |
| **Agent Auth (AUTH 3.0)** | OAuth 2.0 + RSA JWT | **AUTH 3.1-PQC** (Dilithium-signed MAML tokens) | Session hijacking & MCP spoofing |

**NIST Standards referenced:**
- FIPS 203 → ML-KEM
- FIPS 204 → ML-DSA
- FIPS 205 → SLH-DSA

---

## 2. Repository Layout (this folder)

```
postquantum/
├── README.md                          # This guide (MAML-compliant)
├── requirements-pqc.txt
├── Dockerfile.pqc
├── SKILL.md                           # Updated agent skill for PQC
├── auth3/
│   ├── pqc_kem_wrapper.py             # Hybrid ML-KEM-1024 + X25519
│   ├── maml_signer.py                 # ML-DSA-87 MAML block signer
│   └── auth31_pqc_notes.md            # Migration notes for AUTH 3.1
├── quantum/
│   └── qrng_seeder.py                 # Quantum entropy seeding
├── skills/
│   └── pqc_verify_flag.md             # Mandatory pqc_verify: true
├── law/
│   └── compliance_fips.md             # NIST FIPS 203/204/205 mapping
├── examples/
│   ├── hybrid_kem_demo.py
│   └── sign_maml_demo.py
└── docs/
    └── migration_checklist.md
```

---

## 3. Environment & liboqs Upgrade

See `Dockerfile.pqc` and `requirements-pqc.txt`.

Key packages:
- `liboqs-python` (or `oqs`) – Open Quantum Safe bindings
- `cryptography` ≥ 43 (or ≥ 48 for native ML-KEM/ML-DSA)
- `qiskit` + `qiskit-aer` for QRNG circuits
- `torch` (existing Macroslow dependency)

---

## 4. Core Upgrade Paths

### A. Hybrid Key Encapsulation (ML-KEM-1024 + 2048-AES)

File: `auth3/pqc_kem_wrapper.py`

Derives the 2048-AES master key (4 × 512-bit CUDA cores) from both a classical X25519 exchange **and** a NIST Level-5 ML-KEM-1024 shared secret using SHAKE-256. This defeats “Harvest Now, Decrypt Later” attacks while keeping defense-in-depth.

### B. Signing Executable MAML Workflows (ML-DSA-87)

File: `auth3/maml_signer.py`

Every executable `maml:exec` block should carry a detached **ML-DSA-87** (Dilithium5) signature in its metadata so autonomous agents can verify code integrity before execution.

### C. Quantum Entropy Seeding

File: `quantum/qrng_seeder.py`

Replaces pure `os.urandom` with a Qiskit circuit that mixes Hadamard measurements with OS entropy via SHA3-512.

---

## 5. Rollout Checklist

1. **`/auth3`** — Deprecate RSA-2048 key generators. Route all token issuance through ML-DSA-87 + ML-KEM-1024.
2. **`/skills`** — Add mandatory `pqc_verify: true` flag so MCP servers reject unsigned or classically-signed MAML payloads.
3. **`/law`** — Update compliance schemas to reference NIST FIPS 203 (ML-KEM), FIPS 204 (ML-DSA), and FIPS 205 (SLH-DSA), plus CNSA 2.0 timelines.
4. **Telemetry** — Expose Prometheus metrics for `pqc_kem_encap_duration_seconds` and `pqc_maml_sig_invalid_total`.

Full checklist lives in `docs/migration_checklist.md`.

---

## 6. Hardware Notes

- **NVIDIA Jetson Orin** — Prefer CUDA-accelerated AES cores; liboqs builds cleanly with OpenSSL 3.x.
- **x86_64** — Full ML-KEM/ML-DSA support via liboqs or native `cryptography`.
- **Air-gapped / edge** — Use SLH-DSA (SPHINCS+) as long-term archival fallback for `/law` and `/bio` manifests.

---

## 7. Next Steps / Extensions

- Add pure SLH-DSA fallback for long-lived archival signatures.
- Hybrid certificates (X25519MLKEM768 style) for TLS if you expose HTTP endpoints.
- Integrate with existing Macroslow multi-stage Dockerfiles (`Dockerfile.alchemist`, `Dockerfile.full`, etc.).

Drop this folder into your macroslow root, update the root `SKILL.md` / agent discovery, and begin the AUTH 3.1-PQC migration.

---

**MAML Frontmatter (for agents)**

```yaml
---
maml_version: "1.1.0"
title: "MACROSLOW-PQC: Post-Quantum Cryptographic Upgrade Guide"
author: "webXOS Architecture Team"
license: "MIT"
security_level: "NIST-PQC-Level-5"
protocols:
  - "AUTH-3.1-PQC"
  - "ML-KEM-1024"
  - "ML-DSA-87"
  - "2048-AES-GCM"
dependencies:
  - "liboqs-python>=0.10.0"
  - "cryptography>=43.0.0"
  - "qiskit>=1.2.0"
  - "torch>=2.4.0"
---
```

# SKILL.MD FOR AGENTS (AGENTS START HERE)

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

# LICENSE 

MIT and Open Sourced under github.com/webxos
