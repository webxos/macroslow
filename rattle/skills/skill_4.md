# `SKILL.md` — MAML Post-Quantum Rattle Verifier

## Frontmatter

```yaml
---
name: maml-pqc-rattle-verifier
description: >
  Post-quantum verification skill for .maml.md workflows using Rattle.
  Combines ML-DSA-87 signature verification with AnTT proof checking
  so every executable block carries both provenance and mathematical
  correctness. Use when a .maml.md file declares pqc_verify: true and
  formal_verify: true, or when an agent must verify a sealed bundle
  before execution.
---
```

## What This Skill Does

The `postquantum/` folder in `webxos/macroslow` upgrades MAML from classical RSA-2048 to NIST-PQC-Level-5: **ML-DSA-87** for signatures, **ML-KEM-1024** for key encapsulation, and **SHA3-512/SHAKE-256** for hashing . It introduces the `pqc_verify: true` frontmatter flag so MCP servers and agent harnesses reject any payload that fails signature verification .

Rattle adds a second, independent guarantee: **AnTT proof checking** of the code's contract before execution . This skill combines both layers. A `.maml.md` block that passes only signature verification is **provenance-checked**. A block that passes both is **provenance-checked and correctness-checked**.

## The Two-Layer Verification Model

```
.maml.md file
├── Frontmatter
│   ├── pqc_verify: true      → ML-DSA-87 signature check
│   ├── pqc_alg: ML-DSA-87
│   ├── formal_verify: true   → AnTT proof check
│   ├── proof_engine: antt
│   └── target_arch: x86_64-linux
├── maml:exec block           → signed, not proof-checked
└── maml:exec:rattle block    → signed AND proof-checked
```

**Signature layer (ML-DSA-87):** Proves *who* authored the payload and that it has not been tampered with. ML-DSA-87 is the NIST FIPS-204 Level 5 parameter set, the only ML-DSA variant approved for CNSA 2.0 . Signature size: 4,627 bytes. Public key: 2,592 bytes .

**Proof layer (AnTT):** Proves *what* the code does relative to its `requires`/`ensures` contract, down to x86-64 machine bytes . The compiler turns contracts into proof obligations; the build fails unless every proof checks .

## When to Use This Skill

Activate when:

- A `.maml.md` file declares `pqc_verify: true` and `formal_verify: true`
- A sealed bundle must be verified before execution
- An agent is asked to "verify PQC signature," "check proof," or "seal a MAML block"
- A `maml:exec:rattle` block must be proven and signed

Do **not** use this skill for ordinary `maml:exec` blocks that carry only a signature. Those are provenance-checked but not correctness-checked.

## Prerequisites

Confirm before starting:

1. `maml_signer.py` is available (ML-DSA-87 signing and verification) 
2. Rattle toolchain is built and pinned (4–6 hour bootstrap on 12 cores / 32 GiB) 
3. `antt` library is available for proof checking 
4. Target is **x86-64 Linux** (Rattle's only supported target) 
5. ML-DSA-87 public key is available for verification

## Step 1 — Verify the PQC Signature

Before any proof work, confirm the file's integrity.

### What to check

| Field | Expected Value |
|-------|----------------|
| `pqc_verify` | `true` |
| `pqc_alg` | `ML-DSA-87` |
| Signature file | Present and detached |
| Signature size | 4,627 bytes  |

### Procedure

1. **Canonicalize** the file content: normalize line endings, sort metadata keys, prepend a domain-separation context string such as `macroslow-maml-pqc-v1`.
2. **Hash** the canonical stream with SHAKE-256 (the PQC hashing layer) .
3. **Verify** the detached ML-DSA-87 signature against the hash using `maml_signer.py`.
4. **Reject** the file if verification fails. Do not proceed to proof checking.

### What this proves

The file has not been altered since signing, and it was signed by the holder of the ML-DSA-87 secret key. It does **not** prove the code is correct.

## Step 2 — Verify the AnTT Proof

With the signature confirmed, check that the `maml:exec:rattle` block's contract is proved.

### What to check

| Field | Expected Value |
|-------|----------------|
| `formal_verify` | `true` |
| `proof_engine` | `antt` |
| `target_arch` | `x86_64-linux` |
| Proof record | Present and non-empty |
| Open goals | Zero |
| Axioms used | None (for `#[total]` functions) |

### Procedure

1. **Extract** the `requires` and `ensures` clauses from the `maml:exec:rattle` block.
2. **Compute** the contract hash (SHA-256 of contract text only).
3. **Compare** the contract hash to `source_hash` in the sealed bundle's `contract.json`. If they differ, **reject**.
4. **Inspect** `proof_record.antt`:
   - Confirm it contains proof terms for every goal listed
   - Confirm no axioms were used for `#[total]` or `#[never_panics]` functions
   - Confirm the checker mode was **verdict** (not incremental `.dev`)
5. **Verify** the `target_arch` matches the execution environment. If not, **reject**.

### What this proves

The implementation satisfies the contract under the stated assumptions. The contract the human approved is the contract that was proved. The proof was produced by a verdict build, not a trial build .

## Step 3 — Verify the Seal

Both layers must pass before execution.

### The sealed bundle structure

```
sealed_block/
├── source.maml.md          # signed with ML-DSA-87
├── contract.json           # requires/ensures, source_hash
├── proof_record.antt       # AnTT proof terms, goals, checker version
├── binary.x86_64-linux     # verified executable
└── signature.mldsa87       # detached signature (4,627 bytes)
```

### Verification sequence

| Order | Check | If Fail |
|-------|-------|---------|
| 1 | ML-DSA-87 signature over canonical bundle | Reject |
| 2 | `source_hash` matches contract text | Reject |
| 3 | `proof_record` has zero open goals | Reject |
| 4 | No axioms used for `#[total]` | Reject |
| 5 | `target_arch` matches environment | Reject |
| 6 | Checker mode is `verdict` | Reject |

Only after all six checks pass may the gateway execute `binary.x86_64-linux`.

## Forbidden Actions

You **MUST NOT**:

1. **Skip signature verification** because the proof passed. A proof without provenance is an unsigned artifact.
2. **Skip proof verification** because the signature passed. A signature without proof is signed but unverified code.
3. **Accept an incremental `.dev` build** as a verdict. `.dev` rechecks only what changed; the verdict build verifies the whole program .
4. **Accept a bundle with axioms** for a `#[total]` function. An axiom is an unproven assumption.
5. **Execute a binary whose `target_arch` does not match** the environment. Rattle's model covers x86-64 Linux only .
6. **Use a shared Bazel or AnTT cache** across trust boundaries. The threat model explicitly forbids it .
7. **Modify the contract** to make a proof succeed. The contract hash comparison detects this.

## PQC-Specific Gotchas

**ML-DSA-87 signatures are large.** At 4,627 bytes each, sealing many small blocks accumulates overhead . Seal at the block level, not the file level.

**ML-DSA-87 is the CNSA 2.0 requirement.** ML-DSA-65 is approved but will not be approved beyond 2030 in some jurisdictions . Use ML-DSA-87 for long-lived artifacts.

**The hedged variant is preferred.** Where possible, use hedged ML-DSA signing (randomized) rather than deterministic, for side-channel protection .

**SHAKE-256 is the hashing layer.** The PQC upgrade uses SHA3-512/SHAKE-256 for hashing and KDF . Do not use SHA-256 for PQC-era artifacts.

**Rattle is not production-audited.** Rattle is a research preview, not security-audited, x86-64 Linux only, and not for untrusted code . The PQC layer does not change this. The combined skill is suitable for **sandboxed, MAML-gated workflows** where a failed verification is acceptable and a bypassed verification is not.

## Quick Reference: Verification Commands

```bash
# Verify ML-DSA-87 signature
maml_signer.py verify sealed_block/ --pubkey mldsa87_pubkey.bin

# Verify AnTT proof record (slow kernel recheck)
maml-rattle-compiler recheck sealed_block/proof_record.antt --slow-kernel

# Full bundle verification (signature + contract hash + proof record)
maml-pqc-verify sealed_block/ --pubkey mldsa87_pubkey.bin --arch x86_64-linux
```

## Reporting Failure

If verification fails, report:

- **Layer** that failed (Signature / Proof / Seal)
- **Bundle** identifier (`skill`, `fn_signature`, `contract_hash`)
- **Failure category**:
  - `SignatureInvalid` — ML-DSA-87 verification failed
  - `ContractMismatch` — `source_hash` does not match contract text
  - `ProofIncomplete` — open goals remain
  - `AxiomPresent` — axiom used for `#[total]` function
  - `ArchMismatch` — `target_arch` does not match environment
  - `CacheStale` — checker mode was incremental, not verdict

Do **not** execute the binary, seal a new bundle, or weaken the verification. A failed verification is an acceptable outcome. A **silently bypassed** verification is not.
