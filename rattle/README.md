# Page 1 of 10 — Introduction

## Integrating Rattle into `.maml.md`: A Compile-Time Verification Layer for Post-Quantum Signed Markdown

### 1. Purpose of This Guide

This ten-page guide documents how to integrate **Rattle**—Anthropic's open-source AnTT proof assistant and verified Rust-to-x86-64 compiler—into the `.maml.md` format used by the `webxos/macroslow` repository. The goal is to add **compile-time mathematical verification** on top of MAML's existing **cryptographic signature layer**, so that every executable block in a `.maml.md` file carries two independent guarantees:

1. **Provenance and integrity** — via ML-DSA-87 post-quantum signatures managed by `maml_signer.py`.
2. **Functional correctness** — via Rattle's AnTT proof checker, which proves what the code actually does down to x86-64 machine bytes before the agent runtime executes it.

MAML's signature layer answers *"who authored this payload, and has it been tampered with?"* Rattle answers *"does this code do what its contract says it does?"* Together they form a two-layer trust model that is suitable for autonomous agent sandboxes, verifiable memory guards, and any workflow where a human auditor cannot read every line of generated code.

### 2. Why Rattle, and Why Now

Autonomous coding agents increasingly write executable payloads inside markdown-based skill files. Traditional review cannot keep pace: a human can audit a short `requires` / `ensures` contract in seconds, but cannot audit a generated implementation line by line. Rattle closes this gap by making the **contract** the human-auditable artifact and letting the **local agent** iterate on the implementation and proof lemmas until the AnTT checker reports zero unproved goals. Incremental checks run in under 100 ms, which makes the proof loop practical inside an agent harness rather than a batch-only afterthought.

Rattle is a research preview, currently limited to **64-bit x86 Linux (without glibc)** and not yet security-audited for production. This guide treats it accordingly: as a strong correctness layer for sandboxed, x86-64-constrained workloads, not as a drop-in replacement for conventional review on arbitrary targets.

### 3. What This Guide Covers (Page Map)

| Page | Topic |
|------|-------|
| 1 | Introduction, purpose, trust model (this page) |
| 2 | Frontmatter proof gates: `formal_verify`, `proof_engine`, `target_arch` |
| 3 | The `maml:exec:rattle` code fence and contract syntax |
| 4 | Writing `requires` / `ensures` clauses that AnTT can discharge |
| 5 | The autonomous agent verification loop (extract → synthesize → seal) |
| 6 | Cryptographic sealing: ML-DSA-87 + verified artifact in one file |
| 7 | Harness parser design: routing blocks through the AnTT checker |
| 8 | `SKILL.md` wrapper: teaching a local agent to auto-prove contracts |
| 9 | Failure modes, limitations, and the x86-64 Linux constraint |
| 10 | Conclusion and next steps |

### 4. The Two-Layer Trust Model at a Glance

```
┌─────────────────────────────────────────────────────────────┐
│  .maml.md file                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ YAML frontmatter                                      │  │
│  │   pqc_verify: true      → ML-DSA-87 signature check   │  │
│  │   formal_verify: true   → AnTT proof check            │  │
│  │   proof_engine: antt    → incremental checker         │  │
│  │   target_arch: x86_64-linux                           │  │
│  └───────────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ maml:exec:rattle block                                │  │
│  │   requires idx < buf.len()   ← human audits this      │  │
│  │   ensures  result == buf[idx] ← and this              │  │
│  │   { implementation + proof lemmas } ← agent writes    │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
        │                                   │
        ▼                                   ▼
  maml_signer.py                    AnTT proof checker
  (provenance, integrity)           (functional correctness)
        │                                   │
        └───────────────┬───────────────────┘
                        ▼
        Single sealed, portable, verifiable artifact
```

### 5. Prerequisites

Before continuing to Page 2, confirm you have:

- The `webxos/macroslow` repository cloned locally, with `maml_signer.py` available.
- Rattle installed from `github.com/anthropics/rattle` (see its `AGENTS.md` / `SKILL.md` for the agent skill definitions).
- An x86-64 Linux environment (without glibc) for executing verified binaries.
- A working ML-DSA-87 signing key configured for `maml_signer.py`.
- A local coding agent capable of reading contracts and writing Rust plus AnTT lemmas.

### 6. A Note on Scope and Honesty

This guide is an integration blueprint, not a certification. Rattle's own repository describes it as an **unmaintained research preview**; the x86-64 Linux constraint is real, and the tool has not been security-audited for production workloads. Where this guide says "verified," it means *verified by the AnTT checker under the stated contract and target architecture*—nothing more and nothing less. Pages 9 and 10 return to these boundaries explicitly.

---

*Next: **Page 2 — Frontmatter Proof Gates** (`formal_verify`, `proof_engine`, `target_arch`) and how the agent harness enforces them alongside post-quantum signature checks.*
