# `SKILL.md` — MAML Rattle Verifier

## Frontmatter

```yaml
---
name: maml-rattle-verifier
description: >
  Integrate Rattle formal verification into existing .maml.md workflows.
  Use when a .maml.md file contains maml:exec:rattle blocks with
  formal_verify: true, or when an agent is asked to prove a MAML contract.
  Proves requires/ensures clauses with AnTT before sealing.
---
```

## What This Skill Does

This skill teaches an agent how to operate the **Rattle verification loop** inside a `.maml.md` file. It does not teach Rattle syntax from scratch. It teaches the **procedure**: extract the contract, write the implementation, fill AnTT proof goals, and seal the result with ML-DSA-87 .

Rattle is a Rust-like dependently-typed language where functions carry `requires` and `ensures` contracts written in AnTT. The compiler turns contracts into proof obligations over MIR, and the build fails unless every proof checks . This skill wraps that loop for MAML.

## When to Use This Skill

Activate this skill when:

- A `.maml.md` file contains a `maml:exec:rattle` code fence
- The frontmatter declares `formal_verify: true` and `proof_engine: antt`
- An agent is asked to "prove," "verify," or "close goals" for a MAML block
- A proof build fails and open goals must be resolved

Do **not** use this skill for ordinary `maml:exec` blocks without Rattle. Those blocks are signed but not proof-checked.

## Prerequisites

Before starting, confirm:

- Rattle toolchain is built (bootstrap takes 4–6 hours on 12 cores / 32 GiB) 
- `bazel` is available in the workspace
- `maml_signer.py` is available for sealing after proof success
- The target environment is **x86-64 Linux** (Rattle's only supported target) 

## The Verification Loop

### Step 1 — Read the Contract (Do Not Edit It)

Open the `maml:exec:rattle` block. Read only the `requires` and `ensures` clauses and the function signature.

Example:

```rattle
#[total]
pub fn safe_read(buf: &[u8], idx: usize) -> u8
    requires { idx < length buf.now }
    ensures { result ≡ specs.byte_at buf.now idx }
```

These clauses are **immutable ground truth**. You will not modify them. If you cannot prove the implementation against them, you report failure .

### Step 2 — Check the Specs Vocabulary

AnTT contracts can only refer to:

- Function arguments (`buf`, `idx`)
- The return value (`result`)
- Definitions in `specs/` (e.g., `specs.byte_at`)
- Types and constants in `types/` 

If the contract refers to a `specs.` function that does not exist, **write it in AnTT** before attempting the proof. The spec must model what the contract describes, not copy the Rattle implementation.

### Step 3 — Write the Implementation

Write the Rattle function body to match the signature. For a `#[total]` function, the implementation must:

- Not panic
- Terminate (add a `decreases` measure for loops)
- Perform no IO 

### Step 4 — Run the Incremental Checker

```bash
bazel run //<package>:<function>.dev -- --only <function>
```

This rechecks only what changed and prints **open goals**: facts the compiler needs you to prove .

### Step 5 — Read and Fill Open Goals

Each goal shows what is `known` at that point in the code and what must be proved.

| Goal Type | Typical Fix |
|-----------|-------------|
| Branch goal (`known.if-x-y.branch`) | Use `proof:elim` with one arm per branch |
| Arithmetic/equality goal | Try `grind_qf` tactic |
| Loop goal | Add an invariant to `proofs/Invariants.antt` |
| Termination goal (`#[total]`) | Add a `decreases` measure |

For the `max` function, the proof uses `grind_qf` for equality and arithmetic goals .

### Step 6 — Run the Verdict Build

```bash
bazel build //<package>:<function>
```

A passing verdict build verifies the whole crate again. The `.dev` build is a trial; the verdict build is the proof .

### Step 7 — Seal

Only after the verdict build exits 0, invoke `maml_signer.py` to sign the bundle with ML-DSA-87. Do not seal before the proof succeeds.

## Forbidden Actions

You **MUST NOT**:

1. **Edit `requires` or `ensures` clauses.** The contract is what the human approved. Changing it invalidates the proof .
2. **Pass `--unproved` or `proved = False`.** Rattle makes no guarantees for builds without proofs, even for safe code .
3. **Weaken a `requires` clause** to make a caller's proof easier. Tightening is allowed; weakening is forbidden.
4. **Add axioms** to close a goal. If a goal needs an axiom, report failure.
5. **Seal the bundle yourself.** The harness seals after confirming the verdict build.

## Reporting Failure

If you cannot close all goals without violating the forbidden actions, stop and report:

- The function signature
- The contract hash (if available)
- Each open goal, verbatim from the build output
- Why you could not close it (missing spec, inconsistent contract, invariant that cannot be strengthened)
- Whether you believe the contract itself is underspecified

Do **not** modify the contract, seal the bundle, or execute the binary. A failed proof is an acceptable outcome. A bypassed proof is not .

## Gotchas

**Stale AnTT caches have allowed false statements to pass verification** . If a proof succeeds suspiciously fast, run a cache-free check before sealing.

**The compiler frontend is trusted, not proven.** Rattle's formal semantics begin at MIR. A frontend bug can verify the wrong program .

**FFI calls are axioms.** If the Rattle code calls external functions, verification stops at the MIR boundary. The external contract is assumed, not checked .

**Resource exhaustion is not ruled out.** A verified `#[total]` function can still abort by running out of stack or heap .

**Rattle is a research preview.** Not maintained, not security-audited, x86-64 Linux only. Do not use for production or untrusted code .

## Quick Reference: File Layout

A Rattle crate keeps code, specs, and proofs separate :

```
src/          # .rt files with contracts
specs/        # AnTT definitions the contracts import
proofs/       # AnTT proofs (including Invariants.antt)
BUILD.bazel   # rattle_library or rattle_binary rule
```

The build **is** the verification. A passing build means every proof checked .
