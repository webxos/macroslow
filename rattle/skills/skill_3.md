# `SKILL.md` — MAML Rattle Compiler Architect

## Frontmatter

```yaml
---
name: maml-rattle-compiler-architect
description: >
  Build a custom Rust-hosted compiler pipeline that lowers maml:exec:rattle
  blocks through Rattle-compatible MIR, AnTT proof obligations, and the
  x86-model formal backend. Use when the deployment requires a self-hosted
  or domain-specific compiler for MAML Rattle workflows rather than
  invoking the upstream Rattle toolchain directly. Requires the
  maml-rattle-verifier and maml-rattle-architect skills as prerequisites.
---
```

## What This Skill Builds

The upstream Rattle toolchain is a **research preview**: bootstrapping takes 4–6 hours on 12 cores and 32 GiB RAM, the frontend is trusted rather than proven, and the build depends on Bazel and the Rust toolchain . A MAML deployment that needs faster iteration, domain-specific lowering, or independence from the upstream bootstrap must build its **own compiler** that preserves the verification chain.

This skill specifies a **Rust-hosted compiler architecture** with four stages: MAML extraction, Rattle-compatible MIR lowering, AnTT proof obligation generation, and x86-model backend emission. The compiler is written in Rust because AnTT itself is packaged as a Rust library and the upstream Rattle compiler follows the Rust toolchain . The output is a verified x86-64 Linux binary with a proof record that the MAML harness can seal.

## Prerequisite Check

Before starting, confirm:

1. `maml-rattle-verifier` and `maml-rattle-architect` skills are loaded
2. Rust nightly toolchain pinned to `1.99.0-nightly` (AnTT's pinned version) 
3. AnTT built as a Rust library (`cargo build --release -p antt -p antt-core`) 
4. `x86-model` available as a Lean/AnTT formal model reference 
5. The deployment accepts that the **frontend is trusted** (source-to-MIR lowering is not proven) 

If any prerequisite is missing, stop. A compiler built on an unverified AnTT or a mismatched nightly produces **proof records that cannot be checked**.

## Architecture Overview

```
maml:exec:rattle block
        │
        ▼
┌─────────────────────────────────────────┐
│ Stage 1: MAML Extractor (Rust)          │
│  - parse frontmatter proof gates        │
│  - extract fence, contract, body        │
│  - compute contract_hash                │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ Stage 2: Rattle Frontend (Rust)         │
│  - lexer → parser → AST                 │
│  - name resolution, type checking       │
│  - lower to Rattle-compatible MIR       │
│  - TRUSTED: not proven correct          │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ Stage 3: AnTT Proof Generator (Rust)    │
│  - lift requires/ensures to MIR goals   │
│  - invoke AnTT elaborator + kernel      │
│  - collect proof terms, open goals      │
│  - emit proof_record.antt               │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ Stage 4: x86-Model Backend (Rust)       │
│  - lower MIR to x86-64 Linux model      │
│  - invoke verified backend proofs       │
│  - emit binary.x86_64-linux             │
│  - attach model assumptions             │
└─────────────────────────────────────────┘
        │
        ▼
   Sealed bundle (Page 6 of guide)
```

## Stage 1 — MAML Extractor

### Responsibilities

The extractor reads a `.maml.md` file and produces a `RattleCompilationUnit`:

```rust
pub struct RattleCompilationUnit {
    pub skill: String,
    pub version: String,
    pub fn_signature: String,
    pub requires: Vec<AnttProposition>,
    pub ensures: Vec<AnttProposition>,
    pub attributes: Vec<Attribute>,  // #[total], #[never_panics], etc.
    pub body: String,
    pub contract_hash: [u8; 32],     // SHA-256 of contract text only
    pub target_arch: String,          // must be "x86_64-linux"
    pub proof_engine: String,         // must be "antt"
}
```

### Libraries Required

| Crate | Purpose |
|-------|---------|
| `serde_yaml` | Frontmatter parsing |
| `pulldown-cmark` | Fence extraction with nested-backtick handling |
| `sha2` | `contract_hash` computation |
| `thiserror` | Structured extraction errors |

### Enforcement Rules

The extractor must **reject** any unit where:

- `formal_verify` is absent or false but a `maml:exec:rattle` fence exists
- `proof_engine` is not `"antt"`
- `target_arch` is not `"x86_64-linux"`
- The fence is malformed (unclosed, nested fence ambiguity)
- The contract is empty (a vacuous contract is a **specification hole**, not a proof)

## Stage 2 — Rattle Frontend

### Design Constraint

Rattle's formal semantics begin at **MIR**. The surface-to-MIR translation is **trusted**, not proven . This compiler inherits that limitation. The frontend must be **simple, auditable, and conservative**: reject anything it cannot lower with high confidence.

### Pipeline

```
Source → Lexer → TokenStream → Parser → AST → Resolver → TypedAST → Lowerer → MIR
```

### Libraries Required

| Crate | Purpose |
|-------|---------|
| `logos` or hand-written lexer | Tokenization (Rattle syntax is Rust-like)  |
| `chumsky` or recursive descent | Parsing with error recovery |
| `ariadne` | Source-span diagnostics |
| Custom `rattle-mir` crate | MIR types, basic blocks, statements, terminators |

### MIR Design

The MIR must be **compatible with Rattle's MIR semantics** so that AnTT proof obligations can be lifted from it. The MIR should include:

```rust
pub enum MirStmt {
    Assign(Place, Rvalue),
    StorageLive(Local),
    StorageDead(Local),
    Nop,
}

pub enum MirTerminator {
    Goto(BasicBlock),
    SwitchInt { discr: Operand, targets: Vec<(u128, BasicBlock)>, otherwise: BasicBlock },
    Return,
    Unreachable,
    Call { func: Operand, args: Vec<Operand>, destination: Place, target: BasicBlock },
}
```

### Trust Boundary Documentation

The frontend must emit a **trust declaration** alongside the MIR:

```json
{
  "trusted_frontend": true,
  "frontend_version": "0.1.0",
  "source_hash": "sha256:...",
  "mir_hash": "sha256:...",
  "known_limitations": [
    "No source-to-MIR correctness proof",
    "Type checker is best-effort; AnTT kernel rechecks all proof terms"
  ]
}
```

This declaration is included in the sealed bundle so that a verifier sees exactly what is trusted.

## Stage 3 — AnTT Proof Generator

### Responsibilities

This stage is the **core of the compiler**. It takes the MIR and the contract, lifts the `requires`/`ensures` clauses into AnTT proof obligations, and invokes AnTT's elaborator and kernel.

### Libraries Required

| Crate | Purpose |
|-------|---------|
| `antt` (Rust library) | Elaborator, parser, kernel  |
| `antt-core` | Slow kernel for final recheck  |
| `serde_json` | Proof record serialization |

### Lifting Contract to MIR Goals

The contract clauses are written in AnTT. The lifter must:

1. **Parse** the `requires` and `ensures` propositions into AnTT terms.
2. **Map** function arguments and `result` to MIR locals.
3. **Generate** a goal record type: a struct with one field per proof obligation.
4. **Invoke** `antt` elaborator to fill the record.
5. **Run** `antt-core` with a fresh cache and the slow kernel for final verification .

### Proof Record Format

```rust
pub struct ProofRecord {
    pub contract_hash: [u8; 32],
    pub mir_hash: [u8; 32],
    pub antt_version: String,
    pub checker_mode: CheckerMode,  // Fast | Slow
    pub goals: Vec<Goal>,
    pub proof_terms: Vec<ProofTerm>,
    pub axioms_used: Vec<String>,   // must be empty for #[total]
    pub cache_state: CacheState,
}
```

### Enforcement Rules

- **No axioms** for `#[total]` or `#[never_panics]` functions. If a proof requires an axiom, the compiler **fails** and reports the goal.
- **Slow kernel recheck** is mandatory for every block before sealing. The fast kernel is for iteration; the slow kernel is for verdict .
- **Fresh cache** for the final recheck. Stale caches have allowed false statements to pass verification .

## Stage 4 — x86-Model Backend

### Responsibilities

The backend lowers MIR to an x86-64 Linux executable and produces a **backend proof record** that the lowering preserves MIR semantics.

### Design Constraint

Rattle's verified backends prove that they preserve MIR semantics when generating x86 executables . This compiler must either:

**Option A — Reuse Rattle's verified backend.** If the upstream Rattle backend is available as a library, link against it. This is the **lowest-risk path**: the backend proof is already done.

**Option B — Build a new backend with proofs.** This is a **multi-year effort**. The x86-model is a formal model of x86 processors and Linux processes, and proving a new backend against it requires substantial Lean/AnTT work . Option B is **out of scope** for a first deployment.

**Recommended path: Option A.** The custom compiler's value is in Stages 1–3 (MAML extraction, frontend, proof generation). The backend should be **delegated to the upstream Rattle verified backend** until a domain-specific backend is justified.

### Libraries Required (Option A)

| Crate | Purpose |
|-------|---------|
| `rattle-backend` (upstream) | Verified MIR-to-x86 lowering |
| `x86-model` (reference) | Model assumptions for the sealed bundle |

### Model Assumptions Record

The backend must emit the model assumptions it relies on:

```json
{
  "target_arch": "x86_64-linux",
  "model_version": "x86-model-2026-12",
  "assumptions": [
    "x86-TSO memory model",
    "Linux 6.18 user-mode semantics",
    "No debugger attached",
    "No /proc memory writes",
    "Processor and kernel have no bugs"
  ],
  "correspondence": "tested, not proved"
}
```

These assumptions are **part of the sealed bundle**. A verifier reading the bundle sees exactly what the proof depends on.

## Compiler Crate Layout

```
maml-rattle-compiler/
├── Cargo.toml
├── src/
│   ├── lib.rs
│   ├── extractor/
│   │   ├── mod.rs
│   │   ├── frontmatter.rs
│   │   └── fence.rs
│   ├── frontend/
│   │   ├── mod.rs
│   │   ├── lexer.rs
│   │   ├── parser.rs
│   │   ├── ast.rs
│   │   ├── resolver.rs
│   │   └── lower.rs
│   ├── mir/
│   │   ├── mod.rs
│   │   ├── types.rs
│   │   └── builder.rs
│   ├── proof/
│   │   ├── mod.rs
│   │   ├── lifter.rs
│   │   ├── goal.rs
│   │   └── record.rs
│   ├── backend/
│   │   ├── mod.rs
│   │   └── rattle_backend.rs
│   └── seal/
│       ├── mod.rs
│       └── bundle.rs
├── tests/
│   ├── extractor_tests.rs
│   ├── frontend_tests.rs
│   └── proof_tests.rs
└── SPEC_VERSION
```

## Forbidden Compiler Actions

In addition to the forbidden actions of the basic and architect skills:

1. **Do not lower a contract clause to a runtime check.** A `requires` clause is a proof obligation, not an `if` statement. Lowering it to runtime code **defeats the verification model** .
2. **Do not skip the slow-kernel recheck.** The fast kernel is for iteration. The slow kernel is for verdict .
3. **Do not reuse a cache across compilation units.** Cache isolation per unit prevents cross-contamination.
4. **Do not emit a binary without a proof record.** A binary without a `ProofRecord` is an **unverified artifact**.
5. **Do not claim source-to-MIR correctness.** The frontend is trusted. The trust declaration must be in every sealed bundle .
6. **Do not build Option B (new backend) without a dedicated formal verification team.** The x86-model proof effort is substantial .

## Reporting Compiler Failure

If the compiler cannot produce a verified binary, report:

- **Stage** where failure occurred (Extractor / Frontend / Proof / Backend)
- **Compilation unit** identifier (`skill`, `fn_signature`, `contract_hash`)
- **Failure category**:
  - `ExtractionError` — malformed MAML or missing proof gates
  - `FrontendError` — unparseable Rattle syntax or type error
  - `ProofError` — open goals, axioms required, AnTT kernel rejection
  - `BackendError` — MIR lowering failure or model assumption violation
- **Minimal change required** to restore compilation

Do **not** emit a binary, seal a bundle, or weaken the contract to "make it compile." A failed compilation is an acceptable outcome. A **silently unverified** binary is not.

## Quick Reference: Build Commands

```bash
# Build the compiler (after AnTT is built)
cargo build --release -p maml-rattle-compiler

# Compile a single .maml.md file
maml-rattle-compiler compile path/to/skill.maml.md --out sealed_block/

# Run the slow-kernel recheck on an existing proof record
maml-rattle-compiler recheck sealed_block/proof_record.antt --slow-kernel

# Verify a sealed bundle (signature + contract hash + proof record)
maml-rattle-compiler verify sealed_block/ --pubkey mldsa87_pubkey.bin
```

## What This Skill Does Not Build

**A replacement for the upstream Rattle toolchain.** The upstream toolchain includes the verified backend and the x86-model. This compiler **depends on** those components. It does not re-prove them.

**A source-to-MIR correctness proof.** The frontend remains trusted. The trust declaration is emitted, but the proof is not.

**A production-grade compiler.** Rattle is a research preview, not security-audited, and not for production . This compiler inherits those limitations. It is suitable for **sandboxed, x86-64-constrained, MAML-gated workflows** where a failed proof is acceptable and a bypassed proof is not.
