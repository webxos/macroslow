# `SKILL.md` — MAML Rattle Architect

## Frontmatter

```yaml
---
name: maml-rattle-architect
description: >
  Advanced architecture skill for scaling Rattle verification across
  multi-block .maml.md files, shared specification libraries, and
  agent-orchestrated proof pipelines. Use when a single-block proof
  loop is insufficient: cross-block invariants, spec reuse, FFI
  boundary management, cache policy, and multi-agent proof delegation.
  Requires the basic maml-rattle-verifier skill as prerequisite.
---
```

## What This Skill Adds Beyond the Basic Verifier

The basic `maml-rattle-verifier` skill teaches one agent to prove one `maml:exec:rattle` block. This skill teaches **architectural patterns** for deployments where:

- A `.maml.md` file contains **multiple interacting** `maml:exec:rattle` blocks
- Contracts share **specification vocabulary** across files
- **Multiple agents** contribute proofs to a shared crate
- **FFI boundaries** must be inventoried and audited
- **Cache and trusted-base policy** must be documented and enforced

The core principle is unchanged: the human audits contracts, the agent writes proofs, AnTT checks. The architectural layer is about **scaling that loop without weakening it**.

## Prerequisite Check

Before activating this skill, confirm:

1. `maml-rattle-verifier` skill is loaded and understood
2. The Rattle toolchain is bootstrapped and pinned to a known version
3. The Bazel workspace is isolated from untrusted agents and jobs
4. `maml_signer.py` supports bundle sealing (not just file signing)

If any prerequisite is missing, stop and report. Architectural patterns applied to a broken base produce **false confidence at scale**.

## Pattern 1 — Shared Specification Library

### The Problem

Multiple `maml:exec:rattle` blocks in different `.maml.md` files often need the same `specs.` vocabulary. Duplicating `specs.byte_at` or `specs.sum` across crates causes **specification drift**: two blocks proved against slightly different definitions of the same concept.

### The Architecture

Create a **single AnTT specification crate** that all Rattle crates depend on:

```
maml-specs/
├── specs/
│   ├── byte.antt          # byte_at, slice_eq, is_initialized
│   ├── arithmetic.antt    # saturating_add, midpoint, abs_diff
│   └── collections.antt   # sum, is_sorted, not_contains
├── BUILD.bazel
└── SPEC_VERSION           # pinned SHA-256 of the spec library
```

Every `maml:exec:rattle` crate imports from `maml-specs` rather than defining local specs. The `SPEC_VERSION` file records the hash of the specification library at the time of proof.

### The Enforcement

The harness records the `SPEC_VERSION` in each sealed bundle's `contract.json`. A verifier checks that the spec version in the bundle matches the current `maml-specs` version. If they differ, the bundle is **stale**—the proof was against an older specification and must be re-run.

### Why This Matters

Rattle's threat model warns that **"misleading contracts"** can say less than they appear to, and that a contract can depend on definitions beneath it . A shared specification library makes the dependency **explicit and versioned**. When a spec definition changes, every block that imports it is flagged for re-verification.

## Pattern 2 — Cross-Block Invariants

### The Problem

A `.maml.md` file may contain multiple `maml:exec:rattle` blocks that operate on the same data structure. Block A writes a buffer; Block B reads it. Proving each block independently does **not** prove that the buffer state after A is valid input for B.

### The Architecture

Define a **block-boundary invariant** in the `maml-specs` library that both blocks reference:

```antt
-- specs/buffer_state.antt
def buffer_valid (buf : BufferState) : Prop :=
  buf.initialized ×
  buf.len ≤ buf.capacity ×
  buf.len > 0 → buf.data[0] ≠ 0
```

Block A's `ensures` clause includes `buffer_valid buf.new`. Block B's `requires` clause includes `buffer_valid buf.now`. The harness must verify that **A's post-state satisfies B's pre-state** by checking that both reference the same `specs.buffer_valid` definition and that the intermediate state is not modified between blocks.

### The Enforcement

The harness parser (Page 7 of the guide) must:

1. Extract the `ensures` clause of every `maml:exec:rattle` block
2. Extract the `requires` clause of the **next** block in execution order
3. Confirm that the post-state predicate of block N **syntactically implies** the pre-state predicate of block N+1

Syntactic implication is a conservative check: if the `ensures` clause literally contains the `requires` clause of the next block as a conjunct, the chain is valid. If not, the harness rejects the file with a **chain break** error and requires the human to add the missing invariant.

### Why This Matters

Rattle verifies **a single userspace Linux process** . Cross-block invariants are the MAML-level mechanism for extending verification across the process's execution phases. Without them, a file with ten `maml:exec:rattle` blocks is ten independent proofs, not one verified workflow.

## Pattern 3 — FFI Boundary Inventory

### The Problem

Rattle's verification **stops at MIR** when a function calls external code through the foreign function interface . The external function's declared contract is an **axiom**, not a theorem. A `maml:exec:rattle` block that calls `libc::malloc` or a custom C library has a **weaker guarantee** than one that does not.

### The Architecture

Every `maml:exec:rattle` block that contains an FFI call must declare an **FFI inventory** in the frontmatter:

```yaml
ffi_inventory:
  - symbol: "malloc"
    library: "libc"
    contract: "returns non-null pointer to at least size bytes, or null"
    audited_by: "human-approver-id"
    audit_date: "2026-12-19"
  - symbol: "maml_crypto_verify"
    library: "libmaml"
    contract: "returns 1 iff signature valid under pk, msg, sig"
    audited_by: "human-approver-id"
    audit_date: "2026-12-19"
```

The harness parser reads the inventory and includes it in the sealed bundle's `contract.json`. A block with **no** `ffi_inventory` but with a detected external call is **rejected** at parse time.

### The Enforcement

The gateway (Page 7) must check:

1. Every FFI symbol in the compiled binary has an entry in `ffi_inventory`
2. Every entry has a `contract` string and an `audited_by` identifier
3. The `audit_date` is within the deployment's **audit freshness window** (e.g., 90 days)

An FFI entry without a human auditor is an **unreviewed axiom**. The gateway rejects the bundle.

### Why This Matters

Rattle's own threat model states that FFI verification stops at MIR, and that the external function's declared contract is assumed . The FFI inventory makes that assumption **explicit, attributable, and time-bounded**. Without it, a sealed bundle with FFI calls has an **opaque trusted base** that grows silently as more external functions are called.

## Pattern 4 — Multi-Agent Proof Delegation

### The Problem

A large `.maml.md` file may contain twenty `maml:exec:rattle` blocks. A single agent iterating through twenty proofs sequentially is slow and **context-bound**: the agent's context window fills with proof goals from early blocks before it reaches the later ones.

### The Architecture

The harness **decomposes** the file into independent proof tasks and delegates each to a **separate agent instance**:

```
maml_orchestrator
├── agent_1 → prove block 1 (safe_read)
├── agent_2 → prove block 2 (saturating_add)
├── agent_3 → prove block 3 (binary_search)
...
└── agent_n → prove block n
```

Each agent receives:

- The block's `maml:exec:rattle` fence text
- The contract hash (immutable)
- The `maml-specs` library reference
- The `SKILL.md` basic verifier instructions
- **No access** to other blocks' implementations

The orchestrator collects `ProofResult` objects and confirms that **every block** has `verdict == "proved"` before sealing the file.

### The Enforcement

The orchestrator must enforce **isolation**:

1. Each agent's working directory is a **separate copy** of the crate
2. The agent cannot read or modify another agent's block
3. The contract hash is compared before and after each agent's work
4. If any agent reports **failure**, the orchestrator does **not** seal; it returns the failed block to the human

The orchestrator must also enforce **resource limits**: each agent has a **maximum proof iteration count** (e.g., 50 incremental builds). An agent that exceeds the limit is terminated and its block is marked **failed**, not **pending**.

### Why This Matters

Rattle's proof loop is **iterative and context-heavy** . Sequential proving of many blocks risks context exhaustion and **silent degradation** (the agent forgets the forbidden-actions list by block 15). Delegation keeps each agent's context **small and focused**. The orchestrator's isolation rules prevent **cross-block contamination**: an agent cannot "fix" a stalled proof by weakening a neighboring block's contract.

## Pattern 5 — Cache and Trusted-Base Policy

### The Problem

Rattle's threat model lists **stale AnTT caches** as a known soundness hole: AnTT has accepted false statements because of stale files, and Anthropic has **reproduced** a false contract verification by exploiting a cache fault . The threat model also states: **"Do not share AnTT's or Bazel's cache with people or jobs that you do not trust"** .

### The Architecture

A MAML deployment must document and enforce a **three-tier cache policy**:

| Tier | Scope | Cache Sharing | Verification Frequency |
|------|-------|---------------|------------------------|
| **Tier 1** | Single agent, single block | Isolated cache per agent | Every incremental build |
| **Tier 2** | Single deployment, trusted agents | Shared cache within deployment | Verdict build before sealing |
| **Tier 3** | Multiple deployments | **No sharing** | Cache-free rebuild periodically |

The policy document must specify:

- Which agents/jobs share a cache
- The **cache invalidation trigger**: any change to `maml-specs` `SPEC_VERSION`, any change to the AnTT version, any change to the Bazel rule set
- The **cache-free rebuild schedule**: e.g., weekly, or after any `maml-specs` change

### The Enforcement

The harness must **record** the cache state in each `ProofResult`:

```python
@dataclass
class CacheState:
    antt_version: str
    bazel_cache_key: str
    spec_version: str
    build_mode: Literal["incremental", "verdict", "cache_free"]
```

A sealed bundle with `build_mode == "incremental"` is **not acceptable** for production execution. The gateway requires `build_mode == "verdict"` for sealing and recommends `"cache_free"` for high-assurance blocks.

### Why This Matters

A sealed bundle carries the ML-DSA-87 signature and the contract hash, but it does **not** carry proof of **how** the proof was produced. The cache policy is the **procedural** guarantee that complements the cryptographic and logical guarantees. Without it, a forged cache can inject an unproved binary **after** the signature is applied .

## Pattern 6 — Specification Adequacy Review Board

### The Problem

Rattle's most fundamental limitation is the **specification paradox**: a proof binds an implementation to a contract, not the contract to the business . AnTT will prove `ensures result == 0` for a function that returns zero, even if the function was supposed to return the larger of two numbers. In repositories where agents can create and merge pull requests, **weakening a contract could become an alternative to fixing a bug** .

### The Architecture

A **Specification Adequacy Review Board (SARB)** is a human process, not a tool. It has three responsibilities:

**Responsibility 1 — Contract approval.** Before any `maml:exec:rattle` block is sealed, a human reviewer must sign off on the `requires` and `ensures` clauses with a **business-level justification**:

```yaml
contract_approval:
  block: "safe_read"
  approver: "human-id"
  justification: >
    This guard is used in the sandbox byte-stream parser.
    The contract ensures that no read occurs past the buffer end.
    Buffer initialization is guaranteed by the caller (block: init_buf).
  date: "2026-12-19"
```

**Responsibility 2 — Cross-block consistency.** The SARB reviews the **chain invariants** (Pattern 2) and confirms that the post-state of block N genuinely satisfies the pre-state of block N+1 **in business terms**, not just syntactically.

**Responsibility 3 — FFI contract audit.** The SARB reviews the `ffi_inventory` (Pattern 3) and confirms that each external contract **actually describes the external function's behavior**. This is the only defense against a wrong FFI axiom.

### The Enforcement

The harness **refuses to seal** a bundle that lacks a `contract_approval` entry for every `maml:exec:rattle` block. The gateway **refuses to execute** a bundle whose `contract_approval.date` is older than the **approval freshness window** (e.g., 180 days) or whose `approver` is not in the deployment's **trusted reviewer list**.

### Why This Matters

The SARB is the **human-in-the-loop** mechanism that Rattle's own documentation implicitly requires. Anthropic states that "human oversight of business requirements remains important, even where the underlying implementation passes formal verification" . The SARB makes that oversight **auditable and enforceable** at the MAML deployment level.

## Architecture Decision Record Template

Every deployment that adopts this skill must write an **ADR** documenting:

```markdown
# ADR: MAML Rattle Architecture

## Trusted Base
- AnTT version: [pinned]
- Rattle version: [pinned]
- Bazel version: [pinned]
- x86 model version: [pinned]
- Spec library version: [SPEC_VERSION hash]

## Cache Policy
- Tier: [1/2/3]
- Shared with: [list of agents/jobs]
- Invalidation triggers: [list]
- Cache-free rebuild schedule: [frequency]

## FFI Inventory
- External symbols: [count]
- Audited by: [approver list]
- Freshness window: [days]

## SARB
- Reviewers: [list]
- Approval freshness window: [days]
- Contract approval format: [schema reference]

## Known Limitations
- [ ] x86-64 Linux only
- [ ] FFI verification stops at MIR
- [ ] Resource exhaustion not ruled out
- [ ] AnTT kernel not line-by-line audited
- [ ] Frontend source-to-MIR trusted
```

The ADR is **part of the sealed bundle**. A verifier reading the bundle sees not just the proof, but the **architectural assumptions** under which the proof was produced.

## Forbidden Architectural Actions

In addition to the basic verifier's forbidden actions:

1. **Do not seal a multi-block file without chain-invariant verification.** Independent proofs do not compose.
2. **Do not share a Bazel cache across trust boundaries.** The threat model explicitly forbids it .
3. **Do not accept an FFI inventory without a human auditor.** An unaudited axiom is a hole.
4. **Do not delegate a block to an agent that can see other blocks' contracts.** Cross-block contamination defeats the isolation.
5. **Do not skip the SARB approval because "the proof passed."** The proof validates the implementation, not the specification .
6. **Do not treat a `verdict` build from a shared cache as equivalent to a cache-free build.** The cache may be stale .

## Reporting Architectural Failure

If the architecture cannot be satisfied, report:

- Which pattern failed (1–6)
- The specific block(s) affected
- Whether the failure is **procedural** (missing approval, cache policy) or **logical** (chain break, FFI gap)
- The minimal change required to restore the architecture

Do **not** seal the bundle, execute the binary, or weaken the architecture to "make it work." A failed architecture is an acceptable outcome. A **silently weakened** architecture is not.
