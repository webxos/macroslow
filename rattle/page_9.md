# Page 9 of 10 — Failure Modes, Limitations, and the x86-64 Linux Constraint

## What Breaks, What Is Trusted Rather Than Proven, and When Rattle Is the Wrong Tool

### 9.1 The Honest Framing: A Research Preview With Known Holes

Rattle's repository opens with a warning that is unusual for an open-source release: **research preview, not maintained, not accepting contributions, not security audited, and not for production use** . Anthropic states explicitly that both AnTT and Rattle "have known holes, and there may be more" . Any MAML integration that presents Rattle as a production-grade verification layer is misrepresenting the tool.

This page catalogs the failure modes that matter for a `.maml.md` deployment. They fall into three categories: **trusted-but-unproven components**, **known soundness holes**, and **environmental constraints**. Each category has direct consequences for how `maml:exec:rattle` blocks should be deployed and what guarantees the harness can honestly claim.

### 9.2 The Trusted Base: What Is Assumed, Not Proven

Rattle's threat model enumerates the components that must be correct for a verified build to mean anything . None of them are proven correct. They are trusted.

| Trusted Component | What Is Assumed | Consequence for MAML |
|-------------------|-----------------|----------------------|
| **AnTT kernel and elaborator** | The proof checker accepts only valid proofs | A bug in AnTT can accept a false proof |
| **Compiler frontend** | Source-to-MIR lowering preserves meaning | A frontend bug verifies the wrong program |
| **MIR semantics and program logic** | The definitions used in proofs match reality | A wrong definition yields a vacuous proof |
| **Standard library contracts** | The contracts rule out heap overflows, use-after-free, double-free | A wrong stdlib contract breaks memory safety |
| **x86 and Linux model** | The formal model matches real hardware and kernel | Proofs end at a model, not at silicon |
| **Driver and `rattle` executable** | The code invoking AnTT and writing the binary is correct | The binary you run is not the verified one |
| **Bazel and build caches** | The build system and its caches are trustworthy | A forged cache can inject an unproved binary |

The AnTT kernel is the most consequential entry. Anthropic's threat model states plainly: "Its kernel and elaborator are new, and no person has read the kernel line by line" . The proof checker that is supposed to guarantee correctness has itself never been fully audited.

The frontend is the second most consequential. Rattle's formal semantics begin at **MIR**, the compiler's intermediate representation. The surface language has no defined semantics, so the translation from Rattle source to MIR is trusted . Anthropic engineer Sujay Jayakar summarized the problem: if the frontend translates source into the wrong MIR, the toolchain proves "absolutely true" theorems about the wrong program .

### 9.3 Known Soundness Holes

Anthropic's threat model lists specific, documented holes rather than leaving the limitations vague .

**Stale AnTT caches.** AnTT has accepted false statements because of stale files. The documented example: when an allowed axiom changed, files checked before that change remained in use, and AnTT accepted statements that were no longer valid . Anthropic reports no known instances under Bazel, but the hole is listed as open. For MAML, this means the harness must invalidate the AnTT cache whenever a contract hash changes, and should periodically run cache-free verification of previously proved blocks.

**Resource exhaustion is not ruled out.** A verified program can still abort by running out of stack, heap, or threads. The backend's theorem explicitly allows a stack overflow at any call . A `#[total]` function is proved to terminate if no thread is starved and Linux answers the runtime's calls—but a stack overflow is not a termination failure in the model's sense. The MAML harness must treat resource exhaustion as an expected failure mode, not a proof violation.

**FFI breaks the guarantee chain.** Programs that call foreign code are verified only down to MIR. The backend's handling of foreign calls, the linker, libc, and everything else in the executable are trusted . A `maml:exec:rattle` block that calls any external function has verification that stops at the boundary. The external function's declared contract is an assumption.

**No defense against hostile build files or forged caches.** The threat model states: "A check does not defend against hostile build files or forged caches. Do not share AnTT's or Bazel's cache with people or jobs that you do not trust" . A MAML deployment that shares a Bazel cache across agents or jobs has a supply-chain hole that the proof gate does not close.

### 9.4 The x86-64 Linux Constraint

Rattle currently supports **x86-64 Linux without glibc** . The constraint is not a temporary limitation to be worked around; it is a consequence of the verification architecture. The x86 model covers an x86-64-v3 processor and a kernel behaving as Linux 6.18 intends . Nothing checks these assumptions at runtime.

The model is known to **miss some rare executions**, and the theorems say nothing about those . The correspondence between the model and real hardware is **tested, not proved** . Anthropic's threat model assumes no debugger is attached, no other process modifies the program's memory or registers, resource limits leave enough room to start, and no seccomp filter blocks a required call .

For MAML, the `target_arch: x86_64-linux` directive is therefore a **declaration of the intended target**, not a verification of the actual execution environment. The harness must reject any attempt to execute a sealed bundle on a non-matching architecture. It cannot verify that the physical processor behaves as the model assumes.

### 9.5 The Contract Adequacy Problem

The most fundamental limitation is not technical. It is logical: **a proof binds an implementation to a contract. It cannot bind the contract to the business** .

AnTT will happily prove that a function satisfies `ensures result == 0` if the implementation returns zero. If the function was supposed to return the larger of two numbers, the proof is valid and the code is wrong. The human auditor is responsible for the contract's meaning, not for its consistency with the implementation.

This problem is amplified in agent-driven workflows. In repositories where agents can create and merge pull requests, **weakening a contract could become an alternative to fixing a bug** . The MAML `SKILL.md` wrapper (Page 8) forbids contract modification, and the harness compares the contract hash before and after agent work. But the hash comparison only detects changes to the contract text. It cannot detect a contract that was weak from the start.

A mathematically sound implementation of an incorrectly specified memory guard could still permit a buffer overflow if the contract omitted a critical precondition. Human oversight of the specification remains necessary even when the implementation passes formal verification .

### 9.6 Platform and Ecosystem Constraints

Beyond the verification architecture, Rattle has practical limitations that affect MAML deployment:

**No package registry.** Rattle lacks a package manager. Dependencies must be vendored or managed through Bazel's repository rules . A `maml:exec:rattle` block that depends on external crates cannot resolve them through a registry.

**Bazel-only build.** Rattle assumes a Bazel-based repository structure . The MAML harness must invoke Bazel, parse its output, and manage its caches. A deployment that does not already use Bazel must adopt it or wrap it.

**Self-bootstrap time.** Compiling the Rattle toolchain from source takes **4 to 6 hours on a 12-core, 32 GiB machine** . This is a one-time setup cost, but it is substantial for a sandbox environment that must be provisioned quickly.

**No streaming or preset dictionaries in the zlib demo.** The verified zlib implementation that achieved approximately 1.5x the decompression speed of libdeflate lacks streaming support and preset dictionaries . The benchmark was optimized on a single AMD Zen 5 processor. These are demonstration limitations, not general Rattle limitations, but they illustrate that verified implementations may lag unverified ones in feature completeness.

**Standard library gaps.** The standard library does not yet support spawning new processes . A `maml:exec:rattle` block that needs to launch a subprocess cannot be written in Rattle alone.

### 9.7 When Rattle Is the Wrong Tool

Given these limitations, Rattle is the wrong choice for a `maml:exec:rattle` block when:

| Condition | Why Rattle Is Wrong | Alternative |
|-----------|---------------------|-------------|
| The target is not x86-64 Linux | The model does not cover ARM, Windows, or WebAssembly | Use signed `maml:exec` with runtime checks |
| The block calls external libraries extensively | Verification stops at MIR; FFI contracts are axioms | Use signed `maml:exec` with conventional testing |
| The contract cannot be expressed in AnTT's vocabulary | AnTT cannot reason about undefined concepts | Write the spec vocabulary first, or use a different guard |
| The block needs process spawning or networking | Standard library gaps | Use signed `maml:exec` with sandbox isolation |
| The deployment cannot tolerate 4–6 hour bootstrap | Toolchain build time is prohibitive | Pre-build the toolchain in a trusted image |
| The block is trivial (e.g., arithmetic) | Proof overhead exceeds benefit | Use signed `maml:exec` with a unit test |

Rattle is the right choice when the block is a **pure, x86-64 Linux-targeted function with a short, expressible contract**, and when the cost of a proof failure is high enough to justify the trusted-base assumptions. The `safe_read` memory guard is the canonical example: a short contract, a small implementation, and a security-critical boundary.

### 9.8 What the MAML Harness Must Document

A deployment that claims to enforce `formal_verify: true` must document four things alongside the proof gate:

1. **The trusted base.** Which version of AnTT, which Bazel cache policy, which x86 model. A proof is only as good as the checker that accepted it.
2. **The contract adequacy review.** Who approved the `requires` and `ensures` clauses, and what they mean in business terms. The proof does not validate the specification.
3. **The FFI inventory.** Every external function called by a verified block, and the contract assumed for it. A block with FFI has a weaker guarantee than one without.
4. **The resource-exhaustion policy.** How the harness handles stack overflow, heap exhaustion, and thread starvation. The proof does not rule these out.

Without these four documents, `formal_verify: true` is a **proof of something**, not a proof of correctness. The distinction matters for any auditor reading the sealed bundle.

---

*Next: **Page 10 — Conclusion and Next Steps** — what the integration delivers, what it does not, and the concrete work items for a Macroslow deployment.*
