# Page 4 of 10 — Writing `requires` / `ensures` Clauses That AnTT Can Discharge

## Contract Patterns, Proof Obligations, and the Difference Between Contracts That Prove and Contracts That Stall

### 4.1 The Core Principle: Contracts Are Propositions, Not Runtime Checks

Every clause inside `requires { ... }` or `ensures { ... }` is an **AnTT proposition**. It never executes. It is a mathematical statement that the AnTT checker must either prove or reject during the build . This distinction is fundamental: a `requires` clause does not add a runtime `if` statement. It shifts the burden of proof onto every verified caller. A `ensures` clause does not assert something at runtime. It states what must hold if the function returns.

The practical consequence for `maml:exec:rattle` blocks is that the human auditor reads only the contract, not the implementation. The contract must therefore be **short enough to audit by inspection** and **precise enough that AnTT can connect it to the function body**.

### 4.2 What AnTT Puts in Scope for Every Clause

When AnTT checks a contract, it places four categories of names in scope :

| Category | What It Provides | Example |
|----------|------------------|---------|
| **Arguments** | Each function parameter under its own name | `idx`, `buf` |
| **Return value** | The name `result` inside `ensures` | `result == buf[idx]` |
| **Specifications** | The crate's `specs/` AnTT library | `specs.larger x y` |
| **Types and constants** | Compiler-generated AnTT definitions | `types.LIMIT` |

Contracts **cannot call Rattle functions directly**. This is why every function of a reference implementation needs a "twin" in AnTT—a copy of the logic written in the proof language that contracts can refer to . In the zlib example, the decoder's correctness is defined against `twin.decode`, a copy of the decoder in AnTT .

For `maml:exec:rattle` blocks, this means the contract must be written against **AnTT definitions**, not against the Rattle implementation. If the contract says `ensures result == buf[idx]`, the expression `buf[idx]` must be expressible in AnTT's vocabulary—typically through a `specs` function that models the indexing operation.

### 4.3 The Four Contract Clauses and When to Use Each

Rattle defines four contract mechanisms, each with a distinct proof obligation :

| Clause / Attribute | Proof Obligation | When to Use in MAML |
|--------------------|------------------|---------------------|
| **No contract** | Memory safety and no IO, but may panic or diverge | Not acceptable for `maml:exec:rattle` under `formal_verify: true` |
| **`requires { P }`** | Every verified caller must prove `P` | Buffer bounds, index validity, preconditions on inputs |
| **`ensures { Q }`** | `Q` holds if the function returns | Return value correctness, post-state of mutable references |
| **`#[never_panics]`** | The function does not panic | Pure accessors, arithmetic without overflow |
| **`#[total]`** | No panic, terminates if no thread starvation, no IO | Memory guards, pure computation blocks |
| **`#[unconfined]`** | May exit and perform any IO | Blocks that write to stdout, network, or files |

For a `maml:exec:rattle` block that serves as a **sandbox memory guard**—the canonical use case—`#[total]` is the appropriate attribute. It proves three things: the function does not panic, it terminates, and it performs no IO. The only failure mode left is running out of stack or heap, which Rattle's contract system explicitly does not rule out .

A block that performs IO must be `#[unconfined]`. This is a **weakening** of the guarantee: the function may exit, may panic, and may never return. The contract then covers only the `ensures` clause, if any. For MAML blocks that interact with the sandbox environment, this is often unavoidable—but the human auditor should know that `#[unconfined]` provides strictly less assurance than `#[total]`.

### 4.4 The `safe_read` Contract: A Line-by-Line Audit

The canonical example from the MAML integration is:

```rattle
fn safe_read(buf: &[u8], idx: usize) -> u8
    requires idx < buf.len()
    ensures result == buf[idx]
{
    buf.at(idx)
}
```

**`requires idx < buf.len()`** — This is the precondition. Every caller of `safe_read` must prove that the index is strictly less than the buffer length. The function itself performs no bounds check. If a caller cannot prove this, the build fails. This is the mechanism that allows `buf.at(idx)` to omit a runtime bounds check while remaining memory-safe .

**`ensures result == buf[idx]`** — This is the postcondition. If the function returns, the returned byte must equal the byte at the requested index. The proof obligation is to show that `buf.at(idx)`—which performs an unchecked access—returns the correct value under the assumption that `idx < buf.len()`.

**The proof** — For this function, AnTT's job is to connect `buf.at(idx)` to `buf[idx]`. The `at` method is defined with its own contract: it requires `index < length self.now` and ensures `specs.IsAt self.now index result.now` . The proof for `safe_read` is essentially a composition: the `requires` clause discharges `at`'s precondition, and `at`'s `ensures` clause discharges `safe_read`'s postcondition.

This is the pattern that makes MAML contracts tractable: **each function's contract is short, and the proof is a chain of contract applications**.

### 4.5 Contracts That Stall: Common Failure Modes

A contract that cannot be discharged by AnTT is not a contract that "needs a better proof." It is often a contract that is **underspecified, circular, or disconnected from the implementation**. Four patterns cause most stalls:

**Missing specification vocabulary.** If the contract refers to a concept that has no AnTT definition in `specs/`, AnTT cannot reason about it. The zlib example addresses this by defining `twin.decode` in AnTT—a copy of the decoder's logic that contracts can refer to . A MAML block that says `ensures result == correct_output` without defining `correct_output` in AnTT will stall immediately.

**Contracts that call Rattle functions.** AnTT cannot unfold a Rattle function body during proof checking. A contract that says `ensures result == some_rattle_function(x)` is a black box. The fix is to write an AnTT twin of `some_rattle_function` in `specs/` and refer to that instead .

**Loop invariants omitted.** For any function containing a loop, AnTT needs an invariant: a fact that holds on every iteration. Without one, the proof obligation for the loop body cannot be discharged. Invariants go in `proofs/Invariants.antt`, not in the contract itself . A `maml:exec:rattle` block with a loop and no invariant will produce an open goal that the agent must fill.

**Termination measures omitted.** For a recursive function or a loop, `#[total]` requires a measure: a number that always decreases. Without one, termination cannot be proved. The measure is also specified in `proofs/Invariants.antt` .

### 4.6 The Agent's Role: Filling Goals, Not Changing Contracts

When AnTT checks a `maml:exec:rattle` block, it generates **goals**: facts that the compiler needs the programmer to prove . The build prints each open goal along with what is known at that point in the code. The local coding agent's job is to fill those goals—by adding proof terms, strengthening invariants, or invoking tactics like `grind_qf` (which searches for proofs using equalities and arithmetic) .

The agent **must not modify the contract**. The contract is the human-auditable artifact. If the agent cannot discharge the goals as stated, the correct outcome is a failed proof and a rejected block—not a weakened contract. This is the MAML integration's version of Rattle's own threat model warning: "A proof binds a program to a contract. It cannot bind the contract to the business" .

A practical workflow for the agent is:

1. **Extract** the `requires` and `ensures` clauses as immutable ground truth.
2. **Attempt** the proof with AnTT's default tactics.
3. **Inspect** open goals. Each goal states what is known and what must be shown.
4. **Add** `prove!` statements in the function body if several goals need the same fact .
5. **Add** loop invariants or termination measures in `proofs/Invariants.antt` if the goal arises from a loop or recursion .
6. **Iterate** until zero unproved goals remain, or **report failure** if the contract itself appears inconsistent or underspecified.

The agent writes the proof. The human approves the contract. The signature seals both.

### 4.7 A Contract Pattern for MAML Memory Guards

For the `verified_memory_guard` skill, a contract pattern that AnTT can reliably discharge follows three rules:

**Rule 1: Every `ensures` clause refers only to `result`, arguments, and `specs/` definitions.** No Rattle function calls, no undefined vocabulary.

**Rule 2: Every `requires` clause is a predicate that the caller can prove from its own context.** In a sandbox guard, the caller is typically the MAML harness, which knows the buffer length and the requested index before invoking the guard.

**Rule 3: The function is `#[total]` unless it performs IO.** A memory guard that reads or writes a buffer does no IO in Rattle's sense (it does not call `println!` or perform system calls). `#[total]` is appropriate and proves termination and panic freedom in addition to the `ensures` clause.

A template:

```rattle
#[total]
pub fn guard_access(buf: &[u8], idx: usize) -> u8
    requires { idx < length buf.now }
    ensures { result ≡ specs.byte_at buf.now idx }
{
    buf.at(idx)
}
```

Here `specs.byte_at` is an AnTT function in `specs/` that models byte access. The `ensures` clause says the returned byte equals the modeled byte at that index. The proof connects `buf.at(idx)`—which has its own contract—to `specs.byte_at`. The `requires` clause ensures the caller has proved the index is in bounds.

### 4.8 What the Contract Does Not Prove

Three boundaries must be stated on this page as well, because they define what "discharged" means:

**The contract may not express the intended behavior.** AnTT proves that the implementation satisfies the contract. If the contract says `ensures result == buf[idx]` but the intended behavior was "return the byte at `idx` only if the buffer is initialized," the proof succeeds and the block is still wrong in a broader sense . The human auditor is responsible for contract adequacy.

**FFI calls are axioms.** If a Rattle function calls a C function, the C function's declared contract is taken as an axiom. A wrong axiom breaks every guarantee . A `maml:exec:rattle` block that calls external code has verification that stops at the MIR boundary.

**The x86 model is tested, not proven equivalent to hardware.** Proofs terminate at a formal model of x86-64 and Linux. The correspondence is tested, not proved . The contract is discharged against the model, not against the physical processor.

---

*Next: **Page 5 — The Autonomous Agent Verification Loop** — contract extraction, iterative proof synthesis, and cryptographic sealing of the verified artifact.*
