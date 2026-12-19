# Page 3 of 10 — The `maml:exec:rattle` Code Fence

## Contract Syntax, Fence Semantics, and the Boundary Between Human and Agent

### 3.1 Why a Dedicated Fence Is Necessary

A `.maml.md` file can already contain ordinary `maml:exec` blocks for Python, Rust, or shell code. Those blocks are signed by ML-DSA-87 and routed through the MCP gateway, but the signature only proves *who* wrote the block and that it has not been altered. It says nothing about whether the code does what it claims.

The `maml:exec:rattle` fence introduces a different contract with the harness. When the frontmatter declares `formal_verify: true`, the harness must not treat a `maml:exec:rattle` block as ordinary executable content. It must route the block through the AnTT proof checker before any compilation or execution occurs. The fence name is the signal that the block carries a **human-auditable contract** and requires **machine-checked proof** before it can run.

This is why the fence cannot be a variant of `maml:exec`. An ordinary `maml:exec` block with `formal_verify: true` in the frontmatter would create ambiguity: does the directive apply to every block in the file, or only to some? The dedicated fence resolves the ambiguity by making the proof obligation **local to the block**. A file may contain signed metadata blocks that need no proof check, alongside one or more `maml:exec:rattle` blocks that do.

### 3.2 Anatomy of a `maml:exec:rattle` Block

A `maml:exec:rattle` block has three parts: the fence marker, the contract, and the implementation.

````markdown
```maml:exec:rattle
fn safe_read(buf: &[u8], idx: usize) -> u8
    requires idx < buf.len()
    ensures result == buf[idx]
{
    // Zero runtime bounds check; caller must prove idx < buf.len() at compile time
    buf.at(idx)
}
```
````

**The fence marker** `maml:exec:rattle` tells the harness three things: the block is executable, it targets the Rattle toolchain, and it is subject to the proof gate declared in the frontmatter.

**The contract** consists of the `requires` and `ensures` clauses. These are written in AnTT, Rattle's dependent type theory proof language. They are not executed at runtime. They are propositions that the AnTT checker must discharge during compilation .

**The implementation** is the function body. In the MAML integration model, the human auditor reads the contract, not the body. The local coding agent writes the body and the proof lemmas needed to connect the body to the contract.

### 3.3 Contract Clauses and What They Mean

Rattle's contract system defines several clauses and attributes. The two required for `maml:exec:rattle` blocks are `requires` and `ensures` .

**`requires { P }`** states a precondition. Every verified caller must prove `P` before calling the function. Nothing checks `P` at runtime. This is the clause that shifts the burden of proof from the callee to the caller. In the `safe_read` example, `requires idx < buf.len()` means the caller must prove that the index is in bounds before the function executes. The function itself performs no bounds check .

**`ensures { Q }`** states a postcondition. `Q` must hold if the function returns. The return value is available under the name `result`. In the example, `ensures result == buf[idx]` means the returned byte must equal the byte at the requested index .

Together, these clauses form a **contract**: if the caller satisfies `requires`, and the function returns, then `ensures` holds. The AnTT checker verifies that the implementation establishes this implication.

Rattle also provides attributes that extend the contract beyond partial correctness :

| Attribute | Meaning |
|-----------|---------|
| `#[never_panics]` | The function does not panic |
| `#[total]` | The function does not panic and terminates if no thread is starved; total code does no IO |
| `#[unconfined]` | The function may exit and perform any IO |

A `maml:exec:rattle` block that performs IO, such as reading from a file descriptor or writing to a network socket, must be `#[unconfined]`. A block that is intended to be a pure memory guard or buffer accessor should be `#[total]` or `#[never_panics]`, so that the contract covers termination and panic freedom as well as the return value.

### 3.4 What the Human Audits and What the Agent Writes

The MAML integration model divides labor between the human orchestrator and the local agent. The human auditor reads the **contract only**. The contract is short, declarative, and written in a notation that is tractable to review: `requires idx < buf.len()` can be checked by inspection in seconds.

The local agent writes the **implementation and the proof lemmas**. The agent invokes Rattle's incremental checker, strengthens loop invariants, adds AnTT lemmas, and iterates until the checker reports zero unproved goals . The agent does not need to explain the implementation to the human. It needs to produce a proof that the implementation satisfies the human-approved contract.

This division is the core value proposition of the integration. The human approves *what* the code must do. The machine verifies that the code *does* it. The signature layer proves that neither the contract nor the proof has been tampered with after approval.

### 3.5 The Complete Example, Annotated

The following block combines the frontmatter from Page 2 with a `maml:exec:rattle` fence:

````markdown
---
skill: verified_memory_guard
version: 1.0
mcp_route: /sandbox/exec
pqc_verify: true
pqc_alg: ML-DSA-87
formal_verify: true
proof_engine: antt
target_arch: x86_64-linux
---

# Specification
Human-auditable contract governing sandbox buffer bounds.

## Executable Payload
```maml:exec:rattle
fn safe_read(buf: &[u8], idx: usize) -> u8
    requires idx < buf.len()
    ensures result == buf[idx]
{
    buf.at(idx)
}
```
````

The harness processes this file in sequence:

1. Parse the frontmatter. Confirm `pqc_verify: true` and `formal_verify: true`.
2. Verify the ML-DSA-87 signature over the entire file, frontmatter included.
3. Extract the `maml:exec:rattle` block.
4. Submit the block to AnTT with `proof_engine: antt` and `target_arch: x86_64-linux`.
5. If AnTT reports unproved goals, reject the file. If it reports zero unproved goals, proceed to compilation and execution.

### 3.6 The Fence Is Not a Suggestion

A common failure mode in verification integrations is the **soft gate**: the harness checks the proof, prints a warning if it fails, and executes anyway. This defeats the purpose. A `maml:exec:rattle` block with `formal_verify: true` in the frontmatter must be **hard-gated**. If the proof fails, the block does not compile and does not execute.

Rattle's own CLI includes a `--unproved` flag for development, which allows compilation to proceed with unproved goals . The MAML harness must not expose this flag to the agent. A block that cannot be proved must be rejected, not compiled with a warning. The only acceptable outcome for a `maml:exec:rattle` block under `formal_verify: true` is a complete proof.

### 3.7 What the Fence Does Not Cover

Three boundaries must be stated explicitly:

**The contract may be wrong.** AnTT proves that the implementation satisfies the contract. It does not prove that the contract expresses the intended behavior. A `safe_read` contract that says `requires idx < buf.len()` but omits a check on `buf` being non-null or initialized would still be proved, and still be unsafe in a broader sense. The human auditor is responsible for the contract's adequacy, not for its consistency with the implementation.

**FFI calls are trusted.** Rattle's verification extends to the x86-64 Linux executable only for code written in Rattle. When a Rattle function calls an external function through the foreign function interface, verification stops at the intermediate representation. Rattle assumes the external function behaves as declared; if it does not, memory safety is not guaranteed .

**The x86 model is tested, not proven equivalent to hardware.** Proofs terminate at a formal model of x86-64 processors and Linux user-mode processes. The model has been tested against real hardware, but the correspondence is not mathematically proven . The `target_arch: x86_64-linux` directive declares the intended target; it does not verify the actual execution environment.

---

*Next: **Page 4 — Writing `requires` / `ensures` Clauses That AnTT Can Discharge** — contract patterns, common proof obligations, and the difference between contracts that prove and contracts that stall.*
