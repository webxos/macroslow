# Page 7 of 10 — Harness Parser Design

## Routing `maml:exec:rattle` Blocks Through the AnTT Checker, Handling Failures, and Enforcing the No-Bypass Rule

### 7.1 The Parser's Place in the Pipeline

The harness parser sits between the `.maml.md` file and the execution sandbox. Its job is to take a file that declares `formal_verify: true` in its frontmatter, locate every `maml:exec:rattle` block, route each block through the AnTT proof checker, and either produce a sealed bundle (Page 6) or reject the file with a structured error.

The parser must be **deterministic** and **fail-closed**. A file that cannot be parsed is a file that does not execute. A block that cannot be proved is a block that does not compile. There is no partial acceptance: either every `maml:exec:rattle` block in a file passes the proof gate, or the file is rejected.

This page specifies the parser's stages, the data structures it produces, and the enforcement rules that prevent the proof gate from being bypassed.

### 7.2 Stage One: Frontmatter Extraction and Validation

The parser begins by extracting the YAML frontmatter delimited by `---` at the start of the file. The `webxos/macroslow` repository already uses YAML frontmatter for MAML metadata, and the postquantum upgrade adds `pqc_verify: true` as a mandatory flag for executable blocks . The Rattle integration extends this same block with `formal_verify`, `proof_engine`, and `target_arch`.

The parser validates the following conditions before proceeding:

| Condition | Action if Violated |
|-----------|-------------------|
| `formal_verify: true` present and `maml:exec:rattle` blocks exist | Proceed to proof gate |
| `formal_verify: true` present but no `maml:exec:rattle` blocks | Warn and proceed (proof gate vacuous) |
| `maml:exec:rattle` blocks exist but `formal_verify` absent or false | **Reject** with configuration error |
| `proof_engine` not equal to `antt` | **Reject** with unsupported engine error |
| `target_arch` not equal to `x86_64-linux` | **Reject** with unsupported architecture error |

The third row is critical. A file that contains a `maml:exec:rattle` block but does not declare `formal_verify: true` is a **configuration inconsistency**: the fence name signals a proof obligation, but the frontmatter does not authorize the gate. The parser must treat this as an error, not as an implicit opt-out. Silently executing a Rattle block without proof checking would defeat the entire integration.

### 7.3 Stage Two: Block Extraction

With the frontmatter validated, the parser scans the markdown body for fenced code blocks whose language tag is exactly `maml:exec:rattle`. The extraction must handle nested fences correctly: a `maml:exec:rattle` block may itself contain backticks inside string literals or comments, and the parser must not terminate the block prematurely.

The extraction produces a list of `RattleBlock` objects:

```python
@dataclass
class RattleBlock:
    raw_text: str           # exact text between the fences
    fence_line: int         # line number of opening fence
    fn_signature: str       # parsed function signature
    requires: list[str]     # AnTT propositions from requires clauses
    ensures: list[str]      # AnTT propositions from ensures clauses
    attributes: list[str]   # #[total], #[never_panics], #[unconfined], etc.
    contract_hash: str      # SHA-256 of the contract text only
```

The `contract_hash` is computed over the `requires`, `ensures`, and `fn_signature` fields, **not** over the implementation body. This distinction is what allows the sealing step (Page 6) to detect contract modification by the agent without invalidating the proof when only the implementation changes.

Extraction must also handle the case where a `maml:exec:rattle` block is **malformed**—missing a closing fence, containing an unparseable contract, or declaring conflicting attributes. A malformed block is a hard error: the parser rejects the file and reports the line number and nature of the malformation.

### 7.4 Stage Three: AnTT Invocation

For each extracted block, the parser constructs an AnTT invocation. Rattle's compiler is bootstrapped from AnTT, and the proof checker is invoked through the build system . The invocation must pass:

- The block's source text, written to a temporary `.rt` file.
- The contract clauses, extracted into the crate's `specs/` and `proofs/` directories as AnTT definitions.
- The `target_arch: x86_64-linux` constraint, which selects the x86 model backend .

The parser invokes the checker in **verdict mode**, not development mode. Rattle distinguishes between `bazel run //PACKAGE:NAME.dev` (incremental, cached, for iteration) and `bazel build` (full verification, gives a verdict) . The harness must use the verdict mode. A `.dev` build that exits zero is a trial, not a proof.

The checker's output is parsed into a `ProofResult`:

```python
@dataclass
class ProofResult:
    block: RattleBlock
    verdict: Literal["proved", "unproved", "error"]
    open_goals: list[Goal]     # goals that remain unproved
    axioms: list[str]          # FFI contracts assumed, if any
    checker_version: str       # AnTT version used
    duration_ms: int
```

If `verdict == "proved"`, the block proceeds to sealing. If `verdict == "unproved"`, the file is rejected with the open goals listed. If `verdict == "error"`, the file is rejected with the checker's error message.

### 7.5 Stage Four: Failure Handling

A proof failure is not a crash. It is a **structured rejection** that the agent or human can act on. The parser must distinguish between three failure categories:

**Contract failure (unproved goals).** The checker ran and reported open goals. The parser returns the goal list, the line numbers where each goal arises, and the known facts at that point . This is the normal failure mode for an agent that has not yet completed the proof. The parser should not retry automatically; it returns the goals to the agent for the next iteration of the verification loop (Page 5).

**Configuration failure.** The frontmatter is inconsistent, the target architecture is unsupported, or the proof engine is unknown. The parser rejects immediately without invoking the checker. This saves time and produces a clear error message.

**Checker failure.** AnTT crashes, times out, or produces output that cannot be parsed. This is a **hard failure**. The parser must not treat a crashed checker as a passing proof. The file is rejected with the checker's stderr and exit code. The harness should log the failure and, if the checker is repeatedly crashing, disable the proof gate for the affected skill rather than silently bypassing it.

Rattle's own documentation warns that **stale caches** have allowed false statements to pass verification in testing . The harness must therefore invalidate the AnTT cache whenever the contract hash changes, and should periodically run a **cache-free verification** of previously proved blocks to detect cache corruption. The parser should record the cache state in the `ProofResult` so that a verifier can distinguish a fresh proof from a cached one.

### 7.6 The No-Bypass Rule

The most important enforcement rule is the **no-bypass rule**: when `formal_verify: true` is present, the harness must not expose any mechanism that allows the agent to compile or execute a `maml:exec:rattle` block without a complete proof.

Rattle's own CLI includes `rattle build --unproved`, which skips proofs and produces a binary with **no guarantees**, even for safe code . The MAML harness must not expose this flag. It must not expose `proved = False` in Bazel rules. It must not accept a frontmatter override like `allow_unproved: true`. The only acceptable configuration for a `maml:exec:rattle` block under `formal_verify: true` is a complete proof.

The parser enforces this by:

1. **Not passing** any `--unproved` or `--skip-proofs` flag to the checker.
2. **Rejecting** any `.maml.md` file that contains a `maml:exec:rattle` block with an attribute or comment that attempts to disable verification (e.g., `// unproved` or `#[unproved]`).
3. **Ignoring** any environment variable or CLI flag that would relax the proof gate, unless explicitly set by a human operator outside the agent's control.

The agent may **report** that a proof is too difficult and request a contract revision. The agent may not **bypass** the proof. A contract revision is a human decision; a proof bypass is a security failure.

### 7.7 Integration with the MCP Gateway

The parser's output feeds into the MCP gateway at the route declared in the frontmatter (`mcp_route: /sandbox/exec`). The gateway must verify the sealed bundle (Page 6) before executing the binary. The verification is:

1. **Signature check**: ML-DSA-87 signature over the canonical bundle stream.
2. **Contract hash check**: `source_hash` in `contract.json` matches the contract text in `source.maml.md`.
3. **Proof record check**: `proof_record.antt` is non-empty and contains proof terms for every goal listed.

If any check fails, the gateway rejects the execution request. The gateway does not need to re-run AnTT; it trusts the sealed proof record, which was produced by the harness under the no-bypass rule. This separation—**harness proves, gateway verifies**—keeps the execution path fast while preserving the guarantee.

The gateway must also enforce the **target architecture constraint**. A sealed bundle with `target_arch: x86_64-linux` must not be executed on any other architecture. If the sandbox environment does not match the declared architecture, the gateway rejects the request rather than executing a binary whose guarantees do not apply.

### 7.8 What the Parser Does Not Do

Three boundaries must be stated explicitly:

**The parser does not prove contracts.** It invokes AnTT and interprets the result. The proof itself is produced by the agent (Page 5) and checked by AnTT. The parser's correctness is about routing and enforcement, not about mathematical validity.

**The parser does not validate the contract's adequacy.** A contract that says `ensures result == 0` for a function that should return the larger of two numbers will be proved if the implementation returns zero. The parser checks that the contract is proved, not that the contract is the right contract.

**The parser does not verify the x86 model.** Rattle's proofs terminate at a formal model of x86-64 and Linux. The correspondence between the model and real hardware is tested, not proved . The parser enforces the `target_arch` constraint; it does not verify that the physical processor behaves as the model assumes.

---

*Next: **Page 8 — `SKILL.md` Wrapper** — teaching a local agent to auto-prove `.maml.md` contracts, the Rattle skill definitions, and the iteration cap.*
