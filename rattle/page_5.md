# Page 5 of 10 — The Autonomous Agent Verification Loop

## Contract Extraction, Iterative Proof Synthesis, and Cryptographic Sealing

### 5.1 Why the Loop Must Be Autonomous

A `maml:exec:rattle` block with `formal_verify: true` creates a proof obligation that a human cannot discharge by hand at scale. AnTT's proof language is a dependent type theory with tactics, proof terms, and goal states—tractable for a machine, opaque for a reviewer under time pressure. The MAML integration therefore assigns the proof work to the local coding agent and reserves human attention for the contract alone.

Rattle was designed for exactly this division. Its repository ships with built-in agent skill definitions (`AGENTS.md` / `SKILL.md`), and Anthropic states that the language is intended to scale "with increasing model intelligence, where smarter models can assist with mechanizing the proofs for increasingly complex implementations". The autonomous loop is not an add-on to Rattle; it is the use case Rattle was built to serve.

### 5.2 Stage One: Contract Extraction

The loop begins when the harness parses the `.maml.md` file and isolates the `requires` and `ensures` clauses from each `maml:exec:rattle` block. These clauses become **immutable ground truth** for the remainder of the loop.

Extraction must produce a structured representation that the agent can consume without re-reading the markdown. In pseudocode:

```python
def extract_contract(block):
    contract = {
        "requires": parse_antt_propositions(block.requires),
        "ensures": parse_antt_propositions(block.ensures),
        "attributes": parse_attributes(block),  # #[total], #[never_panics], etc.
        "signature": block.fn_signature,
        "source_hash": sha256(block.raw_text)
    }
    return contract
```

The `source_hash` matters for sealing (Stage Three): it binds the contract to the exact text the human audited. If the agent alters the contract text at any point, the hash diverges and the seal fails.

**The agent must not modify the contract.** Rattle's own threat model is explicit that "a proof binds a program to a contract. It cannot bind the contract to the business". In the MAML loop, the contract is the human-approved specification. If the agent cannot prove the implementation against that specification, the correct outcome is a failed proof and a rejected block—not a weakened clause.

### 5.3 Stage Two: Iterative Proof Synthesis

With the contract fixed, the agent writes the Rattle function body and the AnTT proof terms. The loop is:

1. **Attempt** the proof with AnTT's default tactics.
2. **Inspect** the open goals printed by the build.
3. **Fill** each goal with a proof term, a tactic invocation, or an invariant.
4. **Rebuild** incrementally until zero unproved goals remain.

Rattle's compiler generates a **goal record type** for each function—a struct with one field per proof obligation—so proving a function is structurally like filling in a struct. The build prints each open goal along with what is known at that point in the code. For a simple `if` branch, the known facts include which way the branch went; for a loop, they include the loop invariant.

Two mechanisms accelerate the loop:

**Incremental checking.** `bazel run //PACKAGE:NAME.dev` rechecks only what changed, and `-- --only PREFIX` narrows it to specific functions. Rattle targets under 100 milliseconds from edit to binary in incremental mode, which makes the agent's edit-check cycle practical rather than batch-bound.

**Default tactics.** A default tactic can be set in `proofs/Lib.antt` to try every goal the agent has not proven manually. For many simple contracts, `grind_qf`—a tactic that searches for proofs using equalities and arithmetic—discharges the goal without any agent intervention.

When the agent encounters a goal it cannot fill, three possibilities exist:

| Situation | Correct Agent Action |
|-----------|---------------------|
| Missing invariant for a loop | Add an invariant to `proofs/Invariants.antt` |
| Missing termination measure | Add a decreasing measure for `#[total]` |
| Contract appears inconsistent or underspecified | **Stop and report failure**; do not weaken the contract |

The third row is the critical boundary. An agent that "fixes" a stalled proof by editing the `ensures` clause has defeated the entire verification model. The harness must detect contract modification by comparing `source_hash` before and after the agent's work.

### 5.4 Stage Three: Cryptographic Sealing

Once AnTT reports zero unproved goals, the harness seals the artifact. The sealing step binds two independent guarantees into a single portable file:

**Provenance and integrity** — `maml_signer.py` signs the `.maml.md` file and the compiled artifact with ML-DSA-87, the NIST FIPS-204 post-quantum signature scheme at security category 5. ML-DSA-87 produces a 4,627-byte signature and uses a 2,592-byte verification key, sizes that are practical for file-level signing.

**Mathematical correctness** — the AnTT proof record, the contract hash, and the verified x86-64 binary are bundled alongside the signed source. The proof record states which goals were discharged and under what assumptions.

The sealed artifact has the following structure:

```
sealed_block/
├── source.maml.md          # signed with ML-DSA-87
├── contract.json           # extracted requires/ensures, source_hash
├── proof_record.antt       # AnTT proof terms, goal list, checker version
├── binary.x86_64-linux     # verified executable
└── signature.mldsa87       # detached signature over all above
```

A verifier—another agent, a gateway, or a human auditor—can check the seal in two steps: verify the ML-DSA-87 signature over the bundle, then confirm that the `source_hash` in `contract.json` matches the hash of the contract text in `source.maml.md`. If both pass, the artifact is exactly the one the human approved and the proof checker verified.

### 5.5 The Loop in Operation: A Worked Trace

The following trace shows the loop for the `safe_read` block from Page 3.

**Step 1 — Extract.** The harness parses:

```
requires: idx < buf.len()
ensures:  result == buf[idx]
attribute: #[total]
```

**Step 2 — Agent writes implementation.** The agent proposes:

```rattle
#[total]
pub fn safe_read(buf: &[u8], idx: usize) -> u8
    requires { idx < length buf.now }
    ensures { result ≡ specs.byte_at buf.now idx }
{
    buf.at(idx)
}
```

**Step 3 — First build.** AnTT reports one open goal: the `ensures` clause is not yet discharged because `buf.at(idx)` has its own contract requiring `idx < length buf.now`, and the proof must connect `at`'s postcondition to `specs.byte_at`.

**Step 4 — Agent fills the goal.** The agent adds a proof term in `proofs/SafeRead.antt` that applies `at`'s contract and rewrites with the definition of `specs.byte_at`.

**Step 5 — Incremental rebuild.** `bazel run //guard:safe_read.dev` reports zero unproved goals.

**Step 6 — Seal.** `maml_signer.py` signs the file with ML-DSA-87. The bundle is written to the MCP route `/sandbox/exec`.

**Step 7 — Gate.** The harness confirms the signature and the proof record before allowing execution.

If Step 5 had reported an unproved goal that the agent could not fill, the loop would terminate with a rejection. No binary would be produced. No signature would be issued.

### 5.6 What the Loop Does Not Guarantee

Four boundaries must be stated explicitly on this page, because the autonomous loop is where overconfidence is most likely:

**The agent can write a wrong proof, and AnTT may accept it.** Anthropic's threat model acknowledges that AnTT's kernel "is new, and no person has read the kernel line by line". Stale caches have allowed false statements to pass verification in testing. The loop's guarantee is conditional on AnTT's correctness, which is trusted rather than proven.

**The unverified frontend can miscompile.** Rattle's formal semantics begin at MIR, the intermediate representation. The surface language's compilation to MIR is trusted, and Anthropic's threat model acknowledges that the frontend "can silently miscompile programs". A proof over MIR does not prove that the source-to-MIR translation was correct.

**The contract may not express the intended behavior.** AnTT proves that the implementation satisfies the contract. It does not prove that the contract says what the human meant. A `safe_read` contract that omits a check on buffer initialization would be proved and still be unsafe in a broader sense.

**FFI calls are axioms.** When a Rattle function calls external code, verification stops at the MIR boundary. The external function's declared contract is assumed, not checked.

The autonomous loop is a **correctness amplifier**, not a correctness oracle. It makes the human's contract enforceable by machine. It does not make the human's judgment infallible.

---

*Next: **Page 6 — Cryptographic Sealing** — ML-DSA-87 signature structure, the bundle format, and verification procedure for sealed `maml:exec:rattle` artifacts.*
