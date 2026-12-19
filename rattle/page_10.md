# Page 10 of 10 — Conclusion and Next Steps

## What the Integration Delivers, What It Does Not, and the Concrete Work Items for a Macroslow Deployment

### 10.1 The Two-Layer Trust Model, Restated

This guide began with a single observation: MAML's ML-DSA-87 signature layer proves **who** authored a payload and that it has not been tampered with, but it says nothing about **what the code does**. Rattle's AnTT proof assistant proves what the code does down to x86-64 machine bytes, but it does not prove who approved the contract or that the contract means what the human intended.

The integration described across Pages 1–9 combines the two layers so that each covers the other's blind spot. Frontmatter proof gates (`formal_verify`, `proof_engine`, `target_arch`) turn the YAML header into a checkpoint. The `maml:exec:rattle` fence isolates blocks that carry a proof obligation. The autonomous agent loop discharges that obligation against a human-auditable contract. The sealing step binds the signature and the proof record into a single portable artifact. The harness parser enforces the gate without a bypass. The `SKILL.md` wrapper teaches the agent the loop and the prohibitions.

The result is a `.maml.md` file that carries two independent guarantees: **provenance and integrity** from ML-DSA-87, and **functional correctness with respect to the contract** from AnTT. Neither guarantee is absolute, and Pages 6 and 9 state the boundaries explicitly. But together they close a gap that signature-only MAML leaves open.

### 10.2 What the Integration Delivers

Five concrete capabilities are now available to a Macroslow deployment:

**Contract as the human-auditable artifact.** The human orchestrator reads a short `requires` / `ensures` clause—`requires idx < buf.len()`, `ensures result == buf[idx]`—and approves it. The local agent writes the implementation and the proof lemmas. The human does not need to read the generated Rust, and the machine does not need to trust the human's reading of it.

**Compile-time enforcement.** A `maml:exec:rattle` block with `formal_verify: true` does not compile or execute unless AnTT reports zero unproved goals. The no-bypass rule (Page 7) forbids `--unproved`, `proved = False`, and contract weakening. A failed proof is a rejected block, not a warning.

**Incremental verification that fits an agent loop.** AnTT's incremental checks run in under 100 milliseconds, and `--only PREFIX` narrows them to specific functions. The agent's edit-check cycle is practical rather than batch-bound, which is what makes autonomous proof synthesis viable.

**Single portable sealed artifact.** The sealed bundle—source, contract, proof record, binary, and ML-DSA-87 signature—is self-contained. A verifier checks the signature and the contract hash in two steps. The gateway does not re-run AnTT; it trusts the sealed proof record produced under the no-bypass rule.

**Post-quantum provenance over verified code.** The ML-DSA-87 signature is the NIST FIPS-204 Level 5 scheme, approved for CNSA 2.0 and classified use. A sealed bundle carries provenance that is expected to remain secure against quantum adversaries, alongside a proof that the code satisfies its contract.

### 10.3 What the Integration Does Not Deliver

The conclusion must repeat the limitations that Pages 6 and 9 develop in detail, because overclaiming is the most likely failure of a verification integration:

**It does not prove the contract is the right contract.** AnTT proves that the implementation satisfies the contract. It does not prove that the contract expresses the intended behavior. A `safe_read` contract that omits a precondition on buffer initialization would be proved and still be unsafe in a broader sense. Human oversight of the specification remains necessary.

**It does not make AnTT infallible.** Anthropic's threat model states that no person has read the AnTT kernel line by line, and that stale caches have allowed false statements to pass verification in testing. The proof gate is only as strong as the checker it invokes.

**It does not prove the frontend is correct.** Rattle's formal semantics begin at MIR. The surface-to-MIR translation is trusted. A frontend bug would verify the wrong program.

**It does not prove the x86 model matches silicon.** Proofs terminate at a formal model of x86-64 and Linux. The correspondence is tested, not proved. The `target_arch: x86_64-linux` directive constrains the declared target; it does not verify the actual execution environment.

**It does not close the FFI boundary.** A block that calls external code has verification that stops at MIR. The external function's declared contract is an assumption.

**It does not rule out resource exhaustion.** A verified program can still abort by running out of stack, heap, or threads.

**It is not production-audited.** Rattle is a research preview, not maintained, and not security-audited. The integration is suitable for sandboxed, x86-64-constrained workloads where a failed proof is acceptable and a bypassed proof is not.

### 10.4 Concrete Work Items for a Macroslow Deployment

A deployment that wants to move from this guide to a working implementation has seven work items. They are ordered by dependency, not by importance.

**Item 1 — Provision the Rattle toolchain.** Compile Rattle from source (expected 4–6 hours on a 12-core, 32 GiB machine) or build it into a trusted image. Pin the AnTT version. Document the trusted base: which AnTT, which Bazel cache policy, which x86 model. This is the prerequisite for every other item.

**Item 2 — Extend `maml_signer.py` to sign bundles.** The existing signer covers `.maml.md` files. It must be extended to canonicalize the four payload files (source, contract, proof record, binary) with a domain-separation context string such as `macroslow-maml-rattle-v1`, and to write a detached `signature.mldsa87`. The canonicalization must be deterministic and documented so that OpenSSL 3.5+ can verify the same stream.

**Item 3 — Implement the harness parser (Page 7).** Frontmatter validation, `maml:exec:rattle` extraction with nested-fence handling, AnTT invocation in verdict mode, structured `ProofResult` output, and the no-bypass enforcement. The parser is the component that turns the guide's rules into code.

**Item 4 — Write the `skills/maml-rattle/SKILL.md` wrapper (Page 8).** The five-section skill with the forbidden-actions list. Inject it into the agent's context when a `maml:exec:rattle` task is assigned. Enforce the contract-hash comparison before and after agent work.

**Item 5 — Update the MCP gateway.** Add the three verification checks (signature, contract hash, proof record) and the target-architecture constraint. The gateway verifies the seal; it does not re-run AnTT.

**Item 6 — Document the contract adequacy review.** For each `maml:exec:rattle` block, record who approved the contract, what it means in business terms, the FFI inventory, and the resource-exhaustion policy. This is the documentation that makes `formal_verify: true` a proof of something specific rather than a proof of correctness.

**Item 7 — Decide the cache policy.** AnTT and Bazel caches must not be shared across agents or jobs that are not mutually trusted. Invalidate the AnTT cache whenever a contract hash changes. Schedule periodic cache-free verification of previously proved blocks. Document the policy alongside the trusted base.

### 10.5 The Next Piece to Build

Two pieces are candidates for immediate work, and they are independent of each other:

**The harness parser (Item 3)** is the larger piece. It is the component that enforces the proof gate, and without it the frontmatter directives from Page 2 are documentation rather than enforcement. A Python implementation that wraps the Bazel invocation and produces `ProofResult` objects is the natural starting point.

**The `SKILL.md` wrapper (Item 4)** is the smaller piece. It is the component that teaches the agent the loop and the prohibitions, and it can be written and tested against a single `safe_read` block before the parser is complete. It is the right first deliverable for a team that wants a working demonstration of the loop before committing to the parser.

Neither piece is sufficient alone. The parser without the skill is enforcement without instruction; the skill without the parser is instruction without enforcement. Together they implement the loop from Page 5 and the gate from Page 7.

### 10.6 Closing

The value of the Rattle integration is not that it makes `.maml.md` files "verified." It is that it makes the **human's contract enforceable by machine**—so that a human auditor can approve a short specification and know that the implementation that executes in the sandbox is one that a proof checker has connected to that specification, under stated assumptions, within stated boundaries.

Those boundaries are real. The checker is trusted, not proven. The contract may be wrong. The x86 model is tested, not proved equivalent to hardware. The FFI boundary is an assumption. Resource exhaustion is not ruled out. Rattle is a research preview, not a production-audited tool.

Within those boundaries, the two-layer trust model works: ML-DSA-87 proves provenance, AnTT proves correctness against the contract, and the seal binds both into a single portable file. That is the contribution this guide documents, and that is the claim the Macroslow deployment can honestly make.

---

*End of the ten-page guide. See the accompanying whitepaper, the `LICENSE` (MIT), and the logo for the full repository package.*
