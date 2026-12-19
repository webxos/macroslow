# Page 8 of 10 — `SKILL.md` Wrapper

## Teaching a Local Agent to Auto-Prove `.maml.md` Contracts

### 8.1 Why a Skill Wrapper Is Necessary

Rattle was released in December 2026, long after the training cutoffs of most coding models. No model has seen millions of Rattle repositories during pretraining. Anthropic's response was to ship `AGENTS.md`, `CLAUDE.md`, and a `skills/` directory alongside the compiler so that agents can load workflow instructions at runtime rather than relying on latent knowledge .

The `SKILL.md` wrapper for Macroslow serves the same purpose at one level of abstraction higher. It does not teach an agent Rattle syntax from scratch. It teaches an agent **how to operate the MAML verification loop**: which files to read first, how to invoke the incremental checker, what to do with open goals, and—most critically—what the agent is **forbidden** from doing when a proof stalls.

### 8.2 What the Upstream `skills/rattle/SKILL.md` Contains

Anthropic's own skill file establishes a disciplined multi-round proof cycle rather than one-shot generation . Its key instructions are:

**Load the manual once.** The agent reads `rattle/docs/GUIDE.md`—noted as approximately 5,000 tokens—alongside boilerplate imports and contract rules in `SKILL.md` .

**Iterate per function via Bazel.** After writing specs, code, and contracts, the workflow calls `bazel run //PACKAGE:NAME.dev` with prefix filters so the compiler prints each remaining open goal and the exact facts in scope .

**Expect many rounds.** The skill explicitly tells agents that open goals are normal and to expect **twenty runs or more** to close them one at a time .

**Never fake a green build.** The skill strictly forbids weakening an `ensures` clause, tightening a `requires` clause, or sneaking in `proved = False`, `unproved`, or axioms .

That last instruction is the upstream equivalent of the Macroslow no-bypass rule from Page 7. The MAML `SKILL.md` wrapper must carry it forward and make it enforceable.

### 8.3 The Macroslow `SKILL.md` Structure

The wrapper lives at `skills/maml-rattle/SKILL.md` in the Macroslow repository. It has five sections:

```markdown
---
name: maml-rattle-verifier
description: Prove maml:exec:rattle contracts using AnTT and seal verified bundles
---

# MAML Rattle Verifier

## 1. Before You Start
## 2. The Verification Loop
## 3. Handling Open Goals
## 4. Forbidden Actions
## 5. Reporting Failure
```

The frontmatter `name` and `description` are what the agent harness uses to route a task to this skill. The body is what the agent reads once loaded.

### 8.4 Section 1: Before You Start

This section tells the agent what to read and what to confirm before touching any code:

```markdown
## 1. Before You Start

Read these files in order:
1. `rattle/docs/GUIDE.md` — the Rattle language and contract syntax
2. `rattle/docs/THREAT_MODEL.md` — what Rattle does and does not prove
3. The target `.maml.md` frontmatter — confirm `formal_verify: true`,
   `proof_engine: antt`, `target_arch: x86_64-linux`
4. The target `maml:exec:rattle` block — read the `requires` and `ensures`
   clauses. These are immutable. You will not edit them.

Confirm before proceeding:
- The contract hash matches the `source_hash` recorded by the harness.
- The function signature in the block matches the signature in the contract.
- If the block has no `#[total]` or `#[never_panics]` attribute and performs
  no IO, add `#[total]` before attempting the proof.
```

The instruction to add `#[total]` is a **strengthening**, not a weakening. It increases the proof obligation. The agent is permitted to make the contract harder to satisfy; it is never permitted to make it easier.

### 8.5 Section 2: The Verification Loop

This section encodes the loop from Page 5 as explicit agent instructions:

```markdown
## 2. The Verification Loop

For each `maml:exec:rattle` block:

1. Write the Rattle function body to match the signature and contract.
2. Write the required AnTT definitions to `specs/` if the contract refers
   to vocabulary that does not yet exist. The contract's `ensures` clause
   may only refer to `result`, arguments, `specs/`, and `types/`.
3. Run: `bazel run //<package>:<function>.dev -- --only <function>`
4. Read the open goals printed by the build. Each goal states what is
   known at that point in the code and what must be shown.
5. Fill the goals:
   - For branch goals, use `proof:elim` with one arm per branch.
   - For arithmetic and equality goals, try `grind_qf`.
   - For loop goals, add an invariant to `proofs/Invariants.antt`.
   - For termination goals under `#[total]`, add a decreasing measure.
6. Rebuild incrementally. Repeat until zero unproved goals remain.
7. Run the verdict build: `bazel build //<package>:<function>`
8. Only after the verdict build exits 0, invoke `maml_signer.py` to seal.
```

Step 8 is the boundary between the agent's work and the harness's work. The agent does not seal its own output. The harness seals after confirming the verdict build.

### 8.6 Section 3: Handling Open Goals

Open goals are the normal state of an incomplete proof. The skill must tell the agent how to read them and what each category means:

```markdown
## 3. Handling Open Goals

An open goal is not an error. It is a fact the compiler needs you to prove.

Read the goal output carefully. Each goal shows:
- `known.*` — facts available at this point in the code
- The proposition to prove

Common goal patterns:

**Branch goal**: `known.if-x-y.branch` says which way an `if` went.
Use `proof:elim` to split into arms, one per branch.

**Arithmetic goal**: The proposition involves `+`, `-`, `<`, `==` on
numbers. Try `grind_qf` first. If it stalls, add intermediate equalities
as `prove!` statements.

**Loop goal**: The goal arises from a loop body. Add an invariant to
`proofs/Invariants.antt` that holds on entry and is preserved by each
iteration.

**Termination goal**: Under `#[total]`, the goal asks for a decreasing
measure. Add one to `proofs/Invariants.antt`.

**Specification goal**: The contract refers to a `specs/` function that
does not exist. Write the AnTT definition. It must model the operation
the contract describes, not copy the Rattle implementation.
```

The last pattern is the most common source of stalls in new MAML blocks. A contract that says `ensures result == buf[idx]` requires a `specs` definition of indexing. The agent must write that definition in AnTT, not assume it exists.

### 8.7 Section 4: Forbidden Actions

This is the most important section. It must be unambiguous and enforceable:

```markdown
## 4. Forbidden Actions

You MUST NOT do any of the following, under any circumstances:

1. **Edit the `requires` or `ensures` clauses.** The contract is the
   human-auditable specification. If you change it, the proof no longer
   applies to what the human approved.

2. **Add or remove attributes to weaken the proof obligation.** Adding
   `#[unconfined]` to a `#[total]` function is a weakening. Removing
   `#[total]` is a weakening. Adding `#[never_panics]` is a strengthening
   and is allowed.

3. **Pass `--unproved` or any equivalent flag to the checker.** Rattle's
   CLI accepts `rattle build --unproved`, which compiles without proofs
   and carries zero safety guarantees . This flag is
   forbidden in the MAML harness.

4. **Use `proved = False` in a Bazel rule.** This is a bypass.

5. **Introduce axioms to close a goal.** Axioms are assumed without
   proof. If a goal requires an axiom, report failure. The contract may
   be underspecified, or the proof may need a different approach.

6. **Weaken a `requires` clause to make a caller's proof easier.**
   Tightening a `requires` clause is allowed (it makes the function
   harder to call but easier to prove). Weakening it is forbidden.

If you cannot close a goal without violating these rules, stop and
report failure. A failed proof is an acceptable outcome. A bypassed
proof is not.
```

Rule 5 deserves emphasis. AnTT supports classical axioms such as excluded middle and choice, opt-in on a per-project basis . The MAML wrapper forbids them for `maml:exec:rattle` blocks. A proof that depends on an axiom is a proof that assumes something unproven. For a sandbox memory guard, that assumption is unacceptable.

### 8.8 Section 5: Reporting Failure

The skill must give the agent a structured way to fail:

```markdown
## 5. Reporting Failure

If you cannot close all goals without violating Section 4, report:

- The block's `fn_signature`
- The contract hash
- The list of open goals, verbatim from the build output
- For each goal: why you could not close it
  (missing spec vocabulary, inconsistent contract, loop invariant
  that cannot be strengthened, etc.)
- Whether you believe the contract itself is inconsistent or
  underspecified

Do NOT:
- Modify the contract
- Seal the bundle
- Execute the binary

The harness will reject the file and return your report to the human
orchestrator.
```

This makes failure **legible**. A human auditor reading the report sees exactly where the proof stalled and why. The agent does not need to explain the implementation; it needs to explain the obstacle.

### 8.9 How the Harness Loads and Enforces the Skill

The `SKILL.md` file is not self-enforcing. The harness must:

1. **Inject** the skill body into the agent's context when a `maml:exec:rattle` task is assigned.
2. **Compare** the contract hash before and after the agent's work. If the hash changed, reject the agent's output regardless of whether the proof succeeded.
3. **Inspect** the Bazel invocation log for forbidden flags (`--unproved`, `proved = False`). If found, reject.
4. **Verify** that the proof record contains no axioms (`allow-axioms` not set, no `axiom` declarations in `proofs/`).
5. **Require** a verdict build (`bazel build`), not a `.dev` build, before sealing.

The hash comparison in step 2 is the mechanical enforcement of Rule 1. The agent may claim it did not edit the contract. The hash is the arbiter.

### 8.10 What the Skill Wrapper Does Not Do

Four boundaries must be stated explicitly on this page:

**The skill does not make the agent a proof expert.** It gives the agent a disciplined loop and a clear set of prohibitions. It does not guarantee that the agent can close every goal. Many proofs will require human intervention or a contract revision.

**The skill does not validate the contract's adequacy.** An agent that proves `ensures result == 0` for a function that should return the larger of two numbers has followed every rule in the skill and produced a useless proof. The human auditor is responsible for the contract's meaning.

**The skill does not prevent the agent from writing a wrong implementation that satisfies a weak contract.** The proof binds the implementation to the contract. If the contract is weak, the proof is weak. The skill cannot fix a bad specification.

**The skill cannot detect a compromised AnTT kernel.** Anthropic's threat model acknowledges that no person has read the AnTT kernel line by line, and that stale caches have allowed false statements to pass verification in testing . The skill enforces the loop; it does not make the checker infallible.

---

*Next: **Page 9 — Failure Modes, Limitations, and the x86-64 Linux Constraint** — what breaks, what is trusted rather than proven, and how to decide when Rattle is the wrong tool.*
