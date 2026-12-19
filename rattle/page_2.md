# Page 2 of 10 — Frontmatter Proof Gates

## Enforcing Verification Alongside Post-Quantum Signatures

### 2.1 The Role of Frontmatter in `.maml.md`

Every `.maml.md` file begins with a YAML frontmatter block delimited by triple dashes (`---`). In the `webxos/macroslow` repository, this block is the machine-parsable entry point for MCP gateways, agent harnesses, and signing tools. It declares what the file *is*, *who* may execute it, and *how* it must be validated before any code runs.

The existing Macroslow-PQC upgrade already mandates `pqc_verify: true` so that MCP servers reject unsigned or classically-signed payloads. Rattle integration extends this same frontmatter block with three additional directives that turn the YAML header into a **proof gate**: a checkpoint where the harness enforces mathematical verification before compilation or execution.

### 2.2 The Three Proof Gate Directives

Add the following keys to the frontmatter of any `.maml.md` file that contains executable code:

```yaml
formal_verify: true
proof_engine: antt
target_arch: x86_64-linux
```

Each directive has a specific enforcement responsibility:

| Directive | Type | Enforcement Action |
|-----------|------|---------------------|
| `formal_verify` | Boolean | Rejects the block if the AnTT proof checker fails or reports unproved goals |
| `proof_engine` | String | Routes the code block through Rattle's incremental verification pipeline |
| `target_arch` | String | Constrains execution to Rattle's supported x86-64 Linux model |

**`formal_verify: true`** is the master switch. When set, the agent harness must invoke the AnTT checker on every `maml:exec:rattle` block in the file. If the checker exits non-zero, or if any goal remains open, the harness refuses to compile or execute the payload. This is a hard gate, not a warning.

**`proof_engine: antt`** selects the verification backend. AnTT is Anthropic's dependent type theory proof assistant, and it is the only engine Rattle currently supports. The directive exists so that future proof engines can be added without changing the harness contract. Incremental checks through AnTT complete in under 100 milliseconds, which makes the gate practical for interactive agent loops rather than batch-only workflows.

**`target_arch: x86_64-linux`** is a honesty constraint. Rattle's proofs terminate at a formal model of x86-64 processors and Linux user-mode processes. The model is tested against real hardware but not proven equivalent to it, and Rattle currently supports no other target. Declaring the architecture explicitly prevents a verified block from being routed to an unsupported environment where its guarantees would silently not apply.

### 2.3 A Complete Frontmatter Example

The following frontmatter combines the existing Macroslow-PQC signature requirements with the new proof gates:

```yaml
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
```

This block tells the harness four things in sequence:

1. **Route** the file to `/sandbox/exec` for execution.
2. **Verify** the ML-DSA-87 signature over the file contents.
3. **Check** every `maml:exec:rattle` block with AnTT.
4. **Constrain** execution to x86-64 Linux.

The order matters. Signature verification should run first because it is cheap and rejects tampered files before the more expensive proof check begins. Proof checking runs second because it rejects functionally incorrect code before any binary is produced. Only a file that passes both gates reaches the execution stage.

### 2.4 Harness Enforcement Logic

The agent harness implements the proof gate as a short-circuit validation pipeline. In pseudocode:

```python
def validate_maml_file(path):
    frontmatter = parse_yaml_frontmatter(path)
    
    if frontmatter.get("pqc_verify"):
        if not verify_mldsa87_signature(path, frontmatter["pqc_alg"]):
            return Reject("Signature verification failed")
    
    if frontmatter.get("formal_verify"):
        engine = frontmatter.get("proof_engine", "antt")
        arch = frontmatter.get("target_arch")
        if arch != "x86_64-linux":
            return Reject(f"Unsupported target_arch: {arch}")
        blocks = extract_rattle_blocks(path)
        for block in blocks:
            result = run_antt_checker(block, engine)
            if result.unproved_goals > 0:
                return Reject(f"Unproved goals in block: {result.goals}")
    
    return Accept()
```

The harness must also enforce a **no-bypass rule**: if `formal_verify: true` is present, the harness must not expose a `--unproved` flag or equivalent escape hatch to the agent. Rattle's own CLI includes `rattle build --unproved` for development convenience, but that flag carries zero safety guarantees and must be unavailable in a MAML proof-gated context.

### 2.5 Interaction with Existing PQC Frontmatter

The Macroslow-PQC upgrade already requires `pqc_verify: true` and `pqc_alg: ML-DSA-87` on executable MAML blocks. The proof gate directives are **additive**, not replacements. A file may carry:

- `pqc_verify: true` alone — signature check only, no proof check. Suitable for non-executable metadata blocks.
- `formal_verify: true` alone — proof check only, no signature check. Not recommended for any block that will execute.
- Both — full two-layer trust model. Required for any `maml:exec:rattle` block that runs in a sandbox.

The harness should treat the presence of `maml:exec:rattle` as an implicit requirement for both gates, even if the frontmatter omits one. A block that claims to be Rattle-verified but lacks `pqc_verify: true` should be rejected with a configuration error rather than silently executed.

### 2.6 What the Gate Does Not Guarantee

Three limitations must be stated explicitly in any integration that claims to enforce proof gates:

**The frontmatter is itself unsigned unless the whole file is signed.** An attacker who can modify the frontmatter can set `formal_verify: false` and bypass the proof check. This is why signature verification must cover the entire file, frontmatter included, and why `pqc_verify: true` is not optional for executable blocks.

**AnTT's kernel and elaborator are trusted, not proven.** Rattle's threat model states that AnTT's kernel "is new, and no person has read the kernel line by line". A bug in AnTT could accept a false proof. The proof gate is only as strong as the checker it invokes.

**The x86-64 Linux model is tested, not proven equivalent to real hardware.** Proofs end at a formal model. Nothing checks at runtime that the actual processor and kernel behave as the model assumes. The `target_arch` directive constrains the *declared* target; it does not verify the *actual* execution environment.

These limitations do not make the gate useless. They define its boundary. Within that boundary—a signed `.maml.md` file, checked by AnTT, targeting x86-64 Linux—the harness can reject code that fails its contract before a single machine instruction executes.

---

*Next: **Page 3 — The `maml:exec:rattle` Code Fence** — contract syntax, the `requires`/`ensures` structure, and how the fence differs from ordinary `maml:exec` blocks.*
