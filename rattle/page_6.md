# Page 6 of 10 — Cryptographic Sealing

## ML-DSA-87 Signature Structure, the Bundle Format, and the Verification Procedure

### 6.1 What Sealing Accomplishes

Page 5 ended with the autonomous loop producing a verified binary. That binary is correct with respect to the contract, but correctness alone is not enough. An agent gateway or a human auditor receiving the artifact must also be able to confirm **which contract was proved** and **who approved it**. Sealing binds those two facts into a single portable bundle.

The Macroslow-PQC upgrade already establishes the signing primitive: `maml_signer.py` produces detached ML-DSA-87 signatures over executable `maml:exec` blocks, and the `pqc_verify: true` frontmatter flag instructs MCP servers and agent harnesses to reject any payload that fails verification . Rattle integration extends this same primitive to cover not just the source text but the **proof record and the compiled binary** produced by the verification loop.

### 6.2 ML-DSA-87 Parameter Sizes

ML-DSA-87 is the highest-strength parameter set of the NIST FIPS-204 module-lattice signature standard, corresponding to NIST security category 5 . Its artifact sizes are substantially larger than classical signatures, which has direct consequences for bundle design.

| Artifact | Size (bytes) |
|----------|-------------|
| Public key | 2,592 |
| Secret key (seed format) | 32 |
| Signature | 4,627 |

These figures are consistent across the FIPS-204 specification, the IETF composite signature draft, and Google's Open Source implementation summary . The signature alone is roughly 4.6 KB—large enough that a sealed bundle carrying one signature per block remains practical for file-level signing but would become unwieldy if applied per-function.

The ML-DSA-87 public key is 2,592 bytes, and the signature is 4,627 bytes . For comparison, ML-DSA-65 produces a 3,309-byte signature and a 1,952-byte public key . The choice of ML-DSA-87 over ML-DSA-65 in Macroslow is deliberate: the repository targets NIST-PQC-Level-5 and CNSA 2.0 readiness, and ML-DSA-87 is the only ML-DSA variant approved at Level 5 for classified use .

### 6.3 The Sealed Bundle Format

A sealed `maml:exec:rattle` artifact is a directory or archive with five components. The structure from Page 5 is reproduced here with the signing details filled in:

```
sealed_block/
├── source.maml.md          # the signed .maml.md file
├── contract.json           # extracted requires/ensures, source_hash
├── proof_record.antt       # AnTT proof terms, goal list, checker version
├── binary.x86_64-linux     # verified executable
└── signature.mldsa87       # detached signature over all above
```

**`source.maml.md`** is the original markdown file, including its frontmatter. It contains the `maml:exec:rattle` fence with the contract and implementation exactly as they existed when the proof succeeded. The `source_hash` in `contract.json` is computed over the **contract text only**—the `requires` and `ensures` clauses and the function signature—not over the entire file. This distinction matters: the proof binds the implementation to the contract, and the signature binds the whole file. If the implementation changes but the contract does not, the proof record is invalidated. If the contract changes, the `source_hash` diverges and the seal fails.

**`contract.json`** is a machine-readable record of the human-auditable specification:

```json
{
  "skill": "verified_memory_guard",
  "function": "safe_read",
  "requires": ["idx < buf.len()"],
  "ensures": ["result == buf[idx]"],
  "attributes": ["#[total]"],
  "source_hash": "sha256:...",
  "proof_engine": "antt",
  "target_arch": "x86_64-linux"
}
```

**`proof_record.antt`** contains the AnTT proof terms that discharged the goals, the list of goals that were generated, and the checker version. Rattle's compiler generates a goal record type for each function—a struct with one field per proof obligation—and the proof is a value of that type . The proof record is the evidence that the goals were filled, not merely that the build exited zero.

**`binary.x86_64-linux`** is the compiled executable. Rattle's proofs are carried down to the x86 Linux executable through verified backends, each of which must prove that it preserves the original program's semantics . The binary is the artifact that will actually execute in the sandbox.

**`signature.mldsa87`** is the detached ML-DSA-87 signature over the concatenation of the four preceding components, in a defined order. The signature is produced by `maml_signer.py`, which the Macroslow-PQC folder provides as the ML-DSA-87 signer and verifier .

### 6.4 The Signing Procedure

Signing follows the Macroslow-PQC pattern but covers the expanded bundle rather than the markdown file alone. The procedure is:

1. **Canonicalize** the four payload files (source, contract, proof record, binary) into a deterministic byte stream. Sort the file list, normalize line endings, and prepend a domain-separation prefix.
2. **Hash** the canonical stream. ML-DSA-87 in its pure form encodes the message internally as `0x00 || len(ctx) || ctx || message`, where `ctx` is an optional context string . Macroslow should use a non-empty context string that identifies the domain, such as `macroslow-maml-rattle-v1`, so that a signature over a sealed bundle cannot be confused with a signature over some other Macroslow artifact.
3. **Sign** the hash with the ML-DSA-87 secret key using `maml_signer.py`.
4. **Write** `signature.mldsa87` into the bundle.
5. **Record** the signature in the `.maml.md` frontmatter as a detached reference, or in a sidecar metadata file if the frontmatter must remain human-readable.

The `pqc_alg: ML-DSA-87` frontmatter field from Page 2 tells the harness which algorithm to use for verification. The `pqc_verify: true` flag tells it to reject the bundle if verification fails .

### 6.5 The Verification Procedure

A verifier—another agent, an MCP gateway, or a human auditor—checks the seal in two independent steps. Both must pass.

**Step 1: Signature verification.** Reconstruct the canonical byte stream from the four payload files, using the same normalization and domain-separation prefix that the signer used. Verify `signature.mldsa87` against the stream with the ML-DSA-87 public key. If verification fails, reject the bundle. This step proves that the bundle has not been altered since signing and that it was signed by the holder of the secret key.

**Step 2: Contract hash verification.** Compute the SHA-256 hash of the contract text in `source.maml.md` and compare it to `source_hash` in `contract.json`. If they differ, reject the bundle. This step proves that the contract the human approved is the contract that was proved.

A third check is optional but recommended for high-assurance contexts: confirm that the `proof_record.antt` goal list is non-empty and that every goal has a corresponding proof term. A proof record with zero goals is suspicious for any non-trivial function; it may indicate that the checker was invoked with a flag that suppressed goal generation, or that the contract was vacuous.

OpenSSL 3.5 and later provides ML-DSA-87 verification through the `EVP_SIGNATURE-ML-DSA-87` implementation . A verifier that does not use `maml_signer.py` can still check the signature with OpenSSL, provided it reconstructs the same canonical byte stream. This interoperability matters for gateways that are not written in Python.

### 6.6 What the Signature Covers and What It Does Not

The ML-DSA-87 signature covers the canonical byte stream of the four payload files. It does **not** cover:

**The human's judgment about the contract.** The signature proves that the contract text is the one that was signed. It does not prove that the contract expresses the intended behavior. A contract that omits a critical precondition will be signed, verified, and executed—and the resulting code may still be unsafe in a broader sense.

**The correctness of AnTT.** The signature covers the proof record, but the proof record is only as trustworthy as the checker that produced it. Anthropic's threat model acknowledges that AnTT's kernel "is new, and no person has read the kernel line by line," and that stale caches have allowed false statements to pass verification in testing . The signature seals the output of a trusted checker; it does not make the checker infallible.

**The correspondence between the x86 model and real hardware.** Rattle's proofs terminate at a formal model of x86-64 processors and Linux user-mode processes . The signature covers a binary that is proved correct against that model. Nothing in the signature verifies that the physical processor behaves as the model assumes.

**The absence of FFI misbehavior.** If the Rattle code calls external functions through the foreign function interface, verification stops at the MIR boundary. The external function's declared contract is assumed, not checked. The signature covers a binary whose guarantees are conditional on those assumptions holding.

### 6.7 Signature Size and Bundle Overhead

The ML-DSA-87 signature adds 4,627 bytes to each sealed bundle . For a `.maml.md` file containing a single `maml:exec:rattle` block, this overhead is negligible relative to the binary and proof record. For a file containing many small blocks, the overhead accumulates: ten blocks would add roughly 46 KB of signatures alone, plus the proof records and binaries.

This is one reason the MAML integration model seals at the **block** level rather than the file level. A file may contain signed metadata blocks that need no proof check alongside one or more `maml:exec:rattle` blocks that do. Sealing each verified block independently keeps the signature overhead proportional to the number of verified blocks, not to the total file size. The `signature.mldsa87` file in each bundle is detached, so the bundle remains inspectable without the signature and the signature remains verifiable without re-parsing the markdown.

---

*Next: **Page 7 — Harness Parser Design** — routing `maml:exec:rattle` blocks through the AnTT checker, handling failures, and enforcing the no-bypass rule.*
