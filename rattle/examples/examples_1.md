# `examples.md` — Ten Rattle-in-MAML Use Cases with Worked Examples

## How to Read This File

Each example below shows a `maml:exec:rattle` block embedded in a `.maml.md` file. The **contract** (`requires` / `ensures`) is what the human auditor reads. The **implementation** is what the local agent writes and proves. The **why it matters** section explains the concrete operational value of the pattern.

All examples assume the frontmatter from Page 2 of the guide:

```yaml
---
skill: <name>
version: 1.0
mcp_route: /sandbox/exec
pqc_verify: true
pqc_alg: ML-DSA-87
formal_verify: true
proof_engine: antt
target_arch: x86_64-linux
---
```

---

## Example 1 — Sandbox Buffer Bounds Guard

**Use case:** A verified memory accessor for a sandbox that processes untrusted byte streams.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn safe_read(buf: &[u8], idx: usize) -> u8
    requires { idx < length buf.now }
    ensures { result ≡ specs.byte_at buf.now idx }
{
    buf.at(idx)
}
```
````

**What the human audits:** `idx < length buf.now` and `result ≡ specs.byte_at buf.now idx`. Two lines. Readable in seconds.

**What the agent proves:** That `buf.at(idx)`—which performs no runtime bounds check—returns the byte at the requested index when the precondition holds. The proof connects `at`'s own contract to the `specs.byte_at` model .

**Why it matters:** The sandbox can execute the accessor without a runtime bounds check, because every caller must prove the index is in bounds at compile time. A caller that cannot prove it does not compile. The proof gate rejects the block; the signature gate rejects tampering .

---

## Example 2 — Saturating Arithmetic for Agent-Generated Pricing

**Use case:** An agent writes a fee calculation. The human does not trust the agent's arithmetic, but the contract is simple enough to audit.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn saturating_add(a: u64, b: u64) -> u64
    ensures { result ≡ specs.min (a +ℤ b) u64::MAX }
{
    a.saturating_add(b)
}
```
````

**What the human audits:** The result equals the mathematical sum, capped at `u64::MAX`. No overflow, no panic, no wrap-around.

**What the agent proves:** That `saturating_add` satisfies the AnTT proposition `result ≡ specs.min (a +ℤ b) u64::MAX`. The `+ℤ` is mathematical addition on integers, not machine addition. The proof must show the implementation establishes this for all `u64` inputs .

**Why it matters:** Agent-generated arithmetic is a common source of silent overflow. A `#[total]` contract proves termination and panic-freedom in addition to the `ensures` clause. The only remaining failure mode is running out of stack or heap .

---

## Example 3 — Verified Binary Search

**Use case:** An agent implements a search over a sorted array. The human wants to know that a "not found" result is actually correct, not just a failed guess.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn binary_search(arr: &[u64], target: u64) -> Option<usize>
    requires { specs.is_sorted arr.now }
    ensures {
        elim result [
        | Some i ↦ i < length arr.now × arr[i] ≡ target
        | None ↦ specs.not_contains arr.now target
        ]
    }
{
    // implementation written by agent
}
```
````

**What the human audits:** If the array is sorted, then either the result is an index where the element equals `target`, or `target` is not in the array. The `elim` syntax is AnTT's case split on the `Option` result .

**What the agent proves:** That the loop invariant maintains the search bounds, and that the termination measure decreases on every iteration. The `specs.is_sorted` precondition and `specs.not_contains` postcondition must be defined in `specs/` .

**Why it matters:** Binary search is notorious for off-by-one errors that pass casual tests. A proof that `None` means "not present" is stronger than any finite test suite. The contract is still short enough to audit by inspection.

---

## Example 4 — Post-Quantum Signature Verification Gate

**Use case:** A `.maml.md` file that verifies an ML-DSA-87 signature before allowing a payload to execute.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn verify_ml_dsa_87(
    pk: &[u8; 2592],
    msg: &[u8],
    sig: &[u8; 4627]
) -> bool
    ensures { result ≡ specs.mldsa87_verify pk msg sig }
{
    // implementation written by agent against FIPS-204
}
```
````

**What the human audits:** The result is true if and only if `specs.mldsa87_verify` says the signature is valid. The sizes match FIPS-204: 2,592-byte public key and 4,627-byte signature .

**What the agent proves:** That the implementation matches the `specs.mldsa87_verify` model. The model itself must be written in AnTT from the FIPS-204 specification.

**Why it matters:** This is the bridge between the two trust layers. ML-DSA-87 proves provenance; AnTT proves that the verification function itself is correct. A bug in the verifier would let a forged signature pass—the proof gate closes that gap .

---

## Example 5 — Memory-Safe Slice Copy

**Use case:** An agent copies a slice of bytes from one buffer to another inside a sandbox.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn copy_slice(dst: &mut [u8], src: &[u8], len: usize) -> usize
    requires {
        len ≤ length src.now ×
        len ≤ length dst.now
    }
    ensures {
        result ≡ len ×
        specs.slice_eq dst.new 0 len src.now 0 len
    }
{
    // implementation written by agent
}
```
````

**What the human audits:** Both buffers are at least `len` bytes long, and after the call the first `len` bytes of `dst` equal the first `len` bytes of `src`.

**What the agent proves:** That the copy loop maintains the invariant that `i` bytes have been copied and `i ≤ len`, and that the termination measure `len - i` decreases .

**Why it matters:** Buffer overflows in copy operations are a classic sandbox escape vector. The `requires` clause shifts the bounds proof to the caller; the `ensures` clause guarantees the copy actually happened correctly. No runtime bounds check is needed inside the function.

---

## Example 6 — Overflow-Free Midpoint Calculation

**Use case:** An agent computes the midpoint of two `u64` values for a pricing or scoring calculation.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn midpoint(bid: u64, ask: u64) -> u64
    requires { bid ≤ ask }
    ensures { result ≡ (bid +ℤ ask) / 2 }
{
    ((bid as u128 + ask as u128) / 2) as u64
}
```
````

**What the human audits:** The result is the mathematical average of `bid` and `ask`, with `bid ≤ ask`. No overflow is possible because the intermediate `u128` sum cannot exceed `2 × u64::MAX`, which fits in `u128` .

**What the agent proves:** That the `u128` arithmetic establishes the `ensures` clause, and that the cast back to `u64` is lossless because the average of two `u64` values is at most `u64::MAX`.

**Why it matters:** Naive `(bid + ask) / 2` overflows for large values. The contract proves the overflow-free version is correct. This pattern appears in fixed-point financial arithmetic where a single overflow can corrupt a ledger .

---

## Example 7 — Loop Invariant for Accumulator Sum

**Use case:** An agent computes the sum of a slice. The human wants termination and correctness proved, not tested.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn sum_slice(arr: &[u64]) -> u64
    ensures { result ≡ specs.sum arr.now }
{
    let mut acc: u64 = 0;
    let mut i: usize = 0;
    while i < arr.len()
        invariant { acc ≡ specs.sum (take i arr.now) }
        decreases { arr.len() - i }
    {
        acc = acc + arr[i];
        i = i + 1;
    }
    acc
}
```
````

**What the human audits:** The result equals the mathematical sum of the slice. The `invariant` and `decreases` clauses are part of the implementation, written by the agent, not the contract .

**What the agent proves:** That the invariant holds on entry (`i = 0`, `sum` of empty slice is 0), is preserved by each iteration, and that the loop terminates because `arr.len() - i` decreases to zero.

**Why it matters:** A loop without an invariant cannot be proved by AnTT. The agent must supply one. If the agent cannot find an invariant that AnTT accepts, the proof stalls—and the block is rejected. This is the normal failure mode for agent-generated loops .

---

## Example 8 — Verified Zlib Decompression Wrapper

**Use case:** A `.maml.md` block that wraps a verified decompression routine for a sandbox that unpacks agent-generated archives.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn safe_decompress(
    stream: &[u8],
    out: &mut [u8]
) -> Result<usize, Error>
    ensures {
        elim result [
        | Ok n ↦ (n ≤ length out.new) ×
                 (specs.twin_decode stream.now ≡ Some (take n out.new))
        | Err Error.Invalid ↦ specs.twin_decode stream.now ≡ None
        ]
    }
{
    // implementation written by agent
}
```
````

**What the human audits:** Either decompression succeeds and `n` bytes of `out` equal the reference decoder's output, or the stream is invalid and the reference decoder agrees it is invalid. The `specs.twin_decode` is a copy of the reference decoder in AnTT .

**What the agent proves:** That the implementation matches the reference decoder on every input. The zlib demo in Rattle's repository proves a full compressor and decompressor correct down to the x86 executable, with the decompression speed approximately 1.5× that of libdeflate on Zen 5 .

**Why it matters:** Decompression of untrusted data is a high-risk operation. A verified decompressor cannot write past the output buffer, cannot panic on malformed input, and cannot return data that differs from the reference specification. The `#[total]` attribute proves termination as well.

---

## Example 9 — Financial Spread Calculation with Non-Negativity

**Use case:** An agent computes a bid-ask spread for a market data pipeline.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn spread(bid: u64, ask: u64) -> u64
    requires { bid ≤ ask }
    ensures { bid + result ≡ ask }
{
    ask - bid
}
```
````

**What the human audits:** The spread is non-negative (because `bid ≤ ask`), and adding it back to `bid` recovers `ask`. The `+` in the `ensures` clause is mathematical addition on integers .

**What the agent proves:** That `ask - bid` does not underflow under the precondition, and that the result satisfies the equation. The proof is short because the contract is tight.

**Why it matters:** In a ledger, a negative spread or a lost tick can corrupt downstream calculations. The contract proves both non-negativity and conservation. The human reads two lines; the machine checks the arithmetic for all `u64` values .

---

## Example 10 — Bin Clamp for Histogram Bucketing

**Use case:** An agent computes a histogram bin index from a price and a bin count. The price can equal the maximum, which would produce an out-of-bounds index without clamping.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn clamp_bin(index: u64, count: u64) -> u64
    requires { 0 < count }
    ensures { result < count }
{
    if index < count { index } else { count - 1 }
}
```
````

**What the human audits:** Given a positive bin count, the result is strictly less than `count`. This guarantees the index is valid for any array of length `count`.

**What the agent proves:** That both branches of the `if` establish `result < count`. The proof must handle the case where `index < count` (result is `index`) and the case where `index ≥ count` (result is `count - 1`, which is less than `count` because `0 < count`) .

**Why it matters:** Histogram bucketing is a common source of panics when a price exactly equals the upper bound. The contract proves the clamp is correct for every input. The human does not need to trace the branch logic; the proof checker does it.

---

## Summary Table

| # | Pattern | Contract Core | Primary Value |
|---|---------|---------------|---------------|
| 1 | Buffer bounds guard | `idx < len` → `result ≡ byte_at` | Eliminates runtime bounds check |
| 2 | Saturating arithmetic | `result ≡ min(a+b, MAX)` | No overflow, no panic |
| 3 | Binary search | Sorted → hit/miss correct | Correctness beyond finite tests |
| 4 | ML-DSA-87 verifier | `result ≡ specs.verify` | Proves the verifier itself |
| 5 | Slice copy | `len ≤ both` → `slice_eq` | No buffer overflow |
| 6 | Midpoint | `bid ≤ ask` → `result ≡ (bid+ask)/2` | Overflow-free arithmetic |
| 7 | Accumulator loop | `result ≡ specs.sum` | Loop invariant + termination |
| 8 | Zlib decompress | Matches reference decoder | Verified untrusted input handling |
| 9 | Spread | `bid ≤ ask` → `bid + result ≡ ask` | Non-negativity + conservation |
| 10 | Bin clamp | `0 < count` → `result < count` | No out-of-bounds index |

---

## What Every Example Shares

**The human reads the contract, not the implementation.** In all ten examples, the `requires` and `ensures` clauses are short enough to audit in seconds. The implementation is the agent's responsibility, and the proof is AnTT's responsibility .

**The proof gate is hard.** A block that cannot be proved does not compile and does not execute. The `SKILL.md` wrapper forbids weakening contracts, adding axioms, or passing `--unproved` .

**The signature seals the result.** After AnTT reports zero unproved goals, `maml_signer.py` signs the bundle with ML-DSA-87. The gateway verifies the signature and the contract hash before execution .

**The boundaries are real.** Rattle is a research preview, not security-audited, and limited to x86-64 Linux. The contract may not express the intended behavior. AnTT's kernel is trusted, not proven. FFI calls are axioms. Resource exhaustion is not ruled out .
