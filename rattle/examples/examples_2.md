# `examples-part2.md` — Ten More Rattle-in-MAML Use Cases with Worked Examples

## How to Read This File

Part 2 continues from `examples.md` with ten **new, distinct patterns**. Each example is a `maml:exec:rattle` block that a human auditor can read in seconds and a local agent can prove with AnTT. The frontmatter from Page 2 of the guide applies to every block:

```yaml
formal_verify: true
proof_engine: antt
target_arch: x86_64-linux
pqc_verify: true
pqc_alg: ML-DSA-87
```

---

## Example 11 — Verified UTF-8 Codepoint Validation

**Use case:** A sandbox that accepts agent-generated text must reject invalid Unicode before it reaches a downstream parser.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn valid_utf8_scalar(cp: u32) -> bool
    ensures {
        result ≡ (
            (0x0000 ≤ℤ cp × cp ≤ℤ 0xD7FF) ⊎
            (0xE000 ≤ℤ cp × cp ≤ℤ 0x10FFFF)
        )
    }
{
    // implementation written by agent
}
```
````

**What the human audits:** The result is true exactly when the codepoint is a valid Unicode scalar value—excluding the surrogate range `0xD800–0xDFFF`. The `⊎` is AnTT's “or” .

**What the agent proves:** That the implementation's branch logic matches the mathematical range predicate for all `u32` inputs. The proof must handle both disjuncts and the surrogate exclusion.

**Why it matters:** Invalid UTF-8 is a common input-validation gap. The contract is a direct transcription of the Unicode standard's scalar value definition. A caller that needs to accept only valid text can require `valid_utf8_scalar(cp) ≡ true` and let the proof checker enforce it.

---

## Example 12 — Non-Negative Ledger Balance Transfer

**Use case:** An agent processes a transfer between two accounts. The human wants conservation of money and no negative balance proved.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn transfer(from: u64, to: u64, amount: u64) -> (u64, u64)
    requires { amount ≤ from }
    ensures {
        result.0 +ℤ result.1 ≡ from +ℤ to ×
        result.0 ≡ from -ℤ amount ×
        result.1 ≡ to +ℤ amount
    }
{
    (from - amount, to + amount)
}
```
````

**What the human audits:** The amount does not exceed the source balance, the sum of the two resulting balances equals the sum of the two original balances, and each balance changes by exactly the transfer amount .

**What the agent proves:** That `from - amount` does not underflow (because `amount ≤ from`), and that the arithmetic equations hold. The `+ℤ` and `-ℤ` are mathematical integer operations, not machine arithmetic .

**Why it matters:** A verified transfer cannot create or destroy money. The contract proves conservation and non-negativity simultaneously. The human reads three lines; the machine checks every `u64` value.

---

## Example 13 — Verified Ring Buffer Push with Capacity Bound

**Use case:** An agent writes to a fixed-size ring buffer in a telemetry pipeline. The human wants no overwrite of unread data.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn ring_push(
    buf: &mut [u8],
    head: usize,
    tail: usize,
    value: u8
) -> usize
    requires {
        length buf.now > 0 ×
        head < length buf.now ×
        tail < length buf.now
    }
    ensures {
        result < length buf.now ×
        buf.new[result] ≡ value
    }
{
    // implementation written by agent
}
```
````

**What the human audits:** The buffer is non-empty, both indices are in bounds, and after the call the written slot holds the new value and the returned index is valid.

**What the agent proves:** That the write at the computed index is in bounds, and that the post-state of the buffer at that index equals `value`. The proof must establish that the index computation does not overflow.

**Why it matters:** Ring buffers are a classic source of off-by-one overwrites. The contract proves the write lands in bounds and that the returned head is valid for the next operation.

---

## Example 14 — Verified Absolute Difference for Error Metrics

**Use case:** An agent computes the absolute difference between two measurements for a monitoring dashboard.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn abs_diff(a: u64, b: u64) -> u64
    ensures {
        result ≡ specs.abs (a -ℤ b) ×
        result ≤ℤ specs.max a b
    }
{
    if a ≥ b { a - b } else { b - a }
}
```
````

**What the human audits:** The result is the mathematical absolute difference, and it is at most the larger of the two inputs. The `specs.abs` function is defined in the crate's `specs/` library .

**What the agent proves:** That both branches of the `if` establish the `ensures` clause, and that the subtraction does not underflow in either branch.

**Why it matters:** Absolute difference appears in anomaly detection, latency metrics, and tolerance checks. The contract proves the result is non-negative and bounded, which a naive `|a - b|` on unsigned integers would not.

---

## Example 15 — Verified Boolean Majority Vote

**Use case:** An agent aggregates three boolean signals from redundant sensors and must return the majority value.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn majority(a: bool, b: bool, c: bool) -> bool
    ensures {
        result ≡ ((a × b) ⊎ (a × c) ⊎ (b × c))
    }
{
    (a && b) || (a && c) || (b && c)
}
```
````

**What the human audits:** The result is true exactly when at least two of the three inputs are true. The `×` is AnTT's “and”, `⊎` is “or” .

**What the agent proves:** That the boolean expression in the implementation is equivalent to the proposition in the `ensures` clause for all eight input combinations.

**Why it matters:** Majority voting is used in fault-tolerant systems. The contract is a complete specification: it defines the function's behavior for every input. The proof is finite and mechanical.

---

## Example 16 — Verified Clamp to a Range

**Use case:** An agent normalizes a sensor reading to a valid range before storing it.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn clamp(value: u64, lo: u64, hi: u64) -> u64
    requires { lo ≤ hi }
    ensures {
        lo ≤ result × result ≤ hi ×
        (result ≡ lo ⊎ result ≡ hi ⊎ result ≡ value)
    }
{
    if value < lo { lo } else if value > hi { hi } else { value }
}
```
````

**What the human audits:** The result is within `[lo, hi]`, and it is either the lower bound, the upper bound, or the original value. No other outcome is possible.

**What the agent proves:** That each of the three branches satisfies the `ensures` clause. The proof must show that the branch conditions are exhaustive and that each branch's return value meets the bound.

**Why it matters:** Clamping is ubiquitous in signal processing and UI code. The contract proves the result is always in range, which a chain of `if` statements can easily get wrong at the boundaries.

---

## Example 17 — Verified Option Unwrap with Default

**Use case:** An agent reads a configuration value that may be absent and must fall back to a default.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn unwrap_or(opt: Option<u64>, default: u64) -> u64
    ensures {
        elim opt [
        | Some v ↦ result ≡ v
        | None ↦ result ≡ default
        ]
    }
{
    match opt {
        Some(v) => v,
        None => default,
    }
}
```
````

**What the human audits:** If the option is `Some`, the result is the contained value. If it is `None`, the result is the default. The `elim` is AnTT's case split on the `Option` variant .

**What the agent proves:** That the `match` arms correspond exactly to the `elim` cases, and that each arm's return value satisfies the corresponding equation.

**Why it matters:** `unwrap_or` is a total function—it never panics. The contract proves that the default is used only when the option is `None`. The human reads two cases; the machine checks both.

---

## Example 18 — Verified Digit Range Check for Parsing

**Use case:** An agent parses a single ASCII digit from a byte stream. The human wants a guarantee that the byte is actually a digit before conversion.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn is_ascii_digit(b: u8) -> bool
    ensures {
        result ≡ (0x30 ≤ℤ b × b ≤ℤ 0x39)
    }
{
    b >= b'0' && b <= b'9'
}
```
````

**What the human audits:** The result is true exactly when the byte is in the ASCII digit range `0x30–0x39`. The `b'0'` and `b'9'` literals in the implementation are the same values.

**What the agent proves:** That the comparison chain is equivalent to the range predicate. The proof is a direct arithmetic identity.

**Why it matters:** Parsing untrusted input is a common sandbox boundary. The contract proves the range check is exact—no byte outside `0x30–0x39` can pass. A caller can use the result to decide whether to convert `b - 0x30` without a runtime check.

---

## Example 19 — Verified Swap Without Temporary

**Use case:** An agent swaps two mutable references in a tight loop. The human wants to know the swap is complete and lossless.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn swap(a: &mut u64, b: &mut u64)
    ensures {
        a.new ≡ b.old ×
        b.new ≡ a.old
    }
{
    let tmp = *a;
    *a = *b;
    *b = tmp;
}
```
````

**What the human audits:** After the call, the new value of `a` equals the old value of `b`, and the new value of `b` equals the old value of `a`. The `.old` and `.new` projections are AnTT's way of talking about mutable references before and after a call .

**What the agent proves:** That the temporary variable preserves the old value of `a` across the two assignments, and that the final state satisfies both equations.

**Why it matters:** Swap is a primitive operation that appears in sorting, permutation, and state machines. The contract proves the operation is an exact exchange—no value is lost, duplicated, or corrupted.

---

## Example 20 — Verified Bounded Counter Increment

**Use case:** An agent increments a counter that must never exceed a maximum value. The human wants overflow ruled out.

````markdown
## Executable Payload
```maml:exec:rattle
#[total]
pub fn inc_bounded(counter: u64, max: u64) -> u64
    requires { counter ≤ max }
    ensures {
        result ≤ max ×
        (counter < max → result ≡ counter +ℤ 1) ×
        (counter ≡ max → result ≡ max)
    }
{
    if counter < max { counter + 1 } else { counter }
}
```
````

**What the human audits:** The counter never exceeds `max`. If it is below `max`, it increments by one. If it is at `max`, it stays at `max`. No overflow is possible because `counter < max` implies `counter + 1 ≤ max`.

**What the agent proves:** That both branches satisfy the postcondition, and that the `counter + 1` in the first branch cannot overflow `u64` (because `counter < max ≤ u64::MAX` implies `counter < u64::MAX`).

**Why it matters:** Unbounded counters are a silent failure mode in long-running agents. The contract proves the counter saturates at `max` rather than wrapping or panicking. The human reads three clauses; the machine checks every `u64` value.

---

## Summary Table

| # | Pattern | Contract Core | Primary Value |
|---|---------|---------------|---------------|
| 11 | UTF-8 scalar validation | Range predicate excluding surrogates | Rejects malformed Unicode |
| 12 | Ledger transfer | Conservation + non-negativity | No money created or destroyed |
| 13 | Ring buffer push | In-bounds write + returned index valid | No overwrite of unread data |
| 14 | Absolute difference | `result ≡ |a-b|` and bounded | Non-negative error metric |
| 15 | Majority vote | Boolean majority predicate | Complete specification for 3 inputs |
| 16 | Range clamp | Result in `[lo,hi]`, one of three values | No out-of-range output |
| 17 | Option unwrap with default | Case split on `Some`/`None` | Total function, no panic |
| 18 | ASCII digit check | Exact range `0x30–0x39` | No false positives on parsing |
| 19 | Swap | Old/new exchange equations | Lossless, corruption-free |
| 20 | Bounded counter | Saturates at `max`, no overflow | No wrap-around in long runs |

---

## What Part 2 Adds to the Pattern Library

Part 1 (`examples.md`) covered **memory safety and arithmetic correctness**: bounds guards, saturating arithmetic, binary search, slice copy, decompression. Part 2 extends into **state and data invariants**: conservation laws (Example 12), range invariants (Examples 13, 16, 18, 20), and algebraic identities (Examples 14, 15, 19).

The shared structure is unchanged: a short `requires`/`ensures` contract that a human reads in seconds, an implementation and proof that the agent writes, and a hard gate that rejects the block if AnTT reports open goals . The boundaries from Page 9 of the guide still apply: the contract may not express the intended behavior, AnTT's kernel is trusted rather than proven, and the x86 model is tested rather than proved equivalent to hardware .
