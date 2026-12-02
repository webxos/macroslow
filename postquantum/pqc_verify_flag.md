# Mandatory PQC Verification Flag for Skills

All SKILL.md / agent manifests in Macroslow that declare executable MAML
workflows **must** include the following front-matter fields once the
postquantum upgrade is active:

```yaml
---
pqc_verify: true
sig_alg: "ML-DSA-87"          # or "SLH-DSA-SHAKE-256f" for archival
public_key_hex: "<hex>"
signature_hex: "<hex>"
hash: "SHA3-512"
---
```

## Agent behaviour

1. Before executing any `maml:exec` block, the MCP server / agent harness
   **must** verify the detached signature against the declared public key.
2. If `pqc_verify: true` is present but the signature is missing, invalid,
   or uses a classical algorithm (RSA, ECDSA, Ed25519), the payload **must**
   be rejected.
3. Legacy classically-signed skills may be accepted only during an explicit
   deprecation window controlled by an environment flag
   (`MACROSLOW_ALLOW_CLASSIC_SIG=1`).

## Implementation reference

See `postquantum/auth3/maml_signer.py` for the reference signer/verifier.
