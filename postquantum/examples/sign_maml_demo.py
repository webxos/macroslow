#!/usr/bin/env python3
"""
Demo: sign a sample MAML block with ML-DSA-87 and verify it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "auth3"))

from maml_signer import MAMLQuantumSigner, embed_signature_header


SAMPLE_MAML = """# Example executable MAML workflow
```maml:exec{lang="python", target="hello.py"}
print("Signed by ML-DSA-87 — Macroslow AUTH 3.1-PQC")
```
"""


def main():
    signer = MAMLQuantumSigner(sig_alg="ML-DSA-87")
    public_key, signature = signer.sign_maml_block(SAMPLE_MAML)

    ok = signer.verify_maml_block(SAMPLE_MAML, public_key, signature)
    assert ok

    signed_doc = embed_signature_header(SAMPLE_MAML, public_key, signature)
    print("✓ ML-DSA-87 signature created and verified")
    print(f"  Public key bytes : {len(public_key)}")
    print(f"  Signature bytes  : {len(signature)}")
    print("\n--- Signed document preview (first 400 chars) ---\n")
    print(signed_doc[:400] + "...")


if __name__ == "__main__":
    main()
