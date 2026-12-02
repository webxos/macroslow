"""
maml_signer.py — ML-DSA-87 (Dilithium5) detached signatures for MAML blocks
Target: Macroslow /auth3 and any executable maml:exec content

Every executable MAML block should carry a detached ML-DSA-87 signature
so agents can verify integrity before execution.
"""

from __future__ import annotations

import hashlib
from typing import Tuple

try:
    import oqs
except ImportError as e:
    raise ImportError(
        "liboqs-python (oqs) is required. Install with: pip install liboqs-python"
    ) from e


class MAMLQuantumSigner:
    """
    Sign and verify MAML content with NIST FIPS 204 ML-DSA-87
    (Category 5 / CNSA 2.0 high tier).
    """

    def __init__(self, sig_alg: str = "ML-DSA-87"):
        self.sig_alg = sig_alg
        enabled = oqs.get_enabled_sig_mechanisms()
        if sig_alg not in enabled:
            raise ValueError(
                f"{sig_alg} not enabled. Available: {enabled}"
            )

    def sign_maml_block(self, maml_content: str) -> Tuple[bytes, bytes]:
        """
        Pre-hash with SHA3-512, then sign the digest.
        Returns (public_key, signature).
        """
        digest = hashlib.sha3_512(maml_content.encode("utf-8")).digest()
        with oqs.Signature(self.sig_alg) as signer:
            public_key = signer.generate_keypair()
            signature = signer.sign(digest)
        return public_key, signature

    def verify_maml_block(
        self,
        maml_content: str,
        public_key: bytes,
        signature: bytes,
    ) -> bool:
        """Verify a previously signed MAML block."""
        digest = hashlib.sha3_512(maml_content.encode("utf-8")).digest()
        with oqs.Signature(self.sig_alg) as verifier:
            return verifier.verify(digest, signature, public_key)

    def sign_with_existing_key(
        self,
        maml_content: str,
        secret_key: bytes,
    ) -> bytes:
        """Sign using a previously generated secret key (advanced use)."""
        digest = hashlib.sha3_512(maml_content.encode("utf-8")).digest()
        with oqs.Signature(self.sig_alg, secret_key=secret_key) as signer:
            return signer.sign(digest)


def embed_signature_header(
    maml_body: str,
    public_key: bytes,
    signature: bytes,
    alg: str = "ML-DSA-87",
) -> str:
    """
    Produce a MAML-style header that can be prepended to an executable block.
    Agents should parse these fields before running maml:exec content.
    """
    header = f"""---
maml_version: "1.1.0"
pqc_verify: true
sig_alg: "{alg}"
public_key_hex: "{public_key.hex()}"
signature_hex: "{signature.hex()}"
hash: "SHA3-512"
---
"""
    return header + maml_body


if __name__ == "__main__":
    sample = """# Sample MAML block
```maml:exec{lang="python"}
print("Hello from a signed MAML workflow")
```
"""
    signer = MAMLQuantumSigner()
    pk, sig = signer.sign_maml_block(sample)
    ok = signer.verify_maml_block(sample, pk, sig)
    assert ok
    print("ML-DSA-87 MAML signing self-test PASSED")
    print(f"Public key length: {len(pk)} bytes")
    print(f"Signature length:  {len(sig)} bytes")
