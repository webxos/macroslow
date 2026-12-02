"""
pqc_kem_wrapper.py — Hybrid ML-KEM-1024 + X25519 → 2048-AES core derivation
Target: Macroslow /auth3 (AUTH 3.1-PQC)

Drop-in for Macroslow. Preserves the 4×512-bit CUDA AES core model while
sourcing key material from both classical and NIST Level-5 PQC secrets.
"""

from __future__ import annotations

import os
from typing import List, Tuple

try:
    import oqs
except ImportError as e:
    raise ImportError(
        "liboqs-python (oqs) is required. Install with: pip install liboqs-python"
    ) from e

from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.kdf.shake import SHAKE256
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class MacroslowPQCTransport:
    """
    Hybrid key encapsulation + 2048-AES core derivation.

    - PQC: ML-KEM-1024 (NIST FIPS 203, Category 5)
    - Classical: X25519 (defense-in-depth)
    - Symmetric: 4 × 512-bit keys for Macroslow's cascaded AES cores
    """

    def __init__(self, kem_alg: str = "ML-KEM-1024"):
        self.kem_alg = kem_alg
        if kem_alg not in oqs.get_enabled_kem_mechanisms():
            raise ValueError(
                f"{kem_alg} not enabled in this liboqs build. "
                f"Available: {oqs.get_enabled_kem_mechanisms()}"
            )

    def generate_hybrid_keypair(
        self,
    ) -> Tuple["oqs.KeyEncapsulation", bytes, X25519PrivateKey, X25519PublicKey]:
        """Generate PQC + classical keypairs."""
        kem = oqs.KeyEncapsulation(self.kem_alg)
        pqc_public_key = kem.generate_keypair()

        classical_priv = X25519PrivateKey.generate()
        classical_pub = classical_priv.public_key()

        return kem, pqc_public_key, classical_priv, classical_pub

    def derive_2048_aes_cores(
        self,
        pqc_secret: bytes,
        classical_secret: bytes,
        salt: bytes,
    ) -> List[bytes]:
        """
        Combine secrets via SHAKE-256 → 2048 bits (256 bytes).
        Split into four 512-bit (64-byte) blocks for Macroslow's 4 CUDA AES cores.
        """
        xof = SHAKE256(256)  # 256-byte output
        combined = pqc_secret + classical_secret + salt
        master_2048 = xof.finalize(combined)
        return [master_2048[i : i + 64] for i in range(0, 256, 64)]

    def encapsulate_and_encrypt(
        self,
        recipient_pqc_pub: bytes,
        recipient_classical_pub: X25519PublicKey,
        plaintext: bytes,
    ) -> dict:
        """
        Perform hybrid encapsulation and cascade AES-GCM encryption
        across the four derived core keys.
        """
        with oqs.KeyEncapsulation(self.kem_alg) as kem:
            pqc_ciphertext, pqc_shared_secret = kem.encap_secret(recipient_pqc_pub)

        ephemeral_priv = X25519PrivateKey.generate()
        classical_shared_secret = ephemeral_priv.exchange(recipient_classical_pub)

        salt = os.urandom(32)
        aes_cores = self.derive_2048_aes_cores(
            pqc_shared_secret, classical_shared_secret, salt
        )

        # Cascaded AEAD: each core encrypts the previous ciphertext
        # (using first 32 bytes of each 64-byte core as AES-256 key)
        nonce = os.urandom(12)
        ciphertext = plaintext
        for core_key in aes_cores:
            aesgcm = AESGCM(core_key[:32])
            ciphertext = aesgcm.encrypt(nonce, ciphertext, associated_data=salt)

        return {
            "pqc_ciphertext": pqc_ciphertext.hex(),
            "ephemeral_classical_pub": ephemeral_priv.public_key()
            .public_bytes_raw()
            .hex(),
            "salt": salt.hex(),
            "nonce": nonce.hex(),
            "payload": ciphertext.hex(),
            "kem_alg": self.kem_alg,
        }

    def decapsulate_and_decrypt(
        self,
        kem: "oqs.KeyEncapsulation",
        classical_priv: X25519PrivateKey,
        package: dict,
    ) -> bytes:
        """Inverse of encapsulate_and_encrypt (recipient side)."""
        pqc_ct = bytes.fromhex(package["pqc_ciphertext"])
        eph_pub = X25519PublicKey.from_public_bytes(
            bytes.fromhex(package["ephemeral_classical_pub"])
        )
        salt = bytes.fromhex(package["salt"])
        nonce = bytes.fromhex(package["nonce"])
        ciphertext = bytes.fromhex(package["payload"])

        pqc_shared = kem.decap_secret(pqc_ct)
        classical_shared = classical_priv.exchange(eph_pub)

        aes_cores = self.derive_2048_aes_cores(pqc_shared, classical_shared, salt)

        # Decrypt in reverse order of the cascade
        for core_key in reversed(aes_cores):
            aesgcm = AESGCM(core_key[:32])
            ciphertext = aesgcm.decrypt(nonce, ciphertext, associated_data=salt)

        return ciphertext


if __name__ == "__main__":
    # Minimal self-test
    transport = MacroslowPQCTransport()
    kem, pqc_pub, classical_priv, classical_pub = transport.generate_hybrid_keypair()

    msg = b"Macroslow AUTH 3.1-PQC hybrid test payload"
    package = transport.encapsulate_and_encrypt(pqc_pub, classical_pub, msg)
    recovered = transport.decapsulate_and_decrypt(kem, classical_priv, package)

    assert recovered == msg
    print("Hybrid ML-KEM-1024 + X25519 → 2048-AES self-test PASSED")
    print(f"KEM: {transport.kem_alg}")
    print(f"Payload size (hex): {len(package['payload'])} chars")
