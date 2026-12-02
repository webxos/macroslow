#!/usr/bin/env python3
"""
Minimal demo of the hybrid ML-KEM-1024 + X25519 transport.
Run from the repo root after installing requirements-pqc.txt.
"""

import sys
from pathlib import Path

# Allow import from sibling auth3 folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "auth3"))

from pqc_kem_wrapper import MacroslowPQCTransport


def main():
    transport = MacroslowPQCTransport(kem_alg="ML-KEM-1024")
    kem, pqc_pub, classical_priv, classical_pub = transport.generate_hybrid_keypair()

    plaintext = b"Macroslow post-quantum hybrid payload — 2048-AES cores seeded by ML-KEM + X25519"

    package = transport.encapsulate_and_encrypt(pqc_pub, classical_pub, plaintext)
    recovered = transport.decapsulate_and_decrypt(kem, classical_priv, package)

    assert recovered == plaintext
    print("✓ Hybrid encapsulation / decryption successful")
    print(f"  KEM algorithm : {package['kem_alg']}")
    print(f"  Ciphertext hex length : {len(package['payload'])}")
    print(f"  Recovered message : {recovered.decode()[:60]}...")


if __name__ == "__main__":
    main()
