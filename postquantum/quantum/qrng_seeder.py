"""
qrng_seeder.py — Quantum-augmented entropy for Macroslow /quantum

Mixes simulated quantum measurements (Hadamard superposition) with
OS CSPRNG entropy via SHA3-512. Suitable for seeding KEM key generation,
nonces, and 2048-AES core material when a true QRNG hardware device is
not available.
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional

try:
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
except ImportError as e:
    raise ImportError(
        "qiskit and qiskit-aer are required. "
        "Install with: pip install qiskit qiskit-aer"
    ) from e


def generate_quantum_entropy(
    num_qubits: int = 16,
    shots: int = 32,
    extra_os_bytes: int = 64,
) -> bytes:
    """
    Produce 64 bytes of mixed entropy.

    1. Run a circuit of Hadamard gates + measurement on a simulator.
    2. Concatenate the resulting bitstring with fresh os.urandom material.
    3. Hash with SHA3-512.
    """
    if num_qubits < 1 or shots < 1:
        raise ValueError("num_qubits and shots must be positive")

    qc = QuantumCircuit(num_qubits, num_qubits)
    qc.h(range(num_qubits))
    qc.measure(range(num_qubits), range(num_qubits))

    simulator = AerSimulator()
    result = simulator.run(qc, shots=shots, memory=True).result()
    bitstrings = "".join(result.get_memory())

    # Convert bitstring to bytes (big-endian)
    quantum_bytes = int(bitstrings, 2).to_bytes(
        (len(bitstrings) + 7) // 8, byteorder="big"
    )
    os_entropy = os.urandom(extra_os_bytes)

    return hashlib.sha3_512(quantum_bytes + os_entropy).digest()


def seed_from_qrng(length: int = 32) -> bytes:
    """Convenience: return exactly `length` bytes of quantum-mixed entropy."""
    full = generate_quantum_entropy()
    if length <= len(full):
        return full[:length]
    # Expand if more is requested
    out = bytearray()
    while len(out) < length:
        out.extend(generate_quantum_entropy())
    return bytes(out[:length])


if __name__ == "__main__":
    entropy = generate_quantum_entropy()
    print(f"Quantum-mixed entropy (hex): {entropy.hex()}")
    print(f"Length: {len(entropy)} bytes")
    assert len(entropy) == 64
    print("QRNG seeder self-test PASSED")
