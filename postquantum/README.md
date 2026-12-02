# Post-Quantum MAML (PQ-MAML) Agent Skill
## 1. Zero-Trust Ingestion & Verification Rules

• Raw Markdown Ingestion: Fetch raw files directly from ://githubusercontent.com<path> to preserve exact byte offsets for signature checks.
• Pre-Execution Signature Check: Validate the detached ML-DSA-87 signature over the SHA3-512 payload digest prior to running any maml:exec block.
• No Classical Fallbacks: Prohibits downgrading key exchange to standalone RSA-2048 or ECDSA; all handshakes must enforce ML-KEM-1024 or hybrid ML-KEM-1024 + X25519.
• Preserve Metadata: Retain YAML frontmatter, maml:exec attributes, nonces, salts, and hardware flags when forwarding context.

## 2. Canonical Schema & Executable Blocks

PQ-MAML documents start with a YAML frontmatter block specifying cryptographic parameters (maml_version: "2.0.0", kem_algorithm: "ML-KEM-1024", sig_algorithm: "ML-DSA-87", symmetric_cipher: "2048-AES-GCM", etc.).
Executable code blocks bind target runtimes and verification requirements:
maml:exec{lang="python", target="example_task.py", target_dir="/quantum", pqc_verify="true"}
# Verified executable payload runs here only after ML-DSA-87 validation
Use code with caution.

## 3. Repository Routing Map


Directory / File	Cryptographic & Functional Role	Required Agent Action
/skills/SKILL.MD	Agent discovery & verification policy	Enforce ML-DSA-87 signature checks before running workflows.
/auth3	AUTH 3.1-PQC & core crypto bindings	Extract hybrid KEM wrappers and SHAKE-256 key derivation.
/quantum	Qiskit & QuTiP circuits, QRNG seeders	Extract Hadamard-superposition QRNG and PyTorch-Qiskit pipelines.
/law	Long-term compliance & audit trails	Apply stateless SLH-DSA (FIPS 205) multi-decade archival signatures.
/bio	Biomedical & genomic pipelines	Wrap telemetry in hybrid ML-KEM-1024 + 2048-AES-GCM.
/8bim	Binary serialization headers	Embed PQC signatures and KEM ciphertexts into binary headers.
README.md, page_2.md–page_10.md	Core architecture & guides	Ingest sequentially for full system context.


## 4. Reference Agent Verification Guard

Python agents (liboqs-python>=0.10.0, cryptography>=43.0.0) can utilize the PQMAMLAgentGuard class provided in /auth3/pq_maml_guard.py to verify ML-DSA-87 signatures, derive four 512-bit keys via SHAKE-256 for the 2048-AES CUDA engine, and decapsulate ML-KEM-1024 payloads. (Refer to the full repository source code in /auth3/pq_maml_guard.py for complete implementation details.)

## 5. Compliance & Stack Alignment

• NIST Standards: FIPS 203 (ML-KEM-1024), FIPS 204 (ML-DSA-87), and FIPS 205 (SLH-DSA).
• Simulation & AI: IBM Qiskit, QuTiP, PyTorch, and SQLAlchemy audit logging.
• Infrastructure: Multi-stage Docker builds (Dockerfile.alchemist, Dockerfile.final, Dockerfile.full, Dockerfile.monitor), Kubernetes/Helm, Prometheus, and NVIDIA Jetson Orin / cuQuantum.

## 6. Citation

Credit webXOS / Macroslow (https://github.com) and cite exact paths when utilizing these schemas or code patterns.
