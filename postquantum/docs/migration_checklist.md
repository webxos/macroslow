# Macroslow → Post-Quantum Migration Checklist

Use this list when adding the `postquantum/` folder to your macroslow repository.

## Phase 0 — Preparation

- [ ] Clone or pull latest https://github.com/webxos/macroslow
- [ ] Copy the entire `postquantum/` directory into the repo root
- [ ] Install dependencies: `pip install -r postquantum/requirements-pqc.txt`
- [ ] (Optional) Build the Docker image: `docker build -f postquantum/Dockerfile.pqc -t macroslow-pqc .`

## Phase 1 — Cryptographic primitives

- [ ] Verify liboqs-python loads ML-KEM-1024 and ML-DSA-87
- [ ] Run `python postquantum/examples/hybrid_kem_demo.py`
- [ ] Run `python postquantum/examples/sign_maml_demo.py`
- [ ] Confirm QRNG seeder: `python -c "from postquantum.quantum.qrng_seeder import generate_quantum_entropy; print(generate_quantum_entropy().hex())"`

## Phase 2 — AUTH 3.0 → AUTH 3.1-PQC

- [ ] Review `postquantum/auth3/auth31_pqc_notes.md`
- [ ] Integrate `pqc_kem_wrapper.py` for any encrypted payloads / session material
- [ ] Replace or dual-path RSA signature verification with ML-DSA-87
- [ ] Update challenge canonical string to SI-AUTH-V1.1-PQC
- [ ] Keep RSA-2048 verification during a deprecation window
- [ ] Add Prometheus counters for legacy vs PQC usage

## Phase 3 — Skills & MAML

- [ ] Update every SKILL.md / agent manifest with `pqc_verify: true`
- [ ] Sign existing executable MAML blocks using `maml_signer.py`
- [ ] Enforce signature checks inside MCP / agent harness before `maml:exec`

## Phase 4 — Law / Compliance / Bio

- [ ] Point compliance schemas at FIPS 203 / 204 / 205 (see `law/compliance_fips.md`)
- [ ] Optionally add SLH-DSA as archival signature algorithm for long-lived records

## Phase 5 — Telemetry & Ops

- [ ] Expose `pqc_kem_encap_duration_seconds`
- [ ] Expose `pqc_maml_sig_invalid_total`
- [ ] Document the new security posture in root README and agent SKILL.md

## Phase 6 — Cleanup

- [ ] Remove or clearly mark pure RSA-2048 generators as deprecated
- [ ] Update multi-stage Dockerfiles (alchemist / full / final) to include liboqs
- [ ] Announce AUTH 3.1-PQC availability to downstream agents
