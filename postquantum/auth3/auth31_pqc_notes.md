# AUTH 3.1-PQC Migration Notes

**From:** AUTH 3.0 (RSA-2048 challenge–response)  
**To:** AUTH 3.1-PQC (ML-DSA-87 signed challenges + ML-KEM hybrid transport)

## High-level changes

1. **Client key generation**  
   - Replace Web Crypto RSA-2048 (`RSASSA-PKCS1-v1_5`) with ML-DSA-87 (via WebAssembly liboqs or a future WebCrypto PQC extension).  
   - Until browser native support lands, keep a hybrid path: RSA-2048 for browser sessions + ML-DSA-87 for agent/MAML tokens.

2. **Challenge payload**  
   Canonical string becomes:

   ```
   SI-AUTH-V1.1-PQC
   origin:https://app.example.com
   purpose:login
   challenge:<32-byte-hex>
   username:<user>
   issuedAt:<ISO-8601>
   pqc_alg:ML-DSA-87
   ```

3. **Server verification**  
   - Prefer the Rust accelerator path if available; otherwise fall back to liboqs-python / native `cryptography` ML-DSA.  
   - Store only the public key (same as AUTH 3.0). No private material ever reaches the server.

4. **Session tokens**  
   - JWT (or equivalent) should be signed with ML-DSA-87 (or a hybrid RSA + ML-DSA construction during transition).  
   - HttpOnly + SameSite=Strict remains mandatory.

5. **MAML agent tokens**  
   - All executable MAML blocks and skill manifests must carry `pqc_verify: true` and a detached ML-DSA-87 signature (see `maml_signer.py`).

## Compatibility window

- Keep RSA-2048 verification active for a deprecation period so existing devices can re-register under the new scheme.  
- Log `pqc_legacy_rsa_used_total` so you can measure migration progress.

## Reference files in this folder

- `pqc_kem_wrapper.py` — hybrid key transport for encrypted payloads  
- `maml_signer.py` — detached signatures for MAML content  
