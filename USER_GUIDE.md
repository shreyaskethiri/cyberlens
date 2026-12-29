# PS-09 User Guide: Standalone Evidence Verification

Use the standalone verifier to check an evidence bundle against its media file:

```powershell
python -m cctv_forensics.verifier.standalone_verifier --bundle .\bundle.json --video .\evidence.mp4 --json
```

Supply `--trusted-fingerprint` or `--trusted-key` to verify signer identity,
and `--tsa-ca` to verify a genuine RFC 3161 timestamp against a trust anchor.
Embedded manifest keys alone do not establish signer trust. TEST_TSA and
SIMULATED timestamps are not independent time evidence.

Interpret the primary verdict, `all_failures`, and `localization` according to
[docs/VERDICTS.md](docs/VERDICTS.md). Primary failure verdicts, in order, are:

1. `FILE_HASH_MISMATCH`
2. `PACKET_MISMATCH`
3. `CHAIN_MISMATCH`
4. `MANIFEST_SIGNATURE_INVALID`
5. `SIGNER_NOT_TRUSTED`
6. `TIMESTAMP_TOKEN_MISMATCH` or `TIMESTAMP_INVALID`

Non-PASS states are `INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED`,
`TIMESTAMP_UNVERIFIED`, and `TIMESTAMP_NOT_INDEPENDENT`. Every evaluated
failure is returned in `all_failures` in precedence order. Failure results
include `localization` with `kind` set to `packet`, `non_packet`, or
`structural`. Range offsets identify affected ranges, not the exact changed
byte. An exact first-differing-byte offset is reported only with a pristine
comparison copy.

CLI exit codes:

- `0`: `PASS` only.
- `10`: integrity-consistent but unverified, or TEST_TSA/SIMULATED time.
- `20`: verification failure.
- `64`: usage or input/output error.
