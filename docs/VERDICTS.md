# Verification verdicts and exit codes

This is the canonical owner-approved B-09 rule. The verifier, API, tests, README,
and user guide must follow it.

Indexes are zero-based. The verifier evaluates every applicable layer, records
every detected failure in `all_failures`, and selects the primary verdict by the
first failing layer below. `PASS` is returned only when every required layer
passes.

## Layer precedence

| Order | Layer | Primary verdict | Required details |
|---|---|---|---|
| 1 | Whole-file digest differs from signed manifest | `FILE_HASH_MISMATCH` | `localization` described below; preserve every additional failure |
| 2 | Whole-file digest matches but signed packet bytes differ | `PACKET_MISMATCH` | packet index, signed range offset and size |
| 3 | Frame chain or Merkle root differs | `CHAIN_MISMATCH` | first failing frame index where known |
| 4 | Manifest signature invalid | `MANIFEST_SIGNATURE_INVALID` | |
| 5 | Signer does not match supplied trust anchor | `SIGNER_NOT_TRUSTED` | signer and trusted fingerprints |
| 6 | Timestamp invalid or mismatched | `TIMESTAMP_*` | provider label and verification state |

`all_failures` is an array of all detected layer failures, in precedence order.
`localization` describes the whole-file discrepancy; it does not assert semantic
meaning of media bytes.

## Whole-file mismatch localization

With only the signed manifest and supplied evidence file, report the first
signed range whose hash differs as `{kind: "packet", index, offset, size}`; if
all signed ranges match, report the first uncovered region as
`{kind: "non_packet", offset, size}`. If signed ranges cannot safely be read,
report `{kind: "structural"}` and a safe reason. These are affected signed or
uncovered ranges, not exact byte-difference locations. Report an exact
first-differing-byte offset only when a pristine comparison copy is supplied.
Never infer a byte offset from a range start.

## Non-failure but non-PASS states

| Situation | Verdict | Exit |
|---|---|---:|
| Integrity consistent, signer trust anchor not supplied | `INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED` | 10 |
| Timestamp present but trust cannot be checked | `TIMESTAMP_UNVERIFIED` | 10 |
| `TEST_TSA` or `SIMULATED` timestamp | `TIMESTAMP_NOT_INDEPENDENT` | 10 |

Timestamp labels are `REAL`, `TEST_TSA`, and `SIMULATED`. Only verified `REAL`
timestamps can establish independent time evidence.

## Tamper matrix

| Case | Primary verdict | Localization |
|---|---|---|
| T1 one byte changed inside a packet | `FILE_HASH_MISMATCH` | first differing signed packet range (index, offset, size) |
| T2 a whole packet removed | `FILE_HASH_MISMATCH` | packet range or `structural` |
| T3 two equal-sized packets swapped | `FILE_HASH_MISMATCH` | first differing signed packet range |
| T4 file truncated | `FILE_HASH_MISMATCH` | first differing/missing packet range, or first non-packet region |
| T5 whole file replaced | `FILE_HASH_MISMATCH` | first differing signed packet range or first non-packet region |
| Container-only bytes changed | `FILE_HASH_MISMATCH` | first non-packet region |
| T6 rebuilt chain and manifest with a new key | `SIGNER_NOT_TRUSTED` with anchor; `INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED` without | none |

## CLI exit codes

| Code | Meaning |
|---:|---|
| 0 | `PASS` only |
| 10 | Integrity-consistent but unverified, or test/simulated time not independent |
| 20 | Any verification failure |
| 64 | Usage or input/output error |

The platform API returns the same primary verdict names and includes
`all_failures` and `localization` for integrity failures.
