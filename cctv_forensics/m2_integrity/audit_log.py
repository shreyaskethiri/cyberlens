"""
M2: Cryptographically Chained Append-Only Audit Logger.
Every investigative action is logged with a hash chain:
E_0 = SHA256(b"AUDIT-GENESIS-v1" || case_id)
E_n = SHA256(E_(n-1) || canonical_json(entry_payload))
"""

import hashlib
from datetime import datetime, timezone
from typing import Dict, Any, List, Tuple, Optional
from sqlalchemy.orm import Session
from cctv_forensics.database.models import AuditLog
from cctv_forensics.shared.canonical_json import canonical_json_dumps, canonical_json_sha256


AUDIT_GENESIS_PREFIX = b"AUDIT-GENESIS-v1"


def compute_audit_genesis(case_id: str) -> str:
    """Compute initial anchor for audit chain."""
    return hashlib.sha256(AUDIT_GENESIS_PREFIX + case_id.encode("utf-8")).hexdigest()


def compute_audit_entry_hash(prev_entry_hash: str, payload_dict: Dict[str, Any]) -> str:
    """
    Compute E_n = SHA256(prev_entry_hash || canonical_json(payload))
    """
    raw_prev = bytes.fromhex(prev_entry_hash)
    canon_bytes = canonical_json_dumps(payload_dict).encode("utf-8")
    return hashlib.sha256(raw_prev + canon_bytes).hexdigest()


class ForensicAuditLogger:
    def __init__(self, db: Session, case_id: str):
        self.db = db
        self.case_id = case_id

    def log_event(self, action: str, actor: str, details: Dict[str, Any]) -> AuditLog:
        """Append an event to the cryptographically linked audit chain."""
        last_log = (
            self.db.query(AuditLog)
            .filter(AuditLog.case_id == self.case_id)
            .order_by(AuditLog.seq.desc())
            .first()
        )

        if last_log is None:
            seq = 1
            prev_hash = compute_audit_genesis(self.case_id)
        else:
            seq = last_log.seq + 1
            prev_hash = last_log.entry_hash

        payload = {
            "seq": seq,
            "case_id": self.case_id,
            "action": action,
            "actor": actor,
            "details": details,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        entry_hash = compute_audit_entry_hash(prev_hash, payload)

        log_entry = AuditLog(
            seq=seq,
            case_id=self.case_id,
            prev_entry_hash=prev_hash,
            entry_hash=entry_hash,
            action=action,
            actor=actor,
            details_json=canonical_json_dumps(payload)
        )
        self.db.add(log_entry)
        self.db.commit()
        self.db.refresh(log_entry)
        return log_entry

    @classmethod
    def verify_case_audit_log(cls, db: Session, case_id: str) -> Tuple[bool, Optional[int], str]:
        """Verify the complete audit chain for a case."""
        entries = (
            db.query(AuditLog)
            .filter(AuditLog.case_id == case_id)
            .order_by(AuditLog.seq.asc())
            .all()
        )
        if not entries:
            return True, None, "Audit log empty"

        current_prev = compute_audit_genesis(case_id)
        for idx, entry in enumerate(entries):
            if entry.prev_entry_hash.lower() != current_prev.lower():
                return False, entry.seq, f"Audit chain broken at seq {entry.seq}: prev_hash mismatch"

            import json
            payload = json.loads(entry.details_json)
            recomputed = compute_audit_entry_hash(current_prev, payload)
            if recomputed.lower() != entry.entry_hash.lower():
                return False, entry.seq, f"Audit entry tampered at seq {entry.seq}: hash mismatch"

            current_prev = entry.entry_hash

        return True, None, "Audit log chain verified successfully"

