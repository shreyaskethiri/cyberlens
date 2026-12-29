"""
Structured logging configuration for digital forensic operations.
"""

import logging
import sys
from datetime import datetime, timezone


class ForensicFormatter(logging.Formatter):
    def format(self, record):
        timestamp = datetime.now(timezone.utc).isoformat()
        log_entry = {
            "timestamp": timestamp,
            "level": record.levelname,
            "module": record.module,
            "message": record.getMessage(),
        }
        if hasattr(record, "case_id"):
            log_entry["case_id"] = record.case_id
        if hasattr(record, "evidence_id"):
            log_entry["evidence_id"] = record.evidence_id
        return f"[{timestamp}] [{record.levelname:<8}] [{record.name}] {record.getMessage()}"


def setup_logger(name: str = "cctv_forensics") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(ForensicFormatter())
        logger.addHandler(handler)
    return logger


logger = setup_logger()

