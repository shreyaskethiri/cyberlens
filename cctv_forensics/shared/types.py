"""
Forensic Platform Core Type Definitions.
Strict typing for determinism classes, operational tiers, and metadata.
"""

from enum import Enum
import re
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_safe_identifier(value: str, field_name: str = "identifier") -> str:
    """Reject empty, path-traversing, or malformed forensic identifiers."""
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise ValueError(
            f"Invalid {field_name}: must be 1-128 chars matching [A-Za-z0-9][A-Za-z0-9._-] without '..'"
        )
    return value


class DeterminismClass(str, Enum):
    """
    D0: Bit-exact deterministic (DSP, classical filtering).
    D1: Seeded / hardware-bounded (fixed seed PyTorch/CUDA, within numerical epsilon).
    D2: Stochastic / unconstrained (diffusion, stochastic sampling - strictly prohibited in Evidentiary Tier).
    """
    D0 = "D0"
    D1 = "D1"
    D2 = "D2"


class OperationalTier(str, Enum):
    """
    EVIDENTIARY: Deterministic, admissible under BSA Sec 63, strictly verifiable non-generative processing.

    LEAD: Investigative hypotheses, deep generative reconstruction, stamped with watermarks.
    """
    EVIDENTIARY = "evidentiary"
    LEAD = "lead"


class ParameterSource(str, Enum):
    AUTO_ESTIMATED = "auto_estimated"
    OPERATOR_SET = "operator_set"


class UserRole(str, Enum):
    ACQUIRER = "Acquirer"
    ANALYST = "Analyst"
    REVIEWER = "Reviewer"
    AUDITOR = "Auditor"
    ADMINISTRATOR = "Administrator"


class StorageLockStatus(str, Enum):
    UNLOCKED = "unlocked"
    LOCKED_COMPLIANCE = "locked_compliance"


class HashVerificationVerdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class ReplayVerdict(str, Enum):
    IDENTICAL = "IDENTICAL"
    WITHIN_TOLERANCE = "WITHIN_TOLERANCE"
    NOT_REPRODUCIBLE_BY_DESIGN = "NOT_REPRODUCIBLE_BY_DESIGN"

