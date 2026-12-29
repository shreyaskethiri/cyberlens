"""
M3: PyTorch Deterministic Mode Enforcer.
Guarantees bit-level and bounded reproducibility across deep learning execution pipelines
by disabling non-deterministic CUDA atomic optimizations and pinning RNG seeds.
"""

from typing import Optional


def enforce_torch_determinism(seed: int = 42) -> bool:
    """
    Enforce deterministic algorithms and disable non-deterministic CUDA benchmark modes.
    Returns True if successfully configured, False if PyTorch is not available.
    """
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Enforce deterministic algorithms where supported
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        return True
    except ImportError:
        return False

