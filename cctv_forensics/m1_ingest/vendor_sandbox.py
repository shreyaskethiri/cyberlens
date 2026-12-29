"""Fail-closed placeholder for the not-yet-implemented vendor sandbox."""

from pathlib import Path
from typing import Union


class VendorSandboxConverter:
    """API placeholder; no container or network-isolation boundary is implemented."""
    SUPPORTED_EXTENSIONS = [".dav", ".hkv", ".sec", ".264", ".265"]

    @classmethod
    def is_vendor_format(cls, file_path: Union[str, Path]) -> bool:
        ext = Path(file_path).suffix.lower()
        return ext in cls.SUPPORTED_EXTENSIONS

    @classmethod
    def convert_in_sandbox(
        cls,
        source_path: Union[str, Path],
        output_dir: Union[str, Path]
    ) -> None:
        """
        Refuse conversion until a restricted no-network container is implemented.
        """
        raise NotImplementedError(
            "Tier C vendor conversion is not implemented: no container, "
            "network isolation, or read-only evidence mount is in place."
        )

