"""P0 import-isolation tests; all fixtures here are synthetic source text."""

from pathlib import Path

from m4_standalone.import_isolation import scan_imports


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PROJECT_ROOT / "m4_standalone"


def test_current_m4_standalone_package_has_no_forbidden_imports():
    assert scan_imports(PACKAGE_ROOT) == []


def test_synthetic_nested_static_import_is_rejected(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "sample.py").write_text(
        "from cctv_forensics.m1_ingest.intake import IntakeService\n",
        encoding="utf-8",
    )
    violations = scan_imports(tmp_path)
    assert len(violations) == 1
    assert "cctv_forensics.m1_ingest" in violations[0].detail


def test_synthetic_nested_importlib_dynamic_import_is_rejected(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "sample.py").write_text(
        "import importlib as loader\n"
        "module = loader.import_module('cctv_forensics.m3_engine.registry')\n",
        encoding="utf-8",
    )
    violations = scan_imports(tmp_path)
    assert len(violations) == 1
    assert "forbidden dynamic import" in violations[0].detail


def test_synthetic_unresolved_dynamic_import_is_rejected(tmp_path):
    (tmp_path / "sample.py").write_text(
        "from importlib import import_module as load\n"
        "module = load(runtime_module_name)\n",
        encoding="utf-8",
    )
    violations = scan_imports(tmp_path)
    assert len(violations) == 1
    assert "unresolved dynamic import" in violations[0].detail


def test_synthetic_legacy_m4_and_api_imports_are_rejected(tmp_path):
    (tmp_path / "sample.py").write_text(
        "import cctv_forensics.m4_geometry.operations\n"
        "from cctv_forensics.api import routes\n",
        encoding="utf-8",
    )
    violations = scan_imports(tmp_path)
    assert len(violations) == 2
