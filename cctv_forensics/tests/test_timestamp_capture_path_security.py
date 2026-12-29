import os
import json
import shutil
import subprocess
import sys
import base64
from pathlib import Path

import pytest
from cctv_forensics.m2_integrity import timestamp_capture as capture_module

from cctv_forensics.m2_integrity.timestamp_capture import (
    _validate_unredirected_capture_path,
    verify_timestamp_capture,
)


RFC3161_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "rfc3161"
LIVE_CAPTURE = RFC3161_FIXTURE / "live_capture" / "20261122T051645Z-ba878054"


def _copy_valid_capture(tmp_path):
    """Copy the genuine signed capture into a caller-owned scratch root."""
    manifest = json.loads(
        (LIVE_CAPTURE / "signed_manifest.json").read_text(encoding="utf-8")
    )
    locator = manifest["verified_snapshot"]["timestamp_capture"]
    source_manifest = LIVE_CAPTURE / "captures" / locator["relative_path"]
    capture_root = tmp_path / "captures"
    target_manifest = capture_root / locator["relative_path"]
    target_manifest.parent.mkdir(parents=True)
    shutil.copytree(source_manifest.parent, target_manifest.parent, dirs_exist_ok=True)
    return manifest, capture_root, target_manifest


def _verify_valid_capture(manifest, path, capture_root=None):
    return verify_timestamp_capture(
        path,
        manifest["public_key_pem"],
        manifest,
        capture_root=capture_root,
        tsa_ca_file=RFC3161_FIXTURE / "tsa-trust-bundle.pem",
    )


def test_valid_signed_capture_baseline_and_root_is_mandatory(tmp_path):
    manifest, capture_root, path = _copy_valid_capture(tmp_path)

    baseline = _verify_valid_capture(manifest, path, capture_root)
    assert baseline["is_valid"] is True, baseline
    assert baseline["timestamp_status"] == "TRUSTED"
    assert manifest["timestamp_provider"] == "REAL"
    assert manifest["tsa_token"]["provider_type"] == "RFC3161_QUALIFIED_TSA"

    without_root = _verify_valid_capture(manifest, path, None)
    assert without_root["is_valid"] is False
    assert "capture_root" in without_root["reason"]


@pytest.mark.parametrize("outside_root", [False, True], ids=["internal", "external"])
@pytest.mark.parametrize("supply_root", [True, False], ids=["with-root", "without-root"])
def test_valid_signed_capture_rejects_ancestor_symlink_redirection(
    tmp_path, outside_root, supply_root
):
    manifest, _, _ = _copy_valid_capture(tmp_path)
    capture_root = tmp_path / "redirected-captures"
    capture_root.mkdir()
    locator = manifest["verified_snapshot"]["timestamp_capture"]
    target = (
        capture_root / "backing" / manifest["evidence_id"]
        if not outside_root
        else tmp_path / "outside" / manifest["evidence_id"]
    )
    target.mkdir(parents=True)
    source_manifest = LIVE_CAPTURE / "captures" / locator["relative_path"]
    shutil.copytree(source_manifest.parent, target / locator["capture_id"])

    redirected_ancestor = capture_root / manifest["evidence_id"]
    redirected_ancestor.symlink_to(target, target_is_directory=True)
    redirected_path = redirected_ancestor / locator["capture_id"] / "capture_manifest.json"

    result = _verify_valid_capture(
        manifest,
        redirected_path,
        capture_root if supply_root else None,
    )
    assert result["is_valid"] is False
    if supply_root:
        assert "redirect" in result["reason"].lower() or "unsafe" in result["reason"].lower()
    else:
        assert "capture_root" in result["reason"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction test")
def test_valid_signed_capture_rejects_windows_junction_redirection(tmp_path):
    manifest, _, _ = _copy_valid_capture(tmp_path)
    capture_root = tmp_path / "junction-captures"
    capture_root.mkdir()
    locator = manifest["verified_snapshot"]["timestamp_capture"]
    target = tmp_path / "junction-target" / manifest["evidence_id"]
    target.mkdir(parents=True)
    source_manifest = LIVE_CAPTURE / "captures" / locator["relative_path"]
    shutil.copytree(source_manifest.parent, target / locator["capture_id"])

    junction = capture_root / manifest["evidence_id"]
    completed = subprocess.run(
        ["cmd.exe", "/c", "mklink", "/J", str(junction), str(target)],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        pytest.skip("Windows junction creation unavailable")
    assert junction.is_junction(), "Test did not create a junction"

    redirected_path = junction / locator["capture_id"] / "capture_manifest.json"
    result = _verify_valid_capture(manifest, redirected_path, capture_root)
    assert result["is_valid"] is False
    assert "redirect" in result["reason"].lower() or "unsafe" in result["reason"].lower()


def test_valid_signed_capture_rejects_ancestor_swap_after_path_check(
    tmp_path, monkeypatch
):
    """Swap a checked ancestor before the real no-follow file open."""
    manifest, capture_root, path = _copy_valid_capture(tmp_path)
    evidence_dir = path.parent.parent
    outside_dir = tmp_path / "outside-race-target" / manifest["evidence_id"]
    outside_dir.parent.mkdir(parents=True)
    shutil.copytree(evidence_dir, outside_dir)
    displaced_dir = evidence_dir.with_name(evidence_dir.name + "-original")

    real_reader = capture_module.read_file_bytes_no_follow
    observed = []

    def swap_then_read(candidate, *, root, max_bytes):
        os.replace(evidence_dir, displaced_dir)
        try:
            evidence_dir.symlink_to(outside_dir, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            os.replace(displaced_dir, evidence_dir)
            pytest.skip(f"Directory symlink unavailable for race test: {exc}")
        try:
            return real_reader(candidate, root=root, max_bytes=max_bytes)
        except (OSError, ValueError) as exc:
            observed.append(str(exc))
            raise

    monkeypatch.setattr(capture_module, "read_file_bytes_no_follow", swap_then_read)
    result = _verify_valid_capture(manifest, path, capture_root)
    assert result["is_valid"] is False
    assert observed and any("reparse" in item.lower() for item in observed)


def test_valid_signed_capture_rejects_artifact_swap_after_path_check(
    tmp_path, monkeypatch
):
    manifest, capture_root, capture_manifest = _copy_valid_capture(tmp_path)
    request_path = capture_manifest.parent / "request.tsq"
    outside_copy = tmp_path / "external-request.tsq"
    shutil.copyfile(request_path, outside_copy)
    displaced_file = request_path.with_name("request-original.tsq")

    real_reader = capture_module.read_file_bytes_no_follow
    observed = []
    swapped = False

    def swap_then_read(candidate, *, root, max_bytes):
        nonlocal swapped
        if Path(candidate) == request_path and not swapped:
            os.replace(request_path, displaced_file)
            try:
                request_path.symlink_to(outside_copy)
            except (OSError, NotImplementedError) as exc:
                os.replace(displaced_file, request_path)
                pytest.skip(f"File symlink unavailable for race test: {exc}")
            swapped = True
        try:
            return real_reader(candidate, root=root, max_bytes=max_bytes)
        except (OSError, ValueError) as exc:
            observed.append(str(exc))
            raise

    monkeypatch.setattr(capture_module, "read_file_bytes_no_follow", swap_then_read)
    result = _verify_valid_capture(manifest, capture_manifest, capture_root)
    assert swapped
    assert result["is_valid"] is False
    assert observed and any("reparse" in item.lower() for item in observed)


def test_disk_artifact_mutation_after_hashing_does_not_change_crypto_input(
    tmp_path, monkeypatch
):
    manifest, capture_root, capture_manifest = _copy_valid_capture(tmp_path)
    response_path = capture_manifest.parent / "response.tsr"
    token_path = capture_manifest.parent / "token.der"
    trust_anchor_path = capture_manifest.parent / "certificates" / "trust-anchor.pem"
    expected_token = token_path.read_bytes()
    expected_trust_anchor = trust_anchor_path.read_bytes()

    from cctv_forensics.m2_integrity.signer import RFC3161Client

    original_verify = RFC3161Client.verify_timestamp_token_detailed
    observed = {}

    def mutate_disk_then_verify(client, token_value, expected_imprint, **kwargs):
        # The verifier has hashed and parsed the captured artifacts at this point.
        response_path.write_bytes(b"mutated on-disk response after validation")
        observed["token"] = base64.b64decode(token_value["token_der_b64"])
        observed["trust_anchor"] = kwargs["tsa_ca_bytes"]
        return original_verify(client, token_value, expected_imprint, **kwargs)

    monkeypatch.setattr(
        RFC3161Client, "verify_timestamp_token_detailed", mutate_disk_then_verify
    )
    result = _verify_valid_capture(manifest, capture_manifest, capture_root)
    assert result["is_valid"] is True, result
    assert result["timestamp_status"] == "TRUSTED"
    assert observed["token"] == expected_token
    assert observed["trust_anchor"] == expected_trust_anchor

    monkeypatch.setattr(
        RFC3161Client, "verify_timestamp_token_detailed", original_verify
    )
    retry = _verify_valid_capture(manifest, capture_manifest, capture_root)
    assert retry["is_valid"] is False
    assert "artifact" in retry["reason"].lower()


def test_secure_open_failure_fails_closed_for_valid_capture(tmp_path, monkeypatch):
    manifest, capture_root, capture_manifest = _copy_valid_capture(tmp_path)

    def unsupported(*_args, **_kwargs):
        raise OSError("required no-follow handle access is unsupported")

    monkeypatch.setattr(capture_module, "read_file_bytes_no_follow", unsupported)
    result = _verify_valid_capture(manifest, capture_manifest, capture_root)
    assert result["is_valid"] is False
    assert "safely read" in result["reason"].lower()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing-mode test")
def test_windows_safe_handle_denies_write_and_rename_during_read(tmp_path, monkeypatch):
    import ctypes

    from cctv_forensics.m2_integrity.safe_capture_fs import read_file_bytes_no_follow

    root = tmp_path / "captures"
    target = root / "evidence" / "capture" / "artifact.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"stable bytes")
    real_loader = ctypes.WinDLL
    real_kernel32 = real_loader("kernel32", use_last_error=True)
    real_read_file = real_kernel32.ReadFile
    denied = []

    def intercept_read_file(*args):
        if not denied:
            with pytest.raises(OSError):
                target.write_bytes(b"attacker replacement")
            with pytest.raises(OSError):
                os.replace(target, target.with_name("moved.bin"))
            with pytest.raises(OSError):
                os.replace(
                    target.parent.parent,
                    target.parent.parent.with_name("moved-directory"),
                )
            denied.append(True)
        return real_read_file(*args)

    class _Kernel32Proxy:
        def __getattr__(self, name):
            if name == "ReadFile":
                return intercept_read_file
            return getattr(real_kernel32, name)

    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: _Kernel32Proxy())
    content = read_file_bytes_no_follow(
        target, root=root, max_bytes=1024
    )
    assert content == b"stable bytes"
    assert denied


def _assert_verifier_rejects(path, root):
    result = verify_timestamp_capture(
        path,
        trusted_public_key_pem="unused-for-unsafe-path",
        capture_root=root,
    )
    assert result["is_valid"] is False
    assert "redirect" in result["reason"].lower() or "unsafe" in result["reason"].lower()


def test_ordinary_capture_path_is_accepted(tmp_path):
    root = tmp_path / "captures"
    manifest = root / "evidence" / "capture" / "capture_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")

    _validate_unredirected_capture_path(manifest, root)


def test_capture_path_outside_root_is_rejected(tmp_path):
    root = tmp_path / "captures"
    root.mkdir()
    outside = tmp_path / "outside" / "capture_manifest.json"
    outside.parent.mkdir()
    outside.write_text("{}", encoding="utf-8")

    _assert_verifier_rejects(outside, root)


@pytest.mark.parametrize("outside_root", [False, True])
def test_symlinked_ancestor_is_rejected(tmp_path, outside_root):
    root = tmp_path / "captures"
    root.mkdir()

    actual = (tmp_path / "outside" if outside_root
              else root / "actual")
    actual.mkdir()

    manifest = actual / "capture_manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    redirected = root / "redirected"
    try:
        redirected.symlink_to(actual, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Directory symlink unavailable: {exc}")

    _assert_verifier_rejects(
        redirected / "capture_manifest.json",
        root,
    )


def test_symlinked_manifest_is_rejected(tmp_path):
    root = tmp_path / "captures"
    root.mkdir()

    actual = root / "real.json"
    actual.write_text("{}", encoding="utf-8")

    redirected = root / "capture_manifest.json"
    try:
        redirected.symlink_to(actual)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"File symlink unavailable: {exc}")

    _assert_verifier_rejects(redirected, root)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction test")
def test_windows_junction_ancestor_is_rejected(tmp_path):
    root = tmp_path / "captures"
    root.mkdir()

    actual = root / "actual"
    actual.mkdir()

    manifest = actual / "capture_manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    junction = root / "junction"

    completed = subprocess.run(
        ["cmd.exe", "/c", "mklink", "/J", str(junction), str(actual)],
        capture_output=True,
        text=True,
    )

    if completed.returncode != 0:
        pytest.skip("Windows junction creation unavailable")

    assert junction.is_junction(), "Test did not create a junction"

    _assert_verifier_rejects(
        junction / "capture_manifest.json",
        root,
    )


def test_symlinked_artifact_ancestor_is_rejected(tmp_path):
    root = tmp_path / "captures"
    real = root / "capture" / "real"
    real.mkdir(parents=True)

    artifact = real / "request.tsq"
    artifact.write_bytes(b"test-artifact")

    alias = root / "capture" / "alias"
    try:
        alias.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Directory symlink unavailable: {exc}")

    with pytest.raises(ValueError, match="symlink|redirect|unsafe"):
        _validate_unredirected_capture_path(
            alias / "request.tsq",
            root / "capture",
        )
