"""Disk-byte tamper cases T1-T6 and clearly labeled bundle-metadata regressions."""

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import pytest
from pathlib import Path

from cctv_forensics.verifier.standalone_verifier import verify_bundle
from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video
from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video, extract_packet_info
from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle
from cctv_forensics.m2_integrity.chain import build_frame_chain
from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
from cctv_forensics.m2_integrity.signer import ForensicSigner, SimulatedTimeStampProvider
from cctv_forensics.shared.canonical_json import canonical_json_dumps


@pytest.fixture(scope="module")
def base_video_bundle(tmp_path_factory):
    work_dir = tmp_path_factory.mktemp("tamper_disk_test")
    base_vid = str(work_dir / "clean_base.mp4")
    generate_synthetic_cctv_video(base_vid, num_frames=30)
    bundle = build_test_baseline_bundle(base_vid, case_id="CASE-PYTEST-DISK-TAMPER")
    return {"bundle": bundle, "video_path": base_vid, "work_dir": work_dir}


def test_t1_raw_packet_byte_tamper_reports_packet_index(base_video_bundle):
    """A disk byte flip must report the signed packet index despite the file hash mismatch."""
    source = Path(base_video_bundle["video_path"])
    tampered = base_video_bundle["work_dir"] / "t1_raw_packet_byte.mp4"
    shutil.copyfile(source, tampered)
    packet = base_video_bundle["bundle"]["manifest"]["packet_ranges"][12]
    packet_offset = int(packet["packet_offset"])
    packet_size = int(packet["packet_size"])
    changed_offset = packet_offset + packet_size // 2
    with tampered.open("r+b") as video:
        video.seek(changed_offset)
        before = video.read(1)
        video.seek(changed_offset)
        video.write(bytes([before[0] ^ 1]))
    print(
        f"T1 changed bytes: offset={changed_offset}, before=0x{before[0]:02x}, "
        f"after=0x{before[0] ^ 1:02x}; packet_index=12 (0-based)"
    )

    result = verify_bundle(
        base_video_bundle["bundle"], raw_video_path=str(tampered)
    )
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert result["file_hash_mismatch"] is True
    assert result["first_failing_index"] == 12
    assert result["first_differing_packet_offset"] is None
    assert result["localization"] == {"kind": "packet", "index": 12, "offset": packet_offset, "size": packet_size}

    bundle_path = base_video_bundle["work_dir"] / "t1_bundle.json"
    bundle_path.write_text(json.dumps(base_video_bundle["bundle"]), encoding="utf-8")
    script = Path(__file__).resolve().parents[2] / "scripts" / "independent_packet_recompute.py"
    independent = subprocess.run(
        [sys.executable, str(script), "--bundle", str(bundle_path), "--video", str(tampered)],
        check=True,
        capture_output=True,
        text=True,
    )
    independent_result = json.loads(independent.stdout)
    assert independent_result["first_mismatch"]["first_failing_index"] == result["first_failing_index"]
    assert independent_result["first_mismatch"]["first_differing_packet_offset"] == result["localization"]["offset"]
    print(f"independent_packet_recompute={independent.stdout.strip()}")


def test_primary_file_hash_failure_preserves_later_untrusted_signer_failure(base_video_bundle):
    source = Path(base_video_bundle["video_path"])
    tampered = base_video_bundle["work_dir"] / "two_layer_failure.mp4"
    shutil.copyfile(source, tampered)
    packet = base_video_bundle["bundle"]["manifest"]["packet_ranges"][0]
    offset = int(packet["packet_offset"])
    with tampered.open("r+b") as evidence:
        evidence.seek(offset)
        original = evidence.read(1)
        evidence.seek(offset)
        evidence.write(bytes([original[0] ^ 1]))

    result = verify_bundle(
        base_video_bundle["bundle"],
        raw_video_path=str(tampered),
        trusted_fingerprint="f" * 64,
    )
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert [item["failure_type"] for item in result["all_failures"]] == [
        "FILE_HASH_MISMATCH", "SIGNER_NOT_TRUSTED",
    ]


def test_non_packet_container_byte_change_is_distinct_and_cli_fails(base_video_bundle):
    source = Path(base_video_bundle["video_path"])
    bundle = base_video_bundle["bundle"]
    baseline = verify_bundle(bundle, raw_video_path=str(source))
    assert baseline["verdict"] == "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED"

    ranges = sorted(bundle["manifest"]["packet_ranges"], key=lambda row: row["packet_offset"])
    cursor = 0
    gap_offset = None
    for row in ranges:
        if cursor < row["packet_offset"]:
            gap_offset = cursor
            break
        cursor = row["packet_offset"] + row["packet_size"]
    if gap_offset is None and cursor < source.stat().st_size:
        gap_offset = cursor
    assert gap_offset is not None, "synthetic MP4 must contain at least one unclassified byte"

    tampered = base_video_bundle["work_dir"] / "container_gap_tampered.mp4"
    shutil.copyfile(source, tampered)
    with tampered.open("r+b") as video:
        video.seek(gap_offset)
        original_byte = video.read(1)
        video.seek(gap_offset)
        video.write(bytes([original_byte[0] ^ 1]))
    result = verify_bundle(bundle, raw_video_path=str(tampered))
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert result["localization"]["kind"] == "non_packet"
    assert any(region["start_offset"] == result["localization"]["offset"] for region in result["unclassified_candidate_ranges"])

    bundle_path = base_video_bundle["work_dir"] / "non_packet_cli_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    cli = subprocess.run(
        [sys.executable, "-m", "cctv_forensics.verifier.standalone_verifier", "--bundle", str(bundle_path), "--video", str(tampered)],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 20
    assert "FILE_HASH_MISMATCH" in cli.stdout


def test_validly_resigned_manifest_with_wrong_evidence_digest_fails(base_video_bundle):
    bundle = copy.deepcopy(base_video_bundle["bundle"])
    original = Path(base_video_bundle["video_path"])
    baseline = verify_bundle(bundle, raw_video_path=str(original))
    assert baseline["verdict"] == "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED"

    bundle["manifest"]["file_sha256"] = "0" * 64
    bundle["manifest"] = EvidenceManifestManager.sign_manifest(bundle["manifest"], ForensicSigner())
    failed = verify_bundle(bundle, raw_video_path=str(original))
    assert failed["verdict"] == "FAIL"
    assert failed["failure_type"] == "FILE_HASH_MISMATCH"
    assert failed["file_hash_mismatch"] is True


def test_signed_packet_offsets_sizes_pts_and_hashes_are_manifest_bound(base_video_bundle):
    bundle = copy.deepcopy(base_video_bundle["bundle"])
    ranges = bundle["manifest"]["packet_ranges"]
    assert len(ranges) == bundle["manifest"]["total_frames"]
    assert all(
        {"frame_index", "packet_offset", "packet_size", "pts", "packet_hash"} <= packet.keys()
        for packet in ranges
    )
    baseline = verify_bundle(bundle, raw_video_path=base_video_bundle["video_path"])
    assert baseline["verdict"] == "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED"
    ranges[7]["packet_offset"] += 1
    result = verify_bundle(bundle)
    assert result["failure_type"] == "PACKET_MISMATCH"
    assert [item["failure_type"] for item in result["all_failures"]] == [
        "PACKET_MISMATCH", "MANIFEST_SIGNATURE_INVALID", "TIMESTAMP_TOKEN_MISMATCH",
    ]


def test_t2_removing_packet_bytes_reports_first_affected_index(base_video_bundle):
    source = Path(base_video_bundle["video_path"])
    tampered = base_video_bundle["work_dir"] / "t2_packet_removed.mp4"
    shutil.copyfile(source, tampered)
    packet = base_video_bundle["bundle"]["manifest"]["packet_ranges"][15]
    offset = int(packet["packet_offset"])
    size = int(packet["packet_size"])
    original = tampered.read_bytes()
    tampered.write_bytes(original[:offset] + original[offset + size :])
    removed = original[offset : offset + size]
    print(
        f"T2 removed bytes: range=[{offset},{offset + size}), size={size}, "
        f"sha256={hashlib.sha256(removed).hexdigest()}, packet_index=15 (0-based)"
    )

    result = verify_bundle(base_video_bundle["bundle"], raw_video_path=str(tampered))
    assert result["verdict"] == "FAIL"
    assert result["first_failing_index"] == 15
    assert result["first_differing_packet_offset"] is None
    assert result["localization"]["kind"] == "packet"
    assert result["localization"]["index"] == 15


def test_t3_swapping_equal_sized_packet_bytes_reports_first_swapped_index(base_video_bundle):
    source = Path(base_video_bundle["video_path"])
    tampered = base_video_bundle["work_dir"] / "t3_packets_swapped.mp4"
    shutil.copyfile(source, tampered)
    packet_ranges = base_video_bundle["bundle"]["manifest"]["packet_ranges"]
    equal_pair = next(
        (left, right)
        for left in range(len(packet_ranges))
        for right in range(left + 1, len(packet_ranges))
        if packet_ranges[left]["packet_size"] == packet_ranges[right]["packet_size"]
    )
    left_index, right_index = equal_pair
    left = packet_ranges[left_index]
    right = packet_ranges[right_index]
    assert left["packet_size"] == right["packet_size"]
    data = bytearray(tampered.read_bytes())
    left_start = int(left["packet_offset"])
    right_start = int(right["packet_offset"])
    size = int(left["packet_size"])
    left_bytes = bytes(data[left_start : left_start + size])
    right_bytes = bytes(data[right_start : right_start + size])
    data[left_start : left_start + size] = right_bytes
    data[right_start : right_start + size] = left_bytes
    tampered.write_bytes(data)
    print(
        f"T3 swapped equal-sized packet byte ranges: index={left_index}, "
        f"range=[{left_start},{left_start + size}) sha256={hashlib.sha256(left_bytes).hexdigest()}; "
        f"index={right_index}, range=[{right_start},{right_start + size}) "
        f"sha256={hashlib.sha256(right_bytes).hexdigest()}; size={size}"
    )

    result = verify_bundle(base_video_bundle["bundle"], raw_video_path=str(tampered))
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert result["first_failing_index"] == min(left_index, right_index)
    assert result["localization"]["kind"] == "packet"


def test_t4_truncating_last_packet_reports_missing_packet_index(base_video_bundle):
    source = Path(base_video_bundle["video_path"])
    tampered = base_video_bundle["work_dir"] / "t4_truncated_inside_last_packet.mp4"
    shutil.copyfile(source, tampered)
    last = base_video_bundle["bundle"]["manifest"]["packet_ranges"][-1]
    packet_offset = int(last["packet_offset"])
    packet_size = int(last["packet_size"])
    cut_offset = packet_offset + packet_size // 2
    original_size = tampered.stat().st_size
    with tampered.open("r+b") as video:
        video.truncate(cut_offset)
    print(
        f"T4 truncated bytes: removed range=[{cut_offset},{original_size}), "
        f"size={original_size - cut_offset}; missing packet_index={last['frame_index']} (0-based)"
    )

    result = verify_bundle(base_video_bundle["bundle"], raw_video_path=str(tampered))
    assert result["verdict"] == "FAIL"
    assert result["first_failing_index"] == last["frame_index"]
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert result["first_missing_byte_offset"] is None
    assert result["localization"]["kind"] == "packet"


def test_t5_replacing_whole_video_reports_file_hash_mismatch(base_video_bundle):
    source = Path(base_video_bundle["video_path"])
    replacement_source = base_video_bundle["work_dir"] / "t5_alternate_source.mp4"
    replacement = base_video_bundle["work_dir"] / "t5_replacement_on_disk.mp4"
    generate_synthetic_cctv_video(str(replacement_source), num_frames=10, is_low_light=True)
    shutil.copyfile(source, replacement)
    replacement.write_bytes(replacement_source.read_bytes())
    original_bytes = source.read_bytes()
    replacement_bytes = replacement.read_bytes()
    print(
        f"T5 replaced whole video byte ranges: original=[0,{len(original_bytes)}), "
        f"replacement=[0,{len(replacement_bytes)}); "
        f"original_sha256={hashlib.sha256(original_bytes).hexdigest()}, "
        f"replacement_sha256={hashlib.sha256(replacement_bytes).hexdigest()}"
    )

    result = verify_bundle(base_video_bundle["bundle"], raw_video_path=str(replacement))
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert result["file_hash_mismatch"] is True


def test_t6_rebuilt_manifest_with_new_key_reports_trust_state(base_video_bundle):
    bundle = copy.deepcopy(base_video_bundle["bundle"])
    source = Path(base_video_bundle["video_path"])
    tampered = source
    bundle["frames"][9]["decoded_hash"] = "a" * 64
    rebuilt = build_frame_chain(
        case_id=bundle["manifest"]["case_id"],
        file_sha256_hex=bundle["manifest"]["file_sha256"],
        stream_params_hash_hex=bundle["manifest"]["stream_params_hash"],
        frames_data=bundle["frames"],
    )
    for index, chain_hash in enumerate(rebuilt.chain_hashes):
        bundle["frames"][index]["chain_hash"] = chain_hash.hex()

    old_manifest = bundle["manifest"]
    new_signer = ForensicSigner()
    unsigned_manifest = EvidenceManifestManager.create_manifest_dict(
        evidence_id=old_manifest["evidence_id"],
        case_id=old_manifest["case_id"],
        file_sha256=old_manifest["file_sha256"],
        file_sha3_256=old_manifest["file_sha3_256"],
        stream_params_hash=old_manifest["stream_params_hash"],
        chain_root=rebuilt.chain_root,
        merkle_root=rebuilt.merkle_root,
        total_frames=rebuilt.total_frames,
        pinned_decoder=old_manifest["pinned_decoder"],
        retention_policy=old_manifest["retention_policy"],
        packet_ranges=old_manifest["packet_ranges"],
    )
    bundle["manifest"] = EvidenceManifestManager.sign_manifest(unsigned_manifest, new_signer)
    signable = {key: value for key, value in bundle["manifest"].items() if key not in ("signature_hex", "public_key_pem", "tsa_token")}
    timestamp_hash = hashlib.sha256(canonical_json_dumps(signable).encode("utf-8")).hexdigest()
    bundle["manifest"]["tsa_token"] = SimulatedTimeStampProvider().generate_timestamp_token(timestamp_hash)

    unanchored = verify_bundle(bundle, raw_video_path=str(tampered))
    assert unanchored["verdict"] == "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED"
    original_fingerprint = old_manifest["signer_fingerprint_sha256"]
    anchored = verify_bundle(
        bundle,
        raw_video_path=str(tampered),
        trusted_fingerprint=original_fingerprint,
    )
    assert anchored["failure_type"] == "SIGNER_NOT_TRUSTED"


def test_bundle_metadata_changed_packet_and_declared_hash_fail_verification(base_video_bundle):
    """A changed packet byte and changed declared frame hash fail verification."""
    base_vid = base_video_bundle["video_path"]
    work_dir = base_video_bundle["work_dir"]
    pkts = extract_packet_info(base_vid)
    pos_12 = int(pkts[12].get("pos", 2000))
    size_12 = int(pkts[12].get("size", 100))

    with open(base_vid, "rb") as f_in:
        raw_bytes = bytearray(f_in.read())
    raw_bytes[pos_12 + size_12 - 10] ^= 0x01

    mutated_file = work_dir / "attack1_mutated.mp4"
    with open(mutated_file, "wb") as f_out:
        f_out.write(raw_bytes)

    demux_res = demux_and_decode_video(mutated_file)
    bundle = copy.deepcopy(base_video_bundle["bundle"])
    for idx, r in enumerate(demux_res):
        bundle["frames"][idx]["packet_hash"] = r.packet_hash
        bundle["frames"][idx]["decoded_hash"] = r.decoded_hash

    # 1. Whole-file verification flags mismatch on the disk file
    res_disk = verify_bundle(bundle, raw_video_path=str(mutated_file))
    assert res_disk["verdict"] == "FAIL"
    assert res_disk["failure_type"] == "FILE_HASH_MISMATCH"
    assert res_disk["file_hash_mismatch"] is True
    assert res_disk["first_failing_index"] == 12

    # 2. Chain verification flags exact 0-based frame index 12
    res_chain = verify_bundle(bundle)
    assert res_chain["verdict"] == "FAIL"
    assert res_chain["first_failing_index"] == 12
    assert "Cryptographic chain broken at frame index 12" in res_chain["reason"]


def test_bundle_metadata_omitted_frame_records_fail_sequence_check(base_video_bundle):
    """Frame records from a generated clip omitting a frame fail sequence validation."""
    work_dir = base_video_bundle["work_dir"]
    deleted_file = str(work_dir / "attack2_delete15.mp4")
    generate_synthetic_cctv_video(deleted_file, num_frames=30, omit_frame_index=15)

    demux_res = demux_and_decode_video(deleted_file)
    bundle = copy.deepcopy(base_video_bundle["bundle"])
    bundle["frames"] = [
        {
            "frame_index": (r.frame_index if r.frame_index < 15 else r.frame_index + 1),
            "pts": r.pts,
            "packet_hash": r.packet_hash,
            "decoded_hash": r.decoded_hash,
            "chain_hash": base_video_bundle["bundle"]["frames"][r.frame_index if r.frame_index < 15 else r.frame_index + 1]["chain_hash"]
        }
        for r in demux_res
    ]

    res = verify_bundle(bundle)
    assert res["verdict"] == "FAIL"
    assert res["first_failing_index"] == 15
    assert "Frame sequence broken at 0-based position 15" in res["reason"]


def test_bundle_metadata_swapped_frame_records_fail_sequence_check(base_video_bundle):
    """Swapped frame records from a generated clip fail sequence validation."""
    work_dir = base_video_bundle["work_dir"]
    swapped_file = str(work_dir / "attack3_swap8_9.mp4")
    generate_synthetic_cctv_video(swapped_file, num_frames=30, swap_frame_indices=(8, 9))

    bundle = copy.deepcopy(base_video_bundle["bundle"])
    bundle["frames"][8], bundle["frames"][9] = bundle["frames"][9], bundle["frames"][8]

    res = verify_bundle(bundle)
    assert res["verdict"] == "FAIL"
    assert res["first_failing_index"] == 8
    assert "Frame sequence broken at 0-based position 8" in res["reason"]


def test_bundle_metadata_truncated_frame_count_fails_manifest_count(base_video_bundle):
    """The bundle's frame records from a truncated generated clip fail signed count validation."""
    work_dir = base_video_bundle["work_dir"]
    truncated_file = str(work_dir / "attack4_truncated.mp4")
    generate_synthetic_cctv_video(truncated_file, num_frames=22)

    demux_res = demux_and_decode_video(truncated_file)
    bundle = copy.deepcopy(base_video_bundle["bundle"])
    bundle["frames"] = bundle["frames"][:len(demux_res)]

    res = verify_bundle(bundle)
    assert res["verdict"] == "FAIL"
    assert res["first_failing_index"] == 22
    assert "Frame count differs from signed manifest" in res["reason"]


def test_bundle_metadata_supplied_replacement_file_fails_whole_file_digest(base_video_bundle):
    """A different video supplied to verification fails the signed whole-file digest."""
    work_dir = base_video_bundle["work_dir"]
    replacement_file = str(work_dir / "attack5_replacement.mp4")
    generate_synthetic_cctv_video(replacement_file, num_frames=10, is_low_light=True)

    res = verify_bundle(base_video_bundle["bundle"], raw_video_path=replacement_file)
    assert res["verdict"] == "FAIL"
    assert res["failure_type"] == "FILE_HASH_MISMATCH"
    assert res["first_failing_index"] == 0


def test_bundle_metadata_rebuilt_chain_fails_manifest_signature(base_video_bundle):
    """A rebuilt chain over altered bundle metadata still fails the manifest signature."""
    bundle = copy.deepcopy(base_video_bundle["bundle"])
    # Tamper frame 5
    bundle["frames"][5]["decoded_hash"] = "5" * 64
    # Rebuild internal chain
    rebuilt = build_frame_chain(
        case_id=bundle["manifest"]["case_id"],
        file_sha256_hex=bundle["manifest"]["file_sha256"],
        stream_params_hash_hex=bundle["manifest"]["stream_params_hash"],
        frames_data=bundle["frames"]
    )
    for i, h in enumerate(rebuilt.chain_hashes):
        bundle["frames"][i]["chain_hash"] = h.hex()

    # Attacker updates manifest roots to match rebuilt chain
    bundle["manifest"]["chain_root"] = rebuilt.chain_root
    bundle["manifest"]["merkle_root"] = rebuilt.merkle_root

    res = verify_bundle(bundle)
    assert res["verdict"] == "FAIL"
    assert res["failure_type"] == "MANIFEST_SIGNATURE_INVALID"
    assert res["first_failing_index"] is None
