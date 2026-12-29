"""Synthetic byte-level tests for bytes not represented by packet ranges."""

import copy
import hashlib

import pytest
from pathlib import Path

from cctv_forensics.m2_integrity.packet_verifier import verify_packet_ranges
from cctv_forensics.m1_ingest.demuxer import extract_packet_info


@pytest.mark.parametrize("fixture_name", [
    "h264_bframes_704x576.mp4", "h265_bframes_1280x720.mp4",
    "interlaced_h264_704x576.mkv", "raw_annexb_h264_704x576.h264",
    "raw_annexb_h265_704x576.hevc", "sample_mkv_h264.mkv",
    "sample_avi_mpeg4.avi", "sample_mpegts_h264.ts", "mpeg4_part2.mp4",
    "variable_frame_rate.mp4", "mp4_edit_list.mp4", "main_sub_streams.mp4",
    "audio_present.mp4", "audio_absent.mp4", "resolution_1280x720.mp4",
    "resolution_1920x1080.mp4",
])
def test_b09_packet_hash_classification_on_generated_codec_fixtures(fixture_name, tmp_path):
    source = Path(__file__).parent / "fixtures" / "track_a_generated_v2" / fixture_name
    if not source.is_file():
        pytest.skip(f"generated fixture is not present: {fixture_name}")
    original = source.read_bytes()
    packet_info = extract_packet_info(source)
    ranges = []
    for i, packet in enumerate(packet_info):
        if packet.get("pos") in (None, "N/A") or packet.get("size") in (None, "N/A"):
            continue
        offset, size = int(packet["pos"]), int(packet["size"])
        if offset < 0 or size <= 0 or offset + size > len(original):
            continue
        ranges.append({
            "frame_index": len(ranges), "packet_offset": offset, "packet_size": size,
            "pts": int(packet.get("pts") or 0),
            "packet_hash": hashlib.sha256(original[offset:offset + size]).hexdigest(),
        })
    assert ranges, f"no usable packet byte ranges for {fixture_name}"
    digest = hashlib.sha256(original).hexdigest()
    baseline = verify_packet_ranges(source, ranges, expected_sha256=digest)
    assert baseline["is_valid"] is True
    first = ranges[0]
    mutated = tmp_path / fixture_name
    mutated.write_bytes(original)
    with mutated.open("r+b") as stream:
        stream.seek(first["packet_offset"])
        byte = stream.read(1)
        stream.seek(first["packet_offset"])
        stream.write(bytes([byte[0] ^ 1]))
    result = verify_packet_ranges(mutated, ranges, expected_sha256=digest)
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert result["localization"] == {
        "kind": "packet", "index": 0,
        "offset": first["packet_offset"], "size": first["packet_size"],
    }


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@pytest.fixture
def byte_fixture(tmp_path):
    # Deliberately synthetic labels in test code only; verifier does not parse
    # MP4/EBML semantics. Packet ranges leave prefix, gap, and trailing bytes.
    content = b"HEAD" + b"PKT1" + b"TIME" + b"PKT2" + b"INDEX-TAIL"
    path = tmp_path / "synthetic-container.bin"
    path.write_bytes(content)
    ranges = [
        {"frame_index": 0, "packet_offset": 4, "packet_size": 4, "pts": 0, "packet_hash": _digest(b"PKT1")},
        {"frame_index": 1, "packet_offset": 12, "packet_size": 4, "pts": 1, "packet_hash": _digest(b"PKT2")},
    ]
    return path, content, ranges


def _verify(path, original, ranges):
    return verify_packet_ranges(
        path,
        ranges,
        expected_sha256=_digest(original),
        expected_sha3_256=hashlib.sha3_256(original).hexdigest(),
    )


def _mutate_copy(path, target, offset):
    target.write_bytes(path.read_bytes())
    data = bytearray(target.read_bytes())
    data[offset] ^= 1
    target.write_bytes(data)


def test_original_full_stream_and_packet_ranges_pass(byte_fixture):
    path, original, ranges = byte_fixture
    result = _verify(path, original, ranges)
    assert result["is_valid"] is True
    assert result["packet_ranges_checked"] == 2
    assert result["unclassified_candidate_ranges"] == [
        {"start_offset": 0, "end_offset_exclusive": 4},
        {"start_offset": 8, "end_offset_exclusive": 12},
        {"start_offset": 16, "end_offset_exclusive": len(original)},
    ]


@pytest.mark.parametrize(
    ("label", "offset", "expected_type"),
    [
        ("packet bytes", 5, "FILE_HASH_MISMATCH"),
        ("container prefix/header fixture bytes", 0, "FILE_HASH_MISMATCH"),
        ("timing/index metadata fixture bytes", 8, "FILE_HASH_MISMATCH"),
        ("bytes between packet ranges", 10, "FILE_HASH_MISMATCH"),
        ("trailing bytes", 20, "FILE_HASH_MISMATCH"),
    ],
)
def test_each_synthetic_mutation_has_passing_original_and_failing_copy(byte_fixture, tmp_path, label, offset, expected_type):
    path, original, ranges = byte_fixture
    assert _verify(path, original, ranges)["is_valid"] is True
    safe_label = label.replace(" ", "_").replace("/", "_").replace(":", "")
    mutated = tmp_path / (safe_label + ".bin")
    _mutate_copy(path, mutated, offset)
    result = _verify(mutated, original, ranges)
    assert result["is_valid"] is False
    assert result["failure_type"] == expected_type
    assert result["localization"]["kind"] in {"packet", "non_packet"}
    assert result["all_failures"][0]["failure_type"] == "FILE_HASH_MISMATCH"
    if result["localization"]["kind"] == "non_packet":
        assert result["localization"]["offset"] <= offset
        assert any(r["start_offset"] <= offset < r["end_offset_exclusive"] for r in result["unclassified_candidate_ranges"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: [rows[0], {**rows[1], "packet_offset": 6}],  # overlap
        lambda rows: [{**rows[0], "packet_offset": 32}, rows[1]],  # out of bounds
        lambda rows: [{**rows[0], "packet_offset": -1}, rows[1]],  # negative
    ],
)
def test_invalid_packet_ranges_fail_closed(byte_fixture, mutate):
    path, original, ranges = byte_fixture
    result = _verify(path, original, mutate(copy.deepcopy(ranges)))
    assert result["is_valid"] is False
    assert result["failure_type"] == "PACKET_RANGES_INVALID"


def test_empty_packet_list_fails_closed(byte_fixture):
    path, original, _ = byte_fixture
    result = _verify(path, original, [])
    assert result["is_valid"] is False
    assert result["failure_type"] == "PACKET_RANGES_MISSING"


def test_manifest_digest_mismatch_fails_even_when_packet_hashes_match(byte_fixture):
    path, original, ranges = byte_fixture
    result = verify_packet_ranges(
        path,
        ranges,
        expected_sha256="0" * 64,
        expected_sha3_256=hashlib.sha3_256(original).hexdigest(),
    )
    assert result["is_valid"] is False
    assert result["file_hash_mismatch"] is True
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert result["localization"]["kind"] == "non_packet"
    assert "exact changed offsets" in result["reason"]


def test_range_count_cannot_exceed_file_byte_capacity(byte_fixture):
    path, original, ranges = byte_fixture
    impossible = ranges * (len(original) + 1)
    result = _verify(path, original, impossible)
    assert result["is_valid"] is False
    assert result["failure_type"] == "PACKET_RANGES_INVALID"
