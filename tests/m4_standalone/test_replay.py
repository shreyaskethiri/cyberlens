"""Synthetic validation and determinism tests for geometry replay schema v1."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from m4_standalone.replay import (
    COORDINATE_CONVENTION,
    ReplayRecordError,
    build_replay_record,
    canonical_json_bytes,
    load_replay_record,
    record_sha256,
    replay_record,
    replay_sha256,
    verify_record_sha256,
)


def _sample_record():
    return build_replay_record(
        [[0.0, 0.0], [1.0, 2.0], [1279.0, 719.0]],
        [
            {
                "type": "translation",
                "source_space": "frame-0",
                "destination_space": "frame-1",
                "parameters": {"tx": 2.0, "ty": 3.0},
            },
            {
                "type": "center_aligned_resize",
                "source_space": "frame-1",
                "destination_space": "frame-2",
                "parameters": {"scale_x": 2.0, "scale_y": 2.0},
            },
        ],
    )


def test_synthetic_schema_is_versioned_explicit_and_canonical():
    record = _sample_record()
    assert record["schema"] == "ps09.m4.geometry-replay"
    assert record["schema_version"] == 1
    assert record["coordinate_convention"] == COORDINATE_CONVENTION
    assert record["transform_direction"] == "forward_source_to_destination"
    encoded = canonical_json_bytes(record)
    assert encoded == canonical_json_bytes(load_replay_record(encoded))
    assert b" " not in encoded


def test_synthetic_float64_values_round_trip_exactly_and_negative_zero_normalizes():
    value = np.nextafter(np.float64(1.0), np.float64(2.0))
    record = build_replay_record(
        [[-0.0, value]],
        [{"type": "identity", "source_space": "same", "destination_space": "same", "parameters": {}}],
    )
    coordinates = record["input_points_xy"][0]
    assert coordinates[0] == float(0.0).hex()
    assert coordinates[1] == float(value).hex()
    replayed = replay_record(record)
    assert replayed[0, 0] == 0.0 and not np.signbit(replayed[0, 0])
    assert replayed[0, 1].hex() == value.hex()


def test_synthetic_replay_reconstructs_ordered_geometry_operations():
    record = _sample_record()
    expected = np.array([[4.5, 6.5], [6.5, 10.5], [2562.5, 1444.5]])
    np.testing.assert_allclose(replay_record(record), expected, atol=1e-12)


def test_synthetic_projective_and_rotation_operations_replay():
    record = build_replay_record(
        [[2.0, 1.0], [5.0, -3.0]],
        [
            {
                "type": "rotation",
                "source_space": "camera-a",
                "destination_space": "camera-b",
                "parameters": {"angle_radians": 0.25, "center_xy": [0.0, 0.0]},
            },
            {
                "type": "projective",
                "source_space": "camera-b",
                "destination_space": "world-view",
                "parameters": {"matrix": [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0], [0.001, 0.002, 1.0]]},
            },
        ],
    )
    first, second = record["operations"]
    # Independently calculate through the P1.1 transform API, not replay parser.
    from m4_standalone.geometry import projective_transform, rotation

    a = rotation(0.25, source_space="camera-a", destination_space="camera-b")
    b = projective_transform(
        [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0], [0.001, 0.002, 1.0]],
        source_space="camera-b",
        destination_space="world-view",
    )
    expected = b.map_points(a.map_points([[2.0, 1.0], [5.0, -3.0]]))
    np.testing.assert_allclose(replay_record(record), expected, rtol=0.0, atol=1e-14)
    assert first["type"] == "rotation" and second["type"] == "projective"


def test_synthetic_canonical_field_order_ignores_input_mapping_insertion_order():
    record = _sample_record()
    reordered_top = dict(reversed(list(record.items())))
    reordered_op = dict(reversed(list(record["operations"][0].items())))
    reordered_op["parameters"] = dict(reversed(list(reordered_op["parameters"].items())))
    reordered = dict(reordered_top)
    reordered["operations"] = [reordered_op, record["operations"][1]]
    assert canonical_json_bytes(reordered) == canonical_json_bytes(record)
    assert record_sha256(reordered) == record_sha256(record)


def test_synthetic_two_fresh_processes_emit_identical_canonical_records_and_hashes():
    code = r'''
from m4_standalone.replay import build_replay_record, canonical_json_bytes, record_sha256, replay_sha256
r = build_replay_record([[0.0, 0.0], [17.25, 23.5]], [
 {"type":"translation","source_space":"a","destination_space":"b","parameters":{"tx":1.125,"ty":-2.25}},
 {"type":"rotation","source_space":"b","destination_space":"c","parameters":{"angle_radians":0.125,"center_xy":[4.0,5.0]}}
])
print(canonical_json_bytes(r).decode("utf-8"))
print(record_sha256(r))
print(replay_sha256(r))
'''
    root = Path(__file__).resolve().parents[2]
    expected_record = build_replay_record(
        [[0.0, 0.0], [17.25, 23.5]],
        [
            {"type": "translation", "source_space": "a", "destination_space": "b", "parameters": {"tx": 1.125, "ty": -2.25}},
            {"type": "rotation", "source_space": "b", "destination_space": "c", "parameters": {"angle_radians": 0.125, "center_xy": [4.0, 5.0]}},
        ],
    )
    outputs = []
    for _ in range(2):
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
    lines = outputs[0].splitlines()
    assert len(lines) == 3
    assert lines[0].encode("utf-8") == canonical_json_bytes(expected_record)
    assert lines[1] == record_sha256(expected_record)
    assert lines[2] == replay_sha256(expected_record)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda r: r.update(schema_version=99),
        lambda r: r.update(unexpected="field"),
        lambda r: r.update(coordinate_convention="edge_origin"),
        lambda r: r.update(transform_direction="backward"),
        lambda r: r["operations"][0].update(type="unsupported"),
        lambda r: r["operations"][0]["parameters"].update(tx="nan"),
        lambda r: r["operations"].append(r["operations"][0] | {"source_space": "wrong"}),
    ],
    ids=["version", "extra-field", "convention", "direction", "unsupported-op", "bad-float", "space-chain"],
)
def test_synthetic_invalid_records_fail_closed(mutator):
    record = json.loads(canonical_json_bytes(_sample_record()))
    mutator(record)
    with pytest.raises(ReplayRecordError):
        canonical_json_bytes(record)


@pytest.mark.parametrize(
    "payload",
    [
        b"{",
        b"[]",
        b'{"schema":"ps09.m4.geometry-replay","schema":"duplicate"}',
        b'{"schema":"ps09.m4.geometry-replay","schema_version":NaN}',
        b"\xff",
    ],
    ids=["truncated-json", "wrong-root-type", "duplicate-key", "nan-constant", "invalid-utf8"],
)
def test_synthetic_malformed_record_bytes_are_rejected(payload):
    with pytest.raises(ReplayRecordError):
        load_replay_record(payload)


def test_synthetic_oversized_record_is_rejected():
    with pytest.raises(ReplayRecordError, match="maximum size"):
        load_replay_record(b" " * (1_048_577))


def test_synthetic_hashes_are_sha256_and_stable_for_saved_record():
    record = _sample_record()
    saved = canonical_json_bytes(record)
    loaded = load_replay_record(saved)
    assert record_sha256(record) == record_sha256(loaded)
    assert len(record_sha256(record)) == 64
    assert len(replay_sha256(record)) == 64
    assert verify_record_sha256(loaded, record_sha256(record))
    assert not verify_record_sha256(loaded, "0" * 64)
    with pytest.raises(ReplayRecordError, match="lowercase hexadecimal"):
        verify_record_sha256(loaded, "A" * 64)


def test_synthetic_integer_precision_loss_is_rejected():
    with pytest.raises(ReplayRecordError, match="represented exactly"):
        build_replay_record(
            [[2**53 + 1, 0]],
            [{"type": "identity", "source_space": "same", "destination_space": "same", "parameters": {}}],
        )
