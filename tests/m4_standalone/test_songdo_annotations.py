"""Synthetic-only contract tests for read-only Songdo annotation parsing."""

import pytest

from m4_standalone.geometry_conventions import (
    center_to_edge_matrix,
    convert_homography_convention,
    transform_points,
)
from m4_standalone.songdo_annotations import (
    SongdoAnnotationError,
    parse_case_payload,
    parse_gcp_json,
    parse_gcp_payload,
    parse_oracle_payload,
    validate_gcp_image_reference,
)


def _point(label="p01", xy=(12.25, 8.5), **updates):
    value = {
        "label": label,
        "points": [list(xy)],
        "group_id": None,
        "description": "",
        "shape_type": "point",
        "flags": {},
        "mask": None,
    }
    value.update(updates)
    return value


def _gcp(**updates):
    value = {
        "version": "5.2.1",
        "flags": {},
        "shapes": [_point()],
        "imagePath": "../images/000123.jpg",
        "imageData": None,
        "imageHeight": 24,
        "imageWidth": 32,
        "stabilo_benchmark": {"proposals": {}},
    }
    value.update(updates)
    return value


def _case(**updates):
    value = {
        "created": "synthetic-fixture",
        "video": {"path": "source.mp4", "width": 32, "height": 24},
        "reference_index": 123,
        "sampling": {},
        "seed": 7,
        "frames": [123, 124],
        "n_frames": 2,
        "cell": "synthetic",
        "metadata": {},
    }
    value.update(updates)
    return value


def _oracle(**updates):
    value = {
        "reference_index": 123,
        "frame_size": {"width": 32, "height": 24},
        "n_pairs": 1,
        "n_failed": 0,
        "failed_pairs": [],
        "homographies": {"000123->000124": [[1.0, 0.0, 2.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]]},
    }
    value.update(updates)
    return value


def test_synthetic_labelme_gcp_parses_absolute_pixel_units_without_guessing_origin():
    parsed = parse_gcp_payload(_gcp(), annotation_filename="000123.json", expected_size_wh=(32, 24))
    assert parsed.frame_id == 123
    assert parsed.labels == ("p01",)
    assert parsed.points_xy == ((12.25, 8.5),)
    assert parsed.coordinate_semantics == "absolute_image_pixel_units; pixel_origin_unspecified"


def test_synthetic_gcp_json_loader_rejects_malformed_bytes_and_oversize():
    with pytest.raises(SongdoAnnotationError, match="malformed"):
        parse_gcp_json(b"{truncated", annotation_filename="000123.json")
    with pytest.raises(SongdoAnnotationError, match="size limit"):
        parse_gcp_json(b" " * 20, annotation_filename="000123.json", max_bytes=10)


def test_synthetic_gcp_image_size_must_match_referenced_image_metadata():
    with pytest.raises(SongdoAnnotationError, match="dimensions disagree"):
        parse_gcp_payload(_gcp(), annotation_filename="000123.json", expected_size_wh=(33, 24))


def test_synthetic_gcp_filename_is_the_annotation_frame_identifier():
    with pytest.raises(SongdoAnnotationError, match="six-digit frame ID"):
        parse_gcp_payload(_gcp(), annotation_filename="reference.json")
    with pytest.raises(SongdoAnnotationError, match="unsupported GCP LabelMe version"):
        parse_gcp_payload(_gcp(version="6.0"), annotation_filename="000123.json")


def test_synthetic_gcp_labels_must_be_nonempty_and_unique():
    with pytest.raises(SongdoAnnotationError, match="unique"):
        parse_gcp_payload(_gcp(shapes=[_point("p01"), _point("p01", (13, 9))]), annotation_filename="000123.json")
    with pytest.raises(SongdoAnnotationError, match="non-empty"):
        parse_gcp_payload(_gcp(shapes=[_point("  ")]), annotation_filename="000123.json")


@pytest.mark.parametrize("xy", [(-0.01, 1.0), (1.0, -0.01), (32.01, 2.0), (2.0, 24.01)])
def test_synthetic_gcp_coordinates_outside_declared_extent_are_rejected(xy):
    with pytest.raises(SongdoAnnotationError, match="outside"):
        parse_gcp_payload(_gcp(shapes=[_point(xy=xy)]), annotation_filename="000123.json")


@pytest.mark.parametrize("xy", [(float("nan"), 1.0), (1.0, float("inf")), (True, 1.0)])
def test_synthetic_gcp_nonfinite_or_boolean_coordinates_are_rejected(xy):
    with pytest.raises(SongdoAnnotationError, match="finite"):
        parse_gcp_payload(_gcp(shapes=[_point(xy=xy)]), annotation_filename="000123.json")


def test_synthetic_unknown_gcp_schema_fields_and_shapes_fail_closed():
    with pytest.raises(SongdoAnnotationError, match="schema fields"):
        parse_gcp_payload(_gcp(unexpected_schema="vNext"), annotation_filename="000123.json")
    with pytest.raises(SongdoAnnotationError, match="shape schema"):
        parse_gcp_payload(_gcp(shapes=[_point(extra="new-shape-field")]), annotation_filename="000123.json")
    with pytest.raises(SongdoAnnotationError, match="point shapes only"):
        parse_gcp_payload(_gcp(shapes=[_point(shape_type="polygon")]), annotation_filename="000123.json")


def test_synthetic_gcp_relative_frame_path_resolves_within_case_and_rejects_escape():
    parsed = parse_gcp_payload(_gcp(), annotation_filename="000123.json")
    assert validate_gcp_image_reference(parsed, annotation_dir="gcp") == "images/000123.jpg"
    escaping = parse_gcp_payload(_gcp(imagePath="../../outside.jpg"), annotation_filename="000123.json")
    with pytest.raises(SongdoAnnotationError, match="escapes"):
        validate_gcp_image_reference(escaping, annotation_dir="gcp")
    mismatched = parse_gcp_payload(_gcp(imagePath="../images/000124.jpg"), annotation_filename="000123.json")
    with pytest.raises(SongdoAnnotationError, match="frame ID does not match"):
        validate_gcp_image_reference(mismatched, annotation_dir="gcp")


def test_synthetic_case_manifest_validates_frame_mapping_and_reference_membership():
    parsed = parse_case_payload(_case(), available_frame_ids=[123, 124])
    assert parsed.reference_frame_id == 123
    assert parsed.frame_ids == (123, 124)
    assert (parsed.image_width, parsed.image_height) == (32, 24)
    with pytest.raises(SongdoAnnotationError, match="frame set mismatch"):
        parse_case_payload(_case(), available_frame_ids=[123])
    with pytest.raises(SongdoAnnotationError, match="reference frame"):
        parse_case_payload(_case(reference_index=999))


def test_synthetic_case_manifest_rejects_duplicate_and_unexpected_schema():
    with pytest.raises(SongdoAnnotationError, match="frame IDs must be unique"):
        parse_case_payload(_case(frames=[123, 123]))
    with pytest.raises(SongdoAnnotationError, match="unsupported CASE"):
        parse_case_payload(_case(new_required_field=True))


def test_synthetic_oracle_parser_checks_pair_keys_frames_and_schema_without_claiming_direction():
    parsed = parse_oracle_payload(_oracle(), available_frame_ids=[123, 124])
    assert parsed.reference_frame_id == 123
    assert parsed.pair_keys == ("000123->000124",)
    assert parsed.direction_declared_in_payload is False
    with pytest.raises(SongdoAnnotationError, match="missing sampled frame"):
        parse_oracle_payload(_oracle(), available_frame_ids=[123])
    with pytest.raises(SongdoAnnotationError, match="dimensions disagree"):
        parse_oracle_payload(_oracle(), expected_size_wh=(40, 24))
    with pytest.raises(SongdoAnnotationError, match="unsupported ORACLE"):
        parse_oracle_payload(_oracle(unexpected="schema"))


def test_synthetic_oracle_parser_rejects_malformed_or_inconsistent_transform_records():
    with pytest.raises(SongdoAnnotationError, match="reference-frame -> current-frame"):
        parse_oracle_payload(_oracle(homographies={"000124->000123": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}))
    with pytest.raises(SongdoAnnotationError, match="3x3"):
        parse_oracle_payload(_oracle(homographies={"000123->000124": [[1, 0], [0, 1]]}))
    with pytest.raises(SongdoAnnotationError, match="failed_pairs"):
        parse_oracle_payload(_oracle(homographies={"000123->000124": None}))
    with pytest.raises(SongdoAnnotationError, match="pair counts"):
        parse_oracle_payload(_oracle(n_pairs=2))


def test_synthetic_coordinate_origin_conversion_preserves_forward_mapping():
    # The source and destination coordinates are converted independently. This
    # proves the C_dst H inverse(C_src) rule without choosing Songdo's origin.
    h_center = [[1.02, 0.01, 4.0], [-0.02, 0.98, 3.0], [0.00001, -0.00002, 1.0]]
    import numpy as np

    h_center = np.asarray(h_center, dtype=np.float64)
    c_center_to_edge = center_to_edge_matrix()
    h_edge = convert_homography_convention(h_center, c_center_to_edge, c_center_to_edge)
    point_center = np.asarray([[20.0, 30.0]])
    destination_center = transform_points(point_center, h_center)
    point_edge = point_center + 0.5
    destination_edge = transform_points(point_edge, h_edge)
    assert np.allclose(destination_edge, destination_center + 0.5, atol=1e-10)


def test_synthetic_one_based_crop_and_resize_conversions_are_explicit():
    import numpy as np

    from m4_standalone.geometry_conventions import center_aligned_scale_matrix

    # One-based index coordinates to zero-based coordinates subtract one.
    one_to_zero = np.asarray([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])
    point_one_based = np.asarray([[11.0, 21.0]])
    assert np.allclose(transform_points(point_one_based, one_to_zero), [[10.0, 20.0]])

    # A crop with top-left origin (x0,y0) maps crop-local coordinates to full-frame coordinates.
    crop_to_full = np.asarray([[1.0, 0.0, 40.0], [0.0, 1.0, 25.0], [0.0, 0.0, 1.0]])
    assert np.allclose(transform_points([[3.0, 4.0]], crop_to_full), [[43.0, 29.0]])

    # This conditional normalized convention defines x_n=x/W, y_n=y/H; it is
    # not assumed for Songdo GCPs. A distinct endpoint convention would differ.
    normalized_to_pixels = np.asarray([[32.0, 0.0, 0.0], [0.0, 24.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(transform_points([[0.5, 0.25]], normalized_to_pixels), [[16.0, 6.0]])

    resize = center_aligned_scale_matrix(2.0)
    assert np.allclose(transform_points([[0.0, 0.0]], resize), [[0.5, 0.5]])


def test_synthetic_current_to_reference_direction_uses_later_frame_points_as_input():
    import numpy as np

    current_to_reference = np.asarray([[1.0, 0.0, -7.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    current_point = np.asarray([[30.0, 20.0]])
    reference_point = transform_points(current_point, current_to_reference)
    assert np.allclose(reference_point, [[23.0, 22.0]])
    assert np.allclose(transform_points(reference_point, np.linalg.inv(current_to_reference)), current_point)
