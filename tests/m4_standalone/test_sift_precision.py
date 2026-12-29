"""Analytic synthetic landmark tests, independent of Songdo/P2 held-out data."""
import cv2
import numpy as np
import pytest

from m4_standalone.features import FeatureConfig, FeatureDetectionError, detect_features


def blob_image():
    y, x = np.mgrid[:128, :128]
    return np.rint(20+220*np.exp(-((x-60.3)**2+(y-62.7)**2)/(2*4.**2))).astype(np.uint8)


def test_synthetic_analytic_landmark_precise_upscale_is_explicit():
    image = blob_image()
    results = [detect_features(image, coordinate_space="synthetic", config=FeatureConfig(
        "sift", max_features=100, sift_enable_precise_upscale=precise)) for precise in (False, True)]
    assert all(r.count > 0 for r in results)
    errors = [float(np.min(np.linalg.norm(r.keypoints_xy-[60.3,62.7], axis=1))) for r in results]
    # Analytic landmark localization checks, not new M4 acceptance thresholds.
    assert errors[0] > .2
    assert errors[1] < .06
    assert errors[1] < errors[0]
    assert results[0].metadata["config"]["sift_enable_precise_upscale"] is False
    assert results[1].metadata["config"]["sift_enable_precise_upscale"] is True


def test_synthetic_default_remains_explicit_false_and_repeatable():
    image = blob_image()
    default = detect_features(image, coordinate_space="synthetic", config=FeatureConfig("sift"))
    explicit = detect_features(image, coordinate_space="synthetic", config=FeatureConfig("sift", sift_enable_precise_upscale=False))
    np.testing.assert_array_equal(default.keypoints_xy, explicit.keypoints_xy)
    np.testing.assert_array_equal(default.descriptors, explicit.descriptors)
    for precise in (False, True):
        config = FeatureConfig("sift", sift_enable_precise_upscale=precise)
        a = detect_features(image, coordinate_space="synthetic", config=config)
        b = detect_features(image, coordinate_space="synthetic", config=config)
        np.testing.assert_array_equal(a.keypoints_xy, b.keypoints_xy)
        np.testing.assert_array_equal(a.descriptors, b.descriptors)


@pytest.mark.parametrize("value", [1, "True", None, .5])
def test_synthetic_precise_upscale_rejects_nonboolean(value):
    with pytest.raises(ValueError, match="boolean"):
        FeatureConfig("sift", sift_enable_precise_upscale=value)


def test_synthetic_precise_upscale_rejects_orb():
    with pytest.raises(ValueError, match="only to SIFT"):
        FeatureConfig("orb", sift_enable_precise_upscale=True)


def test_synthetic_unsupported_opencv_option_has_no_silent_fallback(monkeypatch):
    calls = []
    def unavailable(**kwargs):
        calls.append(kwargs)
        raise TypeError("unsupported enable_precise_upscale")
    monkeypatch.setattr(cv2, "SIFT_create", unavailable)
    with pytest.raises(FeatureDetectionError, match="construct"):
        detect_features(blob_image(), coordinate_space="synthetic", config=FeatureConfig("sift", sift_enable_precise_upscale=True))
    assert len(calls) == 1
    assert calls[0]["enable_precise_upscale"] is True
