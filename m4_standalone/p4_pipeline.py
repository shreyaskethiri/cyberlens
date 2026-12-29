"""Unchanged SIFT-primary fitting and explicitly labelled controlled injections."""
from dataclasses import asdict, dataclass
import numpy as np
from m4_standalone.features import FeatureConfig, FeatureSet, detect_features
from m4_standalone.geometry import Homography
from m4_standalone.matching import FeatureMatch, MatchResult, MatchingConfig, match_features
from m4_standalone.p4_data import image_sha
from m4_standalone.registration import RegistrationConfig, RegistrationResult, estimate_homography


@dataclass(frozen=True)
class PreparedSourceFeatures:
    features: FeatureSet
    image_sha256: str
    mask_sha256: str | None
    keypoints_sha256: str
    descriptors_sha256: str


def _sift_config():
    return FeatureConfig("sift", max_features=1500, sift_enable_precise_upscale=False)


def prepare_source_features(image, source_mask=None):
    """Prepare a segment reference once; bind it to its image and mask bytes."""
    features = detect_features(image, coordinate_space="source", config=_sift_config(),
                               valid_mask=source_mask)
    return PreparedSourceFeatures(features, image_sha(image),
                                  None if source_mask is None else image_sha(source_mask),
                                  image_sha(features.keypoints_xy), image_sha(features.descriptors))


def actual_estimate(case, *, source_mask=None, destination_mask=None, prepared_source=None):
    config=_sift_config()
    if prepared_source is None:
        a=detect_features(case["source"],coordinate_space="source",config=config,valid_mask=source_mask)
    else:
        if (not isinstance(prepared_source, PreparedSourceFeatures) or
                prepared_source.image_sha256 != image_sha(case["source"]) or
                prepared_source.mask_sha256 != (None if source_mask is None else image_sha(source_mask)) or
                prepared_source.features.detector != "sift" or
                prepared_source.features.coordinate_space != "source" or
                prepared_source.features.image_size_hw != case["source"].shape[:2] or
                prepared_source.keypoints_sha256 != image_sha(prepared_source.features.keypoints_xy) or
                prepared_source.descriptors_sha256 != image_sha(prepared_source.features.descriptors) or
                prepared_source.features.metadata.get("config") != asdict(config)):
            raise ValueError("prepared source features do not match image, mask or SIFT configuration")
        a=prepared_source.features
    b=detect_features(case["destination"],coordinate_space="destination",config=config,valid_mask=destination_mask)
    matches=match_features(a,b,config=MatchingConfig(ratio_threshold=.8,mutual_nearest=True))
    estimate=estimate_homography(matches,config=RegistrationConfig(method="USAC",reprojection_threshold_px=3.,
        confidence=.995,max_iterations=2000,random_seed=400000+case["seed"]))
    return estimate,matches


def controlled_estimate(matrix, *, concentrated=False):
    """Self-consistent high-inlier wrong evidence for adversarial tests.

    This is not a claim that SIFT produced these correspondences. No policy is
    permitted to inspect which mode produced them.
    """
    h=Homography(matrix,"source","destination")
    xs=np.linspace(60,70,8) if concentrated else np.linspace(5,150,12)
    ys=np.linspace(50,60,8) if concentrated else np.linspace(5,120,10)
    src=np.array([(x,y) for y in ys for x in xs],dtype=float)
    dst=h.map_points(src)
    keep=(dst[:,0]>=0)&(dst[:,0]<=159)&(dst[:,1]>=0)&(dst[:,1]<=127)
    src,dst=src[keep],dst[keep]
    records=tuple(FeatureMatch(i,i,0.,tuple(a),tuple(b)) for i,(a,b) in enumerate(zip(src,dst)))
    matches=MatchResult("sift","L2","source","destination",records,"MATCHED",None,
        {"coordinate_convention":"m4_integer_pixel_centers_y_down_v1","match_direction":"source_to_destination"})
    n=len(records)
    return RegistrationResult("ESTIMATED",None,h,np.ones(n,dtype=bool),np.zeros(n,dtype=np.float64),n,n,
        0.,0.,0.,"source","destination",records,{"estimation_input_count":n,"estimation_match_indices":list(range(n))}),matches


def injected_estimate(case):
    matrix=case["truth"].copy()
    matrix[0,2]+=16. if case["condition"]=="repeated" else 2.5
    return controlled_estimate(matrix)
