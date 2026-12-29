"""P4 image-supported reliability; never receives truth or selects a transform.

RELIABLE means the frozen decision rule passed, not forensic correctness.
P2's classifier/thresholds remain untouched. The Windows MP4 pipeline uses
this diagnostic before applying a geometric transform.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np

from m4_standalone.matching import MatchResult
from m4_standalone.registration import RegistrationResult
from m4_standalone.registration_quality import assess_registration
from m4_standalone.renderer import render_reference
from m4_standalone.p4_data import canonical, image_sha, sha

CONVENTION="m4_integer_pixel_centers_y_down_v1"


@dataclass(frozen=True)
class ReliabilityPolicy:
    minimum_correlation: float = .90
    minimum_tile_fraction: float = .75
    minimum_overlap: float = .25
    maximum_ambiguity: float = .98

    def __post_init__(self):
        for k,v in asdict(self).items():
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError("invalid reliability policy: "+k)


def _gray(image):
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim not in (2,3):
        raise ValueError("uint8 grayscale/RGB required")
    if image.ndim==3 and image.shape[2]!=3: raise ValueError("RGB channel shape required")
    if min(image.shape[:2])<8 or image.shape[0]*image.shape[1]>1_048_576:
        raise ValueError("P4 pixel resource/dimension limit")
    return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim==3 else image


def _correlation(a,b):
    a=a.astype(float).ravel(); b=b.astype(float).ravel()
    a=a-a.mean(); b=b-b.mean(); den=float(np.linalg.norm(a)*np.linalg.norm(b))
    if den<=1e-12: return None
    return float(np.clip(np.dot(a,b)/den,-1.,1.))


def _ambiguity(gray):
    a=gray.astype(float)-float(gray.mean())
    f=np.fft.fft2(a); ac=np.fft.ifft2(f*np.conj(f)).real
    if ac[0,0]<=1e-12: return None
    h,w=a.shape; y,x=np.mgrid[:h,:w]
    away=np.minimum(x,w-x)**2+np.minimum(y,h-y)**2>=25
    return float(np.clip(np.max(ac[away])/ac[0,0],0.,1.))


@dataclass(frozen=True)
class PreparedReferenceDiagnostics:
    image_sha256: str
    source_std: float
    autocorrelation_sidelobe: float | None


def prepare_reference_diagnostics(source: np.ndarray) -> PreparedReferenceDiagnostics:
    """Cache only source-only measurements, bound to the exact reference bytes."""
    gray = _gray(source)
    return PreparedReferenceDiagnostics(
        image_sha(source), float(np.std(gray.astype(float))), _ambiguity(gray),
    )


def measure(estimate: RegistrationResult, matches: MatchResult, source: np.ndarray,
            destination: np.ndarray, *, source_space: str, destination_space: str,
            prepared_source: PreparedReferenceDiagnostics | None = None) -> dict:
    """Raw diagnostics only. No policy, truth or accept/reject score input."""
    raw={"schema":"ps09.m4.p4.diagnostics.v1","base_failures":[],"measurement_failures":[],
         "source_space":source_space,"destination_space":destination_space,"convention":CONVENTION,
         "correlation":None,"ecc_fixed_transform":None,"ecc_roundoff_normalized":False,"tile_correlations":[],"overlap":None,
         "source_std":None,"autocorrelation_sidelobe":None,"symmetric_match_rmse":None,
         "roundtrip_max_px":None,"corner_displacement_rms_px":None}
    try:
        a,b=_gray(source),_gray(destination)
        if not isinstance(estimate,RegistrationResult) or not isinstance(matches,MatchResult): raise ValueError("registration/match types")
        if not isinstance(estimate.diagnostics,dict) or not isinstance(matches.metadata,dict): raise ValueError("diagnostics metadata missing")
        if (matches.detector!="sift" or matches.distance_metric!="L2" or
            matches.metadata.get("coordinate_convention")!=CONVENTION or
            matches.metadata.get("match_direction")!="source_to_destination"):
            raise ValueError("detector/direction/convention mismatch")
        if (not isinstance(source_space,str) or not source_space or not isinstance(destination_space,str)
            or not destination_space or source_space==destination_space): raise ValueError("coordinate spaces invalid")
        if (estimate.source_space!=source_space or estimate.destination_space!=destination_space
            or matches.source_space!=source_space or matches.destination_space!=destination_space
            or estimate.matches!=matches.matches): raise ValueError("coordinate/match binding mismatch")
        if (type(estimate.match_count) is not int or type(estimate.inlier_count) is not int
            or estimate.match_count<0 or not 0<=estimate.inlier_count<=estimate.match_count
            or estimate.match_count>100_000): raise ValueError("invalid support counts")
        h=estimate.homography
        if h is not None and (h.source_space!=source_space or h.destination_space!=destination_space): raise ValueError("homography labels mismatch")
        base=assess_registration(estimate,source_image_size_hw=a.shape,destination_image_size_hw=b.shape)
        raw["base_failures"]=list(base.failure_codes)
        raw["base_diagnostics"]={"inliers":estimate.inlier_count,"matches":estimate.match_count,
            "inlier_ratio":base.inlier_ratio,"source_coverage":base.source_spatial_coverage,
            "destination_coverage":base.destination_spatial_coverage,"condition":base.homography_condition,
            "median_residual_px":estimate.median_inlier_residual_px,"rmse_residual_px":estimate.rmse_inlier_residual_px}
        source_hash = image_sha(source)
        if (prepared_source is not None and
                (not isinstance(prepared_source, PreparedReferenceDiagnostics)
                 or prepared_source.image_sha256 != source_hash)):
            raise ValueError("prepared reference diagnostics do not match source bytes")
        raw["source_sha256"]=source_hash; raw["destination_sha256"]=image_sha(destination)
        raw["estimate_sha256"]=sha(canonical({"matrix":h.matrix.tolist() if h else None,
            "source_space":estimate.source_space,"destination_space":estimate.destination_space,
            "match_count":estimate.match_count,"inlier_count":estimate.inlier_count}))
        if h is None:
            raw["measurement_failures"].append("NO_TRANSFORM")
            return raw
        warped=render_reference(a,h,b.shape)
        valid=warped.valid_mask
        raw["overlap"]=float(valid.mean())
        raw["source_std"]=(prepared_source.source_std if prepared_source is not None
                           else float(np.std(a.astype(float))))
        raw["autocorrelation_sidelobe"]=(prepared_source.autocorrelation_sidelobe
                                         if prepared_source is not None else _ambiguity(a))
        if np.count_nonzero(valid)<32: raise ValueError("insufficient photometric overlap")
        raw["correlation"]=_correlation(warped.image[valid],b[valid])
        if raw["correlation"] is not None:
            ecc=float(cv2.computeECC(b.astype(np.float32),warped.image.astype(np.float32),valid.astype(np.uint8)))
            # OpenCV's float32 accumulator can exceed the mathematical bound
            # by a few ulps. Normalize only the directly measured small excess;
            # decide() still rejects arbitrary out-of-range saved diagnostics.
            if math.isfinite(ecc) and 1 < abs(ecc) <= 1+1e-6:
                raw["ecc_roundoff_normalized"]=True
                ecc=math.copysign(1.,ecc)
            raw["ecc_fixed_transform"]=ecc
        for yy in np.array_split(np.arange(b.shape[0]),4):
            for xx in np.array_split(np.arange(b.shape[1]),4):
                region=np.ix_(yy,xx); mask=valid[region]
                if int(mask.sum())>=32:
                    raw["tile_correlations"].append(_correlation(warped.image[region][mask],b[region][mask]))
        corners=np.array([[0.,0.],[a.shape[1]-1.,0.],[a.shape[1]-1.,a.shape[0]-1.],[0.,a.shape[0]-1.]])
        mapped=h.map_points(corners)
        raw["corner_displacement_rms_px"]=float(np.sqrt(np.mean(np.sum((mapped-corners)**2,axis=1))))
        raw["roundtrip_max_px"]=float(np.max(np.linalg.norm(h.inverse().map_points(mapped)-corners,axis=1)))
        if estimate.inlier_count:
            src=np.array([m.source_point_xy for m,v in zip(matches.matches,estimate.inlier_mask) if v])
            dst=np.array([m.destination_point_xy for m,v in zip(matches.matches,estimate.inlier_mask) if v])
            backward=h.inverse().map_points(dst)-src
            forward=h.map_points(src)-dst
            raw["symmetric_match_rmse"]=float(np.sqrt(np.mean(np.sum(forward**2+backward**2,axis=1)/2)))
    except (ValueError,TypeError,AttributeError,IndexError,KeyError,cv2.error,np.linalg.LinAlgError,OverflowError) as exc:
        raw["measurement_failures"].append("INVALID_MEASUREMENTS:"+type(exc).__name__+":"+str(exc))
    return raw


def decide(raw: dict, policy: ReliabilityPolicy) -> dict:
    if not isinstance(policy,ReliabilityPolicy): raise ValueError("policy type invalid")
    failures=[]
    try:
        if raw["schema"]!="ps09.m4.p4.diagnostics.v1" or raw["convention"]!=CONVENTION: raise ValueError("diagnostic schema")
        if not isinstance(raw["base_failures"],list) or not isinstance(raw["measurement_failures"],list): raise ValueError("failure diagnostics")
        failures.extend(raw["base_failures"]); failures.extend(raw["measurement_failures"])
        required=("correlation","ecc_fixed_transform","overlap","source_std","autocorrelation_sidelobe",
                  "symmetric_match_rmse","roundtrip_max_px","corner_displacement_rms_px")
        if any(isinstance(raw[k],bool) or not isinstance(raw[k],(int,float)) or not math.isfinite(raw[k]) for k in required):
            raise ValueError("missing/nonfinite diagnostics")
        if (not -1<=raw["correlation"]<=1 or not -1<=raw["ecc_fixed_transform"]<=1
            or not 0<=raw["overlap"]<=1 or not 0<=raw["autocorrelation_sidelobe"]<=1
            or any(raw[k]<0 for k in ("source_std","symmetric_match_rmse","roundtrip_max_px","corner_displacement_rms_px"))):
            raise ValueError("out-of-range diagnostics")
        tiles=raw["tile_correlations"]
        if (not isinstance(tiles,list) or not 1<=len(tiles)<=16 or
            any(v is None or isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not -1<=v<=1 for v in tiles)):
            raise ValueError("missing/nonfinite spatial diagnostics")
        if raw["correlation"]<policy.minimum_correlation: failures.append("LOW_IMAGE_CORRELATION")
        if raw["ecc_fixed_transform"]<policy.minimum_correlation: failures.append("LOW_FIXED_ECC")
        if sum(v>=policy.minimum_correlation for v in tiles)/len(tiles)<policy.minimum_tile_fraction:
            failures.append("INSUFFICIENT_IMAGE_TILE_SUPPORT")
        if raw["overlap"]<policy.minimum_overlap: failures.append("LOW_OVERLAP")
        if raw["source_std"]<2.: failures.append("LOW_TEXTURE")
        if raw["autocorrelation_sidelobe"]>policy.maximum_ambiguity: failures.append("AMBIGUOUS_REPEATED_TEXTURE")
        if raw["roundtrip_max_px"]>.01: failures.append("INVALID_GEOMETRIC_ROUNDTRIP")
    except (ValueError,TypeError,KeyError) as exc:
        failures.append("INVALID_DIAGNOSTICS:"+str(exc))
    failures=list(dict.fromkeys(failures))
    return {"decision":"UNRELIABLE" if failures else "RELIABLE","action":"NO_WARP" if failures else "ELIGIBLE_FOR_REVIEW",
            "reason_codes":failures,"policy_sha256":sha(canonical(asdict(policy))),
            "scope":"constructed-corpus reliability evidence, never proof of forensic correctness"}


def evaluate(estimate,matches,source,destination,*,source_space,destination_space,policy=ReliabilityPolicy()):
    raw=measure(estimate,matches,source,destination,source_space=source_space,destination_space=destination_space)
    return {"raw":raw,"classification":decide(raw,policy)}


def verify_replay(record,estimate,matches,source,destination,*,source_space,destination_space,policy):
    fresh=evaluate(estimate,matches,source,destination,source_space=source_space,destination_space=destination_space,policy=policy)
    if canonical(record)!=canonical(fresh): raise ValueError("reliability record/input/policy mismatch")
    return fresh
