"""
Unit & Integration Tests: M3 Non-Destructive Processing Engine.
"""

import pytest
import numpy as np
from cctv_forensics.shared.types import DeterminismClass, OperationalTier
from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode
from cctv_forensics.m3_engine.dag import DAGPlanner
from cctv_forensics.m3_engine.taint import TaintEngine
from cctv_forensics.m3_engine.registry import registry
from cctv_forensics.m3_engine.replay import ReplayManager


def test_dag_planner_topological_sort():
    n1 = RecipeNode(node_id="n1", operation="deinterlace", inputs=["SOURCE_EVIDENCE"])
    n2 = RecipeNode(node_id="n2", operation="clahe_gamma", inputs=["n1"])
    n3 = RecipeNode(node_id="n3", operation="temporal_median_denoise", inputs=["n2"])

    recipe = RecipeDAG(
        recipe_id="REC-01",
        case_id="CASE-01",
        evidence_id="EVID-01",
        name="Enhance Plan",
        nodes=[n3, n1, n2]  # Unordered
    )

    sorted_nodes = DAGPlanner.validate_and_sort(recipe)
    assert [n.node_id for n in sorted_nodes] == ["n1", "n2", "n3"]


def test_dag_cycle_detection():
    n1 = RecipeNode(node_id="n1", operation="deinterlace", inputs=["n2"])
    n2 = RecipeNode(node_id="n2", operation="clahe_gamma", inputs=["n1"])  # Cycle!

    recipe = RecipeDAG(
        recipe_id="REC-CYCLE",
        case_id="CASE-01",
        evidence_id="EVID-01",
        name="Cycle Plan",
        nodes=[n1, n2]
    )

    with pytest.raises(ValueError, match="Cycle detected"):
        DAGPlanner.validate_and_sort(recipe)


def test_taint_propagation_and_evidentiary_rules():
    # Node 1: Evidentiary
    n1 = RecipeNode(node_id="n1", operation="clahe_gamma", inputs=["SOURCE_EVIDENCE"], tier=OperationalTier.EVIDENTIARY)
    # Node 2: Lead tier (e.g. generative SR)
    n2 = RecipeNode(node_id="n2", operation="lead_generative_sr_stub", inputs=["n1"], tier=OperationalTier.LEAD)
    # Node 3: Declared evidentiary, but consumes from n2 (LEAD)
    n3 = RecipeNode(node_id="n3", operation="temporal_median_denoise", inputs=["n2"], tier=OperationalTier.EVIDENTIARY)

    recipe = RecipeDAG(
        recipe_id="REC-TAINT",
        case_id="CASE-01",
        evidence_id="EVID-01",
        name="Taint Test",
        tier=OperationalTier.LEAD,
        nodes=[n1, n2, n3]
    )

    sorted_nodes = DAGPlanner.validate_and_sort(recipe)
    TaintEngine.apply_taint_and_validate(recipe, sorted_nodes)

    # Node 3 must be forced to LEAD because ancestor n2 is LEAD
    assert n3.tier == OperationalTier.LEAD
    assert recipe.tier == OperationalTier.LEAD

    # Evidentiary recipe containing LEAD or D2 must be rejected
    ev_recipe = RecipeDAG(
        recipe_id="REC-EV-REJECT",
        case_id="CASE-01",
        evidence_id="EVID-01",
        name="Evidentiary Invalid",
        tier=OperationalTier.EVIDENTIARY,
        nodes=[n1, n2]  # contains lead node!
    )
    with pytest.raises(ValueError, match="Evidentiary recipe cannot contain LEAD-tier or tainted nodes"):
        TaintEngine.apply_taint_and_validate(ev_recipe, [n1, n2])


def test_d0_operations_execution():
    # Create test frame
    frame = np.full((100, 100, 3), 120, dtype=np.uint8)
    frames = [frame.copy(), frame.copy(), frame.copy()]

    # 1. Deinterlace
    deint_op = registry.get("deinterlace")
    res_deint = deint_op.execute(frames, {"mode": "linear"})
    assert len(res_deint) == 3
    assert res_deint[0].shape == frame.shape

    # 2. CLAHE Gamma
    clahe_op = registry.get("clahe_gamma")
    res_clahe = clahe_op.execute(frames, {"clip_limit": 2.0, "gamma": 1.2})
    assert len(res_clahe) == 3

    # 3. Temporal Median
    med_op = registry.get("temporal_median_denoise")
    res_med = med_op.execute(frames, {"window_radius": 1})
    assert len(res_med) == 3

    # 4. Homography Stabilize
    stab_op = registry.get("homography_stabilize")
    res_stab = stab_op.execute(frames, {"ref_frame_index": 0})
    assert len(res_stab) == 3


def test_lead_stub_watermarking():
    frame = np.full((60, 60, 3), 100, dtype=np.uint8)
    op = registry.get("lead_generative_sr_stub")
    res = op.execute([frame], {"scale": 2})

    assert res[0].shape == (120, 120, 3)
    # Check that watermark banner altered top rows (red banner color)
    assert not np.array_equal(res[0][:20, :, :], frame[:20, :20, :])


def test_model_weights_verification(tmp_path):
    import hashlib
    from cctv_forensics.m3_engine.registry import OperationRegistry

    model_registry = OperationRegistry()
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"registered model weights")
    expected_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    model_registry.register_model_weights("lead_sr_weights_v1", expected_hash)
    assert model_registry.verify_model_weights_file("lead_sr_weights_v1", weights) is True

    tampered = tmp_path / "weights-tampered.bin"
    tampered.write_bytes(b"altered model weights")
    assert model_registry.verify_model_weights_file("lead_sr_weights_v1", tampered) is False
    assert model_registry.verify_model_weights("unknown-model", expected_hash) is False


def test_replay_comparison_verdicts():
    f1 = np.full((10, 10, 3), 50, dtype=np.uint8)
    f2 = f1.copy()

    # Identical D0
    res_d0 = ReplayManager.compare_frames([f1], [f2], DeterminismClass.D0)
    assert res_d0["verdict"] == "IDENTICAL"

    # Within tolerance D1 (1 LSB difference)
    f3 = f1.copy()
    f3[0, 0, 0] = 51
    res_d1 = ReplayManager.compare_frames([f1], [f3], DeterminismClass.D1)
    assert res_d1["verdict"] == "WITHIN_TOLERANCE"

    # D2 Stochastic
    res_d2 = ReplayManager.compare_frames([f1], [f1], DeterminismClass.D2)
    assert res_d2["verdict"] == "NOT_REPRODUCIBLE_BY_DESIGN"


def test_d1_pixel_acceptance_uses_all_owner_supplied_bounds():
    reference = np.zeros((100, 100, 3), dtype=np.uint8)
    at_limit = reference.copy()
    at_limit.reshape(-1)[:300] = 1  # Mean absolute difference exactly 0.01.
    accepted = ReplayManager.compare_frames([reference], [at_limit], DeterminismClass.D1)
    assert accepted["verdict"] == "WITHIN_TOLERANCE"
    assert accepted["max_pixel_diff"] == 1
    assert accepted["mean_absolute_diff"] == pytest.approx(0.01)
    assert accepted["psnr_db"] >= 60.0

    above_mean_limit = reference.copy()
    above_mean_limit.reshape(-1)[:301] = 1
    assert ReplayManager.compare_frames(
        [reference], [above_mean_limit], DeterminismClass.D1
    )["verdict"] == "FAIL"

    above_max_limit = reference.copy()
    above_max_limit[0, 0, 0] = 2
    assert ReplayManager.compare_frames(
        [reference], [above_max_limit], DeterminismClass.D1
    )["verdict"] == "FAIL"


def test_d1_transform_corner_displacement_uses_owner_bound():
    reference = np.array([[0.0, 0.0], [640.0, 480.0]])
    within = reference + np.array([[0.03, 0.0], [0.0, 0.04]])
    assert ReplayManager.compare_transform_corners(reference, within)["verdict"] == "WITHIN_TOLERANCE"

    outside = reference + np.array([[0.051, 0.0], [0.0, 0.0]])
    assert ReplayManager.compare_transform_corners(reference, outside)["verdict"] == "FAIL"


def test_downstream_node_hash_includes_parent_node_hash(monkeypatch):
    from types import SimpleNamespace
    import cctv_forensics.m3_engine.execution as execution_module
    from cctv_forensics.m3_engine.execution import ExecutionEngine

    frame = np.full((8, 8, 3), 90, dtype=np.uint8)

    class Capture:
        def __init__(self, _path):
            self.returned = False

        def read(self):
            if self.returned:
                return False, None
            self.returned = True
            return True, frame.copy()

        def isOpened(self):
            return True

        def release(self):
            return None

    class IdentityOperation:
        def validate_params(self, _params):
            return None

        def execute(self, frames, _params, seed=None):
            return [f.copy() for f in frames]

    class Cache:
        instances = []

        def __init__(self, _path):
            self.keys = []
            Cache.instances.append(self)

        def get(self, key, _input_hash):
            self.keys.append(key)
            return None

        def put(self, _key, _input_hash, _frames):
            return None

    class FakeDB:
        def query(self, _model):
            return SimpleNamespace(filter=lambda *_: SimpleNamespace(first=lambda: SimpleNamespace(
                storage_path="unused.mp4", sha256_hash="a" * 64
            )))

    class NoopProvenance:
        def __init__(self, _db):
            pass

        def register_artifact(self, **_kwargs):
            return SimpleNamespace(id="artifact")

    class NoopAudit:
        def __init__(self, *_args):
            pass

        def log_event(self, **_kwargs):
            pass

    class FakeReader:
        def open_video(self, _path, _sha256):
            return Capture(_path)

    monkeypatch.setattr(execution_module.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(execution_module.cv2, "imwrite", lambda *_args: True)
    monkeypatch.setattr(execution_module, "ContentAddressedCache", Cache)
    monkeypatch.setattr(execution_module, "ProvenanceTracker", NoopProvenance)
    monkeypatch.setattr(execution_module, "ForensicAuditLogger", NoopAudit)
    monkeypatch.setattr(execution_module, "EvidenceReader", FakeReader)
    monkeypatch.setattr(execution_module.registry, "get", lambda _name: IdentityOperation())

    def run(upstream_parameter):
        recipe = RecipeDAG(
            recipe_id="REC-PARENT-HASH",
            case_id="CASE-PARENT-HASH",
            evidence_id="EVID-PARENT-HASH",
            name="Parent hash propagation",
            nodes=[
                RecipeNode(node_id="parent", operation="identity", params={"setting": upstream_parameter}),
                RecipeNode(node_id="child", operation="identity", params={}, inputs=["parent"]),
            ],
        )
        ExecutionEngine(FakeDB()).execute_recipe(recipe, operator="tester", is_preview=True)
        return Cache.instances[-1].keys

    keys_a = run(1)
    keys_b = run(2)
    assert keys_a[0] != keys_b[0]
    assert keys_a[1] != keys_b[1]


def test_m2_derived_artifact_schema_stores_recipe_parent_and_output_hashes():
    from cctv_forensics.database.models import DerivedArtifact

    columns = set(DerivedArtifact.__table__.columns.keys())
    assert {"recipe_hash", "parent_hash", "output_hash", "node_hash"} <= columns


def test_provenance_tracker_persists_m4_hash_links_in_sqlite(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from cctv_forensics.database.models import Base, DerivedArtifact
    from cctv_forensics.m2_integrity.provenance import ProvenanceTracker

    engine = create_engine(f"sqlite:///{tmp_path / 'm4-provenance.db'}")
    Base.metadata.create_all(engine)
    artifact_file = tmp_path / "aligned.png"
    artifact_file.write_bytes(b"m4-derived-artifact")
    with Session(engine) as session:
        artifact = ProvenanceTracker(session).register_artifact(
            artifact_id="ART-M4-PROVENANCE",
            evidence_id="EVID-M4-PROVENANCE",
            recipe_id="REC-M4-PROVENANCE",
            node_id="warp",
            artifact_type="image/png",
            tier=OperationalTier.EVIDENTIARY,
            determinism_class=DeterminismClass.D0,
            storage_path=artifact_file,
            operator="tester",
            parent_hash="a" * 64,
            recipe_hash="b" * 64,
            output_hash="c" * 64,
            node_hash="d" * 64,
        )
        persisted = session.query(DerivedArtifact).filter_by(id=artifact.id).one()
        assert persisted.parent_hash == "a" * 64
        assert persisted.recipe_hash == "b" * 64
        assert persisted.output_hash == "c" * 64
        assert persisted.node_hash == "d" * 64
    engine.dispose()


def test_init_db_adds_m4_hash_columns_to_legacy_artifact_table(monkeypatch, tmp_path):
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.orm import sessionmaker
    import cctv_forensics.database.session as session_module
    from cctv_forensics.database.models import Base

    engine = create_engine(f"sqlite:///{tmp_path / 'legacy-artifact-schema.db'}")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE derived_artifacts"))
        connection.execute(text("""
            CREATE TABLE derived_artifacts (
                id VARCHAR(64) PRIMARY KEY,
                evidence_id VARCHAR(64) NOT NULL,
                recipe_id VARCHAR(64) NOT NULL,
                node_id VARCHAR(64) NOT NULL,
                artifact_type VARCHAR(64) NOT NULL,
                tier VARCHAR(32) NOT NULL,
                determinism_class VARCHAR(16) NOT NULL,
                sha256_hash VARCHAR(64) NOT NULL,
                storage_path VARCHAR(512) NOT NULL,
                operator VARCHAR(128) NOT NULL,
                created_at DATETIME NOT NULL
            )
        """))

    monkeypatch.setattr(session_module, "engine", engine)
    monkeypatch.setattr(session_module, "SessionLocal", sessionmaker(bind=engine))
    session_module.init_db()
    columns = {column["name"] for column in inspect(engine).get_columns("derived_artifacts")}
    assert {"recipe_hash", "parent_hash", "output_hash", "node_hash"} <= columns
    engine.dispose()


def test_m4_recipe_execution_registers_output_hashes_in_m2(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import cv2
    import cctv_forensics.m3_engine.execution as execution_module
    from cctv_forensics.m3_engine.execution import ExecutionEngine
    from cctv_forensics.m4_geometry.operations import M4ComposeWarpOperation
    from cctv_forensics.m4_geometry.schemas import TransformEntry
    from cctv_forensics.m2_integrity.hasher import hash_decoded_frame

    frame = np.full((32, 48), 90, dtype=np.uint8)

    class Capture:
        def __init__(self, _path):
            self.returned = False

        def read(self):
            if self.returned:
                return False, None
            self.returned = True
            return True, frame.copy()

        def isOpened(self):
            return True

        def release(self):
            return None

    class Cache:
        def __init__(self, _path):
            pass

        def get(self, _key, _input_hash):
            return None

        def put(self, _key, _input_hash, _frames):
            return None

    class FakeDB:
        def query(self, _model):
            return SimpleNamespace(filter=lambda *_: SimpleNamespace(first=lambda: SimpleNamespace(
                storage_path="unused.mp4", sha256_hash="a" * 64
            )))

    class CaptureProvenance:
        instances = []

        def __init__(self, _db):
            self.registered = []
            CaptureProvenance.instances.append(self)

        def register_artifact(self, **kwargs):
            self.registered.append(kwargs)
            return SimpleNamespace(id="artifact")

    class NoopAudit:
        def __init__(self, *_args):
            pass

        def log_event(self, **_kwargs):
            pass

    class FakeReader:
        def open_video(self, _path, _sha256):
            return Capture(_path)

    monkeypatch.setattr(execution_module.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(execution_module.cv2, "imwrite", lambda *_args: True)
    monkeypatch.setattr(execution_module, "ContentAddressedCache", Cache)
    monkeypatch.setattr(execution_module, "ProvenanceTracker", CaptureProvenance)
    monkeypatch.setattr(execution_module, "ForensicAuditLogger", NoopAudit)
    monkeypatch.setattr(execution_module, "EvidenceReader", FakeReader)
    monkeypatch.setattr(execution_module.settings, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(
        execution_module.registry,
        "get",
        lambda name: M4ComposeWarpOperation() if name == "m4_compose_warp" else registry.get(name),
    )

    recipe = RecipeDAG(
        recipe_id="REC-M4-PROVENANCE",
        case_id="CASE-M4-PROVENANCE",
        evidence_id="EVID-M4-PROVENANCE",
        name="M4 provenance",
        nodes=[RecipeNode(
            node_id="warp",
            operation="m4_compose_warp",
            params={
                "transform_table": {
                    "width": 48,
                    "height": 32,
                    "transforms": [TransformEntry.from_matrix(0, np.eye(3)).model_dump(mode="json")],
                }
            },
        )],
    )
    recipe.nodes[0].node_hash = recipe.nodes[0].compute_node_hash({"SOURCE_EVIDENCE": "a" * 64})
    expected_recipe_hash = recipe.compute_recipe_hash()
    result = ExecutionEngine(FakeDB()).execute_recipe(recipe, operator="tester", is_preview=True)
    record = result["execution_records"][0]
    registered = CaptureProvenance.instances[-1].registered[0]

    assert result["recipe_hash"] == expected_recipe_hash
    assert record["parent_hash"] == "a" * 64
    assert record["recipe_hash"] == result["recipe_hash"]
    expected_preview = frame.copy()
    cv2.putText(
        expected_preview,
        "PREVIEW - NOT FOR EVIDENCE",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    assert record["output_hash"] == hash_decoded_frame(expected_preview)
    assert result["final_output_hash"] == record["output_hash"]
    assert registered["parent_hash"] == record["parent_hash"]
    assert registered["recipe_hash"] == record["recipe_hash"]
    assert registered["output_hash"] == record["output_hash"]
    assert registered["node_hash"] == record["node_hash"]

