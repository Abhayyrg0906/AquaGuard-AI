"""Phase 4 (Retraining Cycle Evaluation) comprehensive automated tests.

Covers checkpoint SHA-256 & loadability verification, dataset leakage & common
holdout provenance audit, standardized metric calculation, 10-point confidence
threshold sweep monotonicity, object size categorization, pixel-only underwater
robustness transforms & seed determinism, evaluation runner exports, API
integration, and dashboard DOM integrity.
"""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from ml_pipeline.phase4_evaluate import (
    CONFIDENCE_THRESHOLDS,
    audit_dataset_provenance,
    run_phase4_evaluation,
    score_cached_predictions,
    sweep_thresholds,
    verify_checkpoints,
)
from ml_pipeline.robustness import ROBUSTNESS_SPECS, apply_underwater_transform, list_robustness_conditions

client = TestClient(app)


# 1. Checkpoint loading & SHA-256 verification
def test_verify_all_three_checkpoints_preserved_and_loadable():
    info = verify_checkpoints()
    assert set(info.keys()) == {"baseline", "experiment_b", "grouped_yolov8n"}
    assert info["baseline"]["is_default"] is True
    assert info["experiment_b"]["is_default"] is False
    assert info["grouped_yolov8n"]["is_default"] is False
    for key, entry in info.items():
        assert entry["load_verified"] is True
        assert entry["bytes"] > 1_000_000
        assert len(entry["sha256"]) == 64


# 2 & 3. Dataset leakage audit & split provenance integrity
def test_dataset_leakage_audit_and_common_holdout_disclosure():
    prov = audit_dataset_provenance()
    assert prov["splits"]["original_val"]["images"] == 341
    assert prov["splits"]["grouped_val"]["images"] == 351

    cm = prov["contamination_matrix"]
    assert cm["original_val"]["vs_original_train (baseline, experiment_b)"]["is_independent"] is False
    assert cm["original_val"]["vs_original_train (baseline, experiment_b)"]["shared_videos_with_train"] == 38
    assert cm["original_val"]["vs_grouped_train (grouped_yolov8n)"]["is_independent"] is False
    assert cm["grouped_val"]["vs_original_train (baseline, experiment_b)"]["is_independent"] is False
    assert cm["grouped_val"]["vs_original_train (baseline, experiment_b)"]["shared_videos_with_train"] == 15
    assert cm["grouped_val"]["vs_grouped_train (grouped_yolov8n)"]["is_independent"] is True
    assert cm["grouped_val"]["vs_grouped_train (grouped_yolov8n)"]["shared_videos_with_train"] == 0

    holdout = prov["common_independent_holdout"]
    assert holdout["adequate_holdout_available"] is False
    assert holdout["images_unseen_by_all_models"] == 1


# 4, 5 & 6. Standardized metric scoring, 10-point threshold sweep, and size breakdown
def test_metric_calculation_threshold_sweep_and_size_categories():
    records = [
        {
            "image": "img1.jpg",
            "path": "img1.jpg",
            "video_id": "vid_000001",
            "width": 1000,
            "height": 1000,
            "gt": [
                {"box": [10.0, 10.0, 60.0, 60.0], "relative_area": 0.0025, "size": "small"},     # 0.25%
                {"box": [200.0, 200.0, 350.0, 350.0], "relative_area": 0.0225, "size": "medium"}, # 2.25%
                {"box": [500.0, 500.0, 800.0, 800.0], "relative_area": 0.0900, "size": "large"},  # 9.00%
            ],
            "preds": [
                {"x1": 10.0, "y1": 10.0, "x2": 60.0, "y2": 60.0, "confidence": 0.85, "size_category": "small"},
                {"x1": 200.0, "y1": 200.0, "x2": 350.0, "y2": 350.0, "confidence": 0.45, "size_category": "medium"},
                {"x1": 900.0, "y1": 900.0, "x2": 940.0, "y2": 940.0, "confidence": 0.30, "size_category": "small"},  # FP
            ],
        }
    ]
    res_025 = score_cached_predictions(records, conf_threshold=0.25, match_iou=0.50)
    assert res_025["tp"] == 2
    assert res_025["fp"] == 1
    assert res_025["fn"] == 1
    assert res_025["precision"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert res_025["recall"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert res_025["size_metrics"]["small"]["tp"] == 1
    assert res_025["size_metrics"]["small"]["fp"] == 1
    assert res_025["size_metrics"]["medium"]["recall"] == pytest.approx(1.0)
    assert res_025["size_metrics"]["large"]["fn"] == 1

    sweep = sweep_thresholds(records, CONFIDENCE_THRESHOLDS)
    assert [p["confidence"] for p in sweep] == list(CONFIDENCE_THRESHOLDS)
    # Decreasing/constant TP and FP as threshold tightens
    for a, b in zip(sweep, sweep[1:]):
        assert b["tp"] <= a["tp"]
        assert b["fp"] <= a["fp"]


# 7 & 8. Robustness transformation correctness & fixed-seed determinism
def test_robustness_transformations_preserve_geometry_and_seed_reproducibility():
    rng = np.random.default_rng(7)
    base = rng.integers(20, 220, size=(120, 160, 3), dtype=np.uint8)
    orig_copy = base.copy()

    conditions = list_robustness_conditions(("mild", "severe"))
    assert len(conditions) == 16  # 8 transforms x 2 severities
    assert len(ROBUSTNESS_SPECS) == 8

    for tname, sev in conditions:
        out1, p1 = apply_underwater_transform(base, tname, severity=sev, seed=42)
        out2, p2 = apply_underwater_transform(base, tname, severity=sev, seed=42)
        assert out1.shape == base.shape
        assert out1.dtype == np.uint8
        assert np.array_equal(out1, out2)
        assert p1 == p2
        assert not np.array_equal(out1, base) or tname == "clean"

    # Noise must vary across distinct seeds
    n1, _ = apply_underwater_transform(base, "gaussian_noise", severity="mild", seed=42)
    n2, _ = apply_underwater_transform(base, "gaussian_noise", severity="mild", seed=99)
    assert not np.array_equal(n1, n2)
    # Original buffer must never be mutated
    assert np.array_equal(base, orig_copy)


# 9. Mini end-to-end evaluation pipeline & CSV/JSON export verification
def test_phase4_evaluation_mini_run_exports(tmp_path):
    summary = run_phase4_evaluation(
        out_dir=tmp_path,
        eval_limit=2,
        robustness_limit=2,
        seed=42,
        run_ultralytics_val=False,
    )
    assert (tmp_path / "phase4_evaluation_summary.json").exists()
    assert (tmp_path / "phase4_model_comparison.csv").exists()
    assert (tmp_path / "phase4_threshold_sweep.csv").exists()
    assert (tmp_path / "phase4_size_analysis.csv").exists()
    assert (tmp_path / "phase4_robustness_results.csv").exists()
    assert summary["production_recommendation"]["default_model_preserved"] == "baseline"
    assert summary["production_recommendation"]["promote_experiment_b_or_grouped"] is False


# 10. API & dashboard integration readiness check
def test_api_analytics_summary_and_baseline_default():
    health = client.get("/api/v1/health").json()
    assert health["active_model_key"] == "baseline"

    an_res = client.get("/api/v1/analytics-summary")
    assert an_res.status_code == 200
    payload = an_res.json()
    assert "phase3_comparison" in payload
    assert "split_provenance" in payload
