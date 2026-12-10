"""Read-only evidence pinning, audited decision costs and scientific scope guards."""

from dataclasses import replace

import pytest
import test_policy_replay

from llm_scratch.data.datasets import file_sha256
from llm_scratch.reasoning.confidence_stopping import ConfidencePolicy, replay_confidence
from llm_scratch.research import confidence_review as review
from llm_scratch.research.confidence_baselines import COST_KEYS, costs
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.io import write_json


def test_catalog_pins_receipts_files_and_canonical_configs(tmp_path):
    data = tmp_path / "sample.jsonl"
    data.write_text('{"answer":"4"}\n')
    cfg = tmp_path / "configs/settings.json"
    cfg.parent.mkdir()
    cfg.write_bytes(b'{\r\n "value":1\r\n}\r\n')
    receipt = {
        "work_package": "WP09.2",
        "files": {
            "sample.jsonl": file_sha256(data),
            "configs/settings.json": "historical-platform-bytes",
        },
    }
    path = tmp_path / "receipt.json"
    write_json(path, receipt)
    specs = [{"phase": "WP09.2", "path": "receipt.json", "fingerprint": config_digest(receipt)}]
    configs = {"configs/settings.json": config_digest({"value": 1})}
    rs, catalog, audit = review.audit_catalog(tmp_path, specs, {}, configs)
    assert rs["WP09.2"] == receipt and len(catalog) == 2
    assert audit["canonical_configs_checked"] == 1
    cfg.write_text('{"value":1}\n')
    review.audit_catalog(tmp_path, specs, {}, configs)
    data.write_text('{"answer":"8"}\n')
    with pytest.raises(ValueError, match="checksum mismatch"):
        review.audit_catalog(tmp_path, specs, {}, configs)
    receipt["files"]["sample.jsonl"] = file_sha256(data)
    write_json(path, receipt)
    with pytest.raises(ValueError, match="receipt fingerprint"):
        review.audit_catalog(tmp_path, specs, {}, configs)
    with pytest.raises(ValueError, match="inside project"):
        review.within(tmp_path, "../outside.json")
    with pytest.raises(ValueError, match="exclude weights"):
        review.within(tmp_path, "checkpoint.pt")


def test_reconstruct_committed_metrics_costs_regret_and_future_answer_rejection():
    a = replace(test_policy_replay.observation(["4"] * 5), question_id="a")
    b = replace(test_policy_replay.observation(["8", "8", "4", "4", "4"]), question_id="b")
    groups = [a, b]
    p = ConfidencePolicy("raw", "raw_threshold", 2, 5, 0.9, 6)
    decisions = [replay_confidence(g, p) for g in groups]
    rows = review.reconstruct_rows(
        groups, decisions, {"a": "4", "b": "4"}, {"a": 10, "b": 10}, {"raw": "raw_threshold"}
    )
    reference = {g.question_id: {k: costs(g, 5, 10)[k] for k in COST_KEYS} for g in groups}
    m = review.summarize_rows(rows, reference, ["raw"])[0]
    assert m["accuracy"] == 0.5 and m["wrong_early_stops"] == m["avoidable_wrong_early_stops"] == 1
    assert m["mean_draws"] == 2 and m["prefix_savings"] == 0.75
    assert m["batch_savings"] == 0
    decisions[1] = decisions[1] | {"answer": "4", "representative_index": 2}
    with pytest.raises(ValueError, match="not observed"):
        review.reconstruct_rows(
            groups, decisions, {"a": "4", "b": "4"}, {"a": 10, "b": 10}, {"raw": "raw_threshold"}
        )


def test_scope_refuses_inflating_real_scientific_acceptance():
    receipts = {
        p: {"scope": {"real_calibrator_fitted": False, "evaluation_scored": False}}
        for p in ["WP09.3", "WP09.4A", "WP09.4B", "WP09.5"]
    }
    receipts["WP09.1"] = {"held_out_predictions_generated": False}
    receipts["WP09.2"] = {
        "report": {"evaluation_scored": False, "threshold_partition_scored": False}
    }
    review.scope_check(receipts)
    receipts["WP09.5"]["scope"]["real_calibrator_fitted"] = True
    with pytest.raises(ValueError, match="scope differs"):
        review.scope_check(receipts)


def test_gain_loss_counterbalances_and_numeric_tolerance_does_not_change_counts():
    rows = [
        {"policy_id": p, "question_id": q, "trial_seed": 42, "correct": correct}
        for p, vals in [("fixed-k16", [True, False]), ("cges_lns-min2-t90", [False, True])]
        for q, correct in zip(["a", "b"], vals, strict=True)
    ]
    assert review.synthetic_gain_loss(rows) == [
        {"policy_id": "cges_lns-min2-t90", "observations": 2, "lost_correct": 1, "rescued_wrong": 1}
    ]
    review.same({"score": 0.9 + 1e-14}, {"score": 0.9})
    with pytest.raises(ValueError, match="numeric mismatch"):
        review.same(0.91, 0.9)
    with pytest.raises(ValueError, match="value mismatch"):
        review.same(1, True)
