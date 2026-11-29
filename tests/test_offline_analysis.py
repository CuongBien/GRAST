"""Offline CLI repeatability, zero inference, source guards and plan arithmetic."""

import copy
import json
from pathlib import Path

import pytest
import test_benchmark_registry
import torch

from llm_scratch.cli import main
from llm_scratch.data.datasets import file_sha256
from llm_scratch.evaluation import offline_analysis
from llm_scratch.research.confidence_pilot import read_rows
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root, registry, bank, cohort, _ = test_benchmark_registry.source.__wrapped__(tmp_path_factory)
    protocol = json.loads((ROOT / "experiments/wp10_analysis_protocol_v1.json").read_text())
    write_json(root / "analysis-protocol.json", protocol)
    plan = json.loads((ROOT / "experiments/wp10_ablation_plan_v1.json").read_text())
    plan.update(cohort_id=cohort["id"], cohort_fingerprint=cohort["fingerprint"], question_count=2)
    plan["budget"] = {
        k: v // 10 if k != "total_collections" else v for k, v in plan["budget"].items()
    }
    plan["fingerprint"] = config_digest({k: v for k, v in plan.items() if k != "fingerprint"})
    write_json(root / "ablation-plan.json", plan)
    config = json.loads((ROOT / "configs/evaluation/wp10_analysis.json").read_text())
    config.update(
        project_root=str(root),
        benchmark_config=registry.name,
        benchmark_config_sha256=file_sha256(registry),
        analysis_protocol="analysis-protocol.json",
        ablation_plan="ablation-plan.json",
        ablation_plan_fingerprint=plan["fingerprint"],
    )
    config["artifacts"]["root"] = str(root / "analysis-runs")
    path = root / "analysis.json"
    write_json(path, config)
    return root, path, bank, config, plan


def test_cli_and_repeat_are_identical_without_forward_load_fit_selection_or_replay(
    source, monkeypatch
):
    from llm_scratch.reasoning import calibrators
    from llm_scratch.research import confidence_policies, policy_replay

    root, path, bank, _, _ = source

    def forbidden(*args, **kwargs):
        raise AssertionError("WP10.2 is offline analysis only")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.nn.Module, "__call__", forbidden)
    monkeypatch.setattr(calibrators, "fit_calibrator", forbidden)
    monkeypatch.setattr(confidence_policies, "select_thresholds", forbidden)
    monkeypatch.setattr(policy_replay, "replay_one", forbidden)
    assert main(["analyze-bank", "--config", str(path)]) == 0
    first = next((root / "analysis-runs").iterdir())
    second = offline_analysis.run(path)
    for name in (
        "analysis_results.json",
        "input_manifest.json",
        "modal_cells.csv",
        "error_pairs.csv",
        "k_ablations.csv",
        "factor_pair_audit.csv",
        "factor_ablations.csv",
        "modal_trials.scored.jsonl",
    ):
        assert (first / "artifacts/analysis" / name).read_bytes() == (
            second / "artifacts/analysis" / name
        ).read_bytes()
    report = json.loads((first / "artifacts/analysis/analysis_results.json").read_text())
    assert len(report["modal_cells"]) == 15 and len(report["k_ablations"]) == 21
    assert len(report["error_pairs"]) == 405
    assert len(read_rows(first / "artifacts/analysis/modal_trials.scored.jsonl")) == 30
    assert not any(report["activities"].values()) and not report["factor_ablations"]
    assert report["online_latency_ms"] is report["online_vram_bytes"] is None
    assert report["collections"][0]["domain"] == "authored_fixture"
    bank.assert_unchanged()


def test_pinned_registry_protocol_and_output_guards(source):
    root, path, bank, config, _ = source
    with pytest.raises(ValueError, match="outside frozen"):
        offline_analysis.run(path, bank.root / "bad-output")
    with pytest.raises(ValueError, match="outside frozen"):
        offline_analysis.run(path, root / "inputs" / "bad-output")
    bad = copy.deepcopy(config)
    bad["benchmark_config_sha256"] = "0" * 64
    write_json(root / "bad-registry.json", bad)
    with pytest.raises(ValueError, match="registry checksum"):
        offline_analysis.run(root / "bad-registry.json")
    bad["benchmark_config_sha256"] = config["benchmark_config_sha256"]
    bad["analysis_protocol_fingerprint"] = "0" * 64
    write_json(root / "bad-protocol.json", bad)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        offline_analysis.run(root / "bad-protocol.json")


def test_prospective_budget_cannot_invent_reuse_or_change_reserved_partition(source):
    _, _, _, _, plan = source
    cohorts = [
        {
            "cohort_id": plan["cohort_id"],
            "cohort_fingerprint": plan["cohort_fingerprint"],
            "partition": "calibration_fit",
            "question_count": 2,
        }
    ]
    result = offline_analysis.validate_plan(plan, cohorts, [1, 2, 4, 8, 16])
    assert result["conditional_budget"]["new_candidates"] == 480
    assert result["fallback_new_candidates_without_reuse"] == 576
    bad = copy.deepcopy(plan)
    bad["budget"]["reused_candidates"] += 1
    with pytest.raises(ValueError, match="budget arithmetic"):
        offline_analysis.validate_plan(bad, cohorts, [1, 2, 4, 8, 16])
    bad = copy.deepcopy(plan)
    bad["partition"] = "evaluation"
    with pytest.raises(ValueError, match="frozen diagnostic cohort"):
        offline_analysis.validate_plan(bad, cohorts, [1, 2, 4, 8, 16])
    bad = copy.deepcopy(plan)
    bad["reuse"].append(bad["reuse"][0] | {"bank_fingerprint": "f" * 64})
    with pytest.raises(ValueError, match="reuse entries"):
        offline_analysis.validate_plan(bad, cohorts, [1, 2, 4, 8, 16])
