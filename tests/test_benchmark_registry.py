"""CLI acceptance with an authored bank; cohort, source and reserved-split guards."""

import copy
import json
from pathlib import Path

import pytest
import test_confidence_baselines
import torch

from llm_scratch.cli import main
from llm_scratch.data.datasets import file_sha256
from llm_scratch.evaluation import benchmarks
from llm_scratch.research.confidence_pilot import read_rows
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root, _, bank, _, plan = test_confidence_baselines.source.__wrapped__(tmp_path_factory)
    questions = read_rows(bank.root / "questions.jsonl")
    cohort = {
        "schema_version": 1,
        "id": "authored-bank-fixture",
        "domain": "authored_fixture",
        "partition": "calibration_fit",
        "question_ids": bank.manifest["question_ids"],
        "questions_fingerprint": config_digest(sorted(questions, key=lambda q: q["question_id"])),
        "pilot_plan": {"path": "inputs/plan.json", "fingerprint": plan["fingerprint"]},
    }
    cohort["fingerprint"] = config_digest(cohort)
    write_json(root / "cohort.json", cohort)
    protocol = json.loads((ROOT / "experiments/wp10_protocol_v1.json").read_text())
    write_json(root / "protocol.json", protocol)
    cfg = json.loads((ROOT / "configs/evaluation/wp10_benchmark.json").read_text())
    cfg["project_root"] = str(root)
    cfg["protocol"] = "protocol.json"
    cfg["artifacts"]["root"] = str(root / "benchmark-runs")
    cfg["collections"] = [
        {
            "id": "fixture-t080",
            "bank": bank.root.relative_to(root).as_posix(),
            "bank_fingerprint": bank.fingerprint,
            "cohort_manifest": "cohort.json",
            "cohort_fingerprint": cohort["fingerprint"],
            "references": "references.jsonl",
            "references_sha256": file_sha256(root / "references.jsonl"),
            "policy_evidence": None,
        }
    ]
    path = root / "benchmark.json"
    write_json(path, cfg)
    return root, path, bank, cohort, cfg


def test_cli_repeat_no_model_or_fit_and_outputs_have_complete_cells(source, monkeypatch):
    root, path, bank, _, _ = source

    def forbidden(*args, **kwargs):
        raise AssertionError("Offline benchmark must not load/forward a model")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.nn.Module, "__call__", forbidden)
    assert main(["benchmark", "--config", str(path)]) == 0
    first = next((root / "benchmark-runs").iterdir())
    second = benchmarks.run(path)
    names = [
        "benchmark_results.json",
        "input_manifest.json",
        "bank_metrics.csv",
        "raw_reliability_bins.csv",
        "policy_metrics.csv",
        "trials.scored.jsonl",
    ]
    for name in names:
        assert (first / "artifacts/benchmark" / name).read_bytes() == (
            second / "artifacts/benchmark" / name
        ).read_bytes()
    report = json.loads((first / "artifacts/benchmark/benchmark_results.json").read_text())
    assert len(report["bank_metric_cells"]) == 60 and len(report["imported_policy_metrics"]) == 0
    assert report["online_latency_ms"] is report["online_vram_bytes"] is None
    assert not any(report["activities"].values())
    assert report["collections"][0]["partition_provenance"] == "verified_wp09_calibration_fit_plan"
    assert len(read_rows(first / "artifacts/benchmark/trials.scored.jsonl")) == 30
    assert list((first / "artifacts/benchmark/figures").rglob("*.png"))
    bank.assert_unchanged()


def test_wrong_cohort_partition_refused_before_reference_read(source, monkeypatch):
    root, _, _, cohort, cfg = source
    modified = copy.deepcopy(cohort)
    modified["partition"] = "evaluation"
    modified["fingerprint"] = config_digest(
        {k: v for k, v in modified.items() if k != "fingerprint"}
    )
    write_json(root / "reserved-cohort.json", modified)
    spec = copy.deepcopy(cfg["collections"][0])
    spec.update(cohort_manifest="reserved-cohort.json", cohort_fingerprint=modified["fingerprint"])

    def forbidden(*args, **kwargs):
        raise AssertionError("Unauthorized split must fail before reading labels")

    monkeypatch.setattr(benchmarks, "load_references", forbidden)
    with pytest.raises(ValueError, match="partition is not authorized"):
        benchmarks.benchmark_collection(root, spec, [1, 2, 4, 8, 16], ["calibration_fit"])


def test_registry_rejects_duplicate_banks_and_tampered_policy_evidence(source):
    root, _, bank, _, cfg = source
    bad = copy.deepcopy(cfg)
    bad["collections"].append(bad["collections"][0] | {"id": "alias"})
    path = root / "duplicate.json"
    write_json(path, bad)
    with pytest.raises(ValueError, match="duplicate a bank"):
        benchmarks.load_config(path)
    report = {"work_package": "WP09.6", "bank_fingerprint": "f" * 64, "real_metrics": []}
    write_json(root / "bad-policy.json", report)
    with pytest.raises(ValueError, match="provenance mismatch"):
        benchmarks.import_policy_evidence(root / "bad-policy.json", config_digest(report), bank, [])
    with pytest.raises(ValueError, match="outside frozen"):
        benchmarks.run(root / "benchmark.json", bank.root / "bad-output")
    with pytest.raises(ValueError, match="outside frozen"):
        benchmarks.run(root / "benchmark.json", root / "inputs")
