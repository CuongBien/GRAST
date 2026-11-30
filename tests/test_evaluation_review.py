"""Analytical error oracles, archived-timing integrity and offline review boundaries."""

import copy
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_confidence_pilot
import test_policy_replay
import torch

from llm_scratch.cli import main
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.evaluation import benchmarks, offline_analysis, online_profiling, review
from llm_scratch.evaluation.profile_audit import audit_memory, audit_profile, audit_ticks
from llm_scratch.inference import online_policy_profile
from llm_scratch.inference.config import GenerationConfig
from llm_scratch.research import sample_bank
from llm_scratch.research.confidence_pilot import read_rows, write_rows
from llm_scratch.research.error_analysis import audit_literal_steps, select_failures
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


def test_literal_arithmetic_is_exact_and_never_executes_model_text():
    a = audit_literal_steps("R1 = 0.1 + 0.2 = 0.3. R2 = 12 + 9 = 20. R3 = 1 / 0 = 0.")
    assert [s["correct"] for s in a["parsed_steps"]] == [True, False, False]
    assert a["parsed_steps"][1]["computed_exact"] == "21"
    assert a["parsed_steps"][2]["computed_exact"] is None
    assert a["status"] == "local_arithmetic_inconsistency"
    assert audit_literal_steps("__import__('os').system('never execute')")["parsed_steps"] == []
    assert audit_literal_steps("R1 = 1e3 + 1 = 1001")["status"] == "no_literal_steps_parsed"


def test_failure_selection_is_distinct_deterministic_and_does_not_invent_cases():
    groups = tuple(
        replace(
            test_policy_replay.observation(["4"] * 4),
            question_id=f"q{i}",
            question=f"Compute {i}",
            difficulty="easy" if i % 2 else "hard",
            trial_seed=seed,
        )
        for i in range(6)
        for seed in (42, 43)
    )
    refs = {f"q{i}": "3" for i in range(6)}
    cases = select_failures(groups, refs, k=4)
    assert len({c["question_id"] for c in cases}) == 5
    assert [c["question_id"] for c in cases] == [
        c["question_id"] for c in select_failures(groups[::-1], refs, k=4)
    ]
    assert all(c["trial_seed"] == 42 and c["vote_share"] == 1 for c in cases)
    with pytest.raises(ValueError, match="Insufficient distinct"):
        select_failures(groups, refs | {"q0": "4", "q1": "4"}, k=4)


def test_clock_and_memory_oracles_reject_impossible_measurements():
    sample = {
        "token_ready_offsets_ns": [1000000, 2000000],
        "request_elapsed_ns": 3000000,
        "ttft_ms": 1.0,
        "next_token_latencies_ms": [1.0],
    }
    audit_ticks(sample)
    with pytest.raises(ValueError, match="Nonmonotonic"):
        audit_ticks(sample | {"token_ready_offsets_ns": [2000000, 1000000]})
    memory = {
        "baseline_allocated": 10,
        "end_allocated": 11,
        "peak_allocated": 12,
        "baseline_reserved": 20,
        "end_reserved": 20,
        "peak_reserved": 20,
        "peak_allocated_above_baseline": 2,
    }
    audit_memory(memory, True)
    with pytest.raises(ValueError, match="peaks"):
        audit_memory(memory | {"peak_allocated": 10}, True)
    with pytest.raises(ValueError, match="CPU profiling"):
        audit_memory(memory, False)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    base, _, checkpoint, _ = test_confidence_pilot.inputs.__wrapped__(tmp_path_factory)
    root = base / "review-source"
    (root / "checkpoints").mkdir(parents=True)
    shutil.copyfile(checkpoint, root / "checkpoints/selected.pt")
    codec = ByteBPETokenizer.load(base / "inputs/tokenizer")
    tokens = codec.encode(
        "R1 = 1 + 2 = 4.</think><final>4</final>",
        allowed_special={"</think>", "<final>", "</final>"},
        add_eos=True,
    )

    def fake_generate(model, ids, mask, *, on_token=None, **kwargs):
        generated = torch.tensor([tokens] * ids.shape[0], device=ids.device)
        if on_token:
            for step in range(len(tokens)):
                on_token(
                    step,
                    generated[:, step],
                    torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device),
                )
        return SimpleNamespace(
            generated_ids=generated,
            generated_mask=torch.ones_like(generated, dtype=torch.bool),
            generated_logprobs=torch.full(generated.shape, -1.0, device=ids.device),
            finish_reasons=("eos",) * ids.shape[0],
        )

    questions = [
        {
            "question_id": f"authored-{i}",
            "question": f"R1 is the sum of 1 and 2. What is R1? Example {i}.",
            "source": "authored-fixture",
            "split": "validation",
            "difficulty": "easy" if i % 2 else "hard",
            "operation_count": 1,
            "reasoning_steps": 1,
            "prompt_length": "short",
            "prompt_word_count": len(f"R1 is the sum of 1 and 2. What is R1? Example {i}.".split()),
        }
        for i in range(5)
    ]
    cp = {
        "id": "fixture-selected",
        "kind": "curriculum_selected",
        "path": str(root / "checkpoints/selected.pt"),
        "sha256": file_sha256(root / "checkpoints/selected.pt"),
    }
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sample_bank, "generate", fake_generate)
        sample_bank.build_bank(
            root / "bank",
            questions,
            codec,
            [cp],
            generation=GenerationConfig(
                max_new_tokens=128,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                eos_token_id=codec.eos_token_id,
            ),
            trial_seeds=[42],
            candidates_per_question=16,
            batch_size=8,
            device="cpu",
        )
    bank = sample_bank.SampleBank(root / "bank")
    cohort = {
        "schema_version": 1,
        "id": "review-authored-fixture",
        "domain": "authored_fixture",
        "partition": "calibration_fit",
        "question_ids": bank.manifest["question_ids"],
        "questions_fingerprint": config_digest(sorted(questions, key=lambda q: q["question_id"])),
        "pilot_plan": None,
    }
    cohort["fingerprint"] = config_digest(cohort)
    write_json(root / "cohort.json", cohort)
    write_rows(
        root / "references.jsonl",
        [
            {"question_id": q["question_id"], "split": "validation", "canonical_answer": "3"}
            for q in questions
        ],
    )
    for name in ["wp10_protocol_v1", "wp10_analysis_protocol_v1", "wp10_review_protocol_v1"]:
        shutil.copyfile(ROOT / f"experiments/{name}.json", root / f"{name}.json")
    registry = json.loads((ROOT / "configs/evaluation/wp10_benchmark.json").read_text())
    registry.update(project_root=str(root), protocol="wp10_protocol_v1.json")
    registry["artifacts"]["root"] = str(root / "benchmark-runs")
    registry["collections"] = [
        {
            "id": "authored-bank",
            "bank": "bank",
            "bank_fingerprint": bank.fingerprint,
            "cohort_manifest": "cohort.json",
            "cohort_fingerprint": cohort["fingerprint"],
            "references": "references.jsonl",
            "references_sha256": file_sha256(root / "references.jsonl"),
            "policy_evidence": None,
        }
    ]
    write_json(root / "registry.json", registry)
    b_run = benchmarks.run(root / "registry.json")
    plan = json.loads((ROOT / "experiments/wp10_ablation_plan_v1.json").read_text())
    plan.update(
        cohort_id=cohort["id"],
        cohort_fingerprint=cohort["fingerprint"],
        question_count=5,
        trial_seeds=[42],
        reuse=[],
        tokenizer_fingerprint=codec.fingerprint,
    )
    plan["budget"] = {
        "total_collections": 6,
        "total_candidates": 480,
        "reused_candidates": 0,
        "new_candidates": 480,
        "total_max_generated_tokens": 61440,
        "new_max_generated_tokens": 61440,
    }
    plan["fingerprint"] = config_digest({k: v for k, v in plan.items() if k != "fingerprint"})
    write_json(root / "plan.json", plan)
    cfg = json.loads((ROOT / "configs/evaluation/wp10_analysis.json").read_text())
    cfg.update(
        project_root=str(root),
        benchmark_config="registry.json",
        benchmark_config_sha256=file_sha256(root / "registry.json"),
        analysis_protocol="wp10_analysis_protocol_v1.json",
        ablation_plan="plan.json",
        ablation_plan_fingerprint=plan["fingerprint"],
    )
    cfg["artifacts"]["root"] = str(root / "analysis-runs")
    write_json(root / "analysis.json", cfg)
    a_run = offline_analysis.run(root / "analysis.json")
    p = json.loads((ROOT / "experiments/wp10_online_protocol_v1.json").read_text())
    p["device"] = "cpu"
    p["system_matrix"].update(
        prompt_lengths=[4, 8], new_tokens=3, context_length=512, warmup=1, repeats=1
    )
    p["policy_workload"].update(
        question_ids=bank.manifest["question_ids"],
        questions_fingerprint=config_digest(questions),
        trial_seeds=[42],
        warmup=1,
        repeats=1,
    )
    p["fingerprint"] = config_digest({k: v for k, v in p.items() if k != "fingerprint"})
    write_json(root / "online-protocol.json", p)
    ocfg = json.loads((ROOT / "configs/evaluation/wp10_online.json").read_text())
    ocfg.update(
        project_root=str(root),
        protocol="online-protocol.json",
        protocol_fingerprint=p["fingerprint"],
        bank="bank",
        bank_fingerprint=bank.fingerprint,
        cohort_manifest="cohort.json",
        cohort_fingerprint=cohort["fingerprint"],
        checkpoint=cp | {"path": "checkpoints/selected.pt"},
    )
    ocfg["artifacts"]["root"] = str(root / "online-runs")
    write_json(root / "online.json", ocfg)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(online_policy_profile, "generate", fake_generate)
        o_run = online_profiling.run(root / "online.json")
    raw = o_run / "artifacts/online/policy_requests.jsonl"
    report_path = o_run / "artifacts/online/online_results.json"
    original = json.loads(report_path.read_text())
    stripped = [
        {k: v for k, v in row.items() if k not in {"generated_ids", "prediction", "history"}}
        for row in read_rows(raw)
    ]
    write_json(
        root / "timings.json",
        {
            "work_package": "WP10.3",
            "report_sha256": file_sha256(report_path),
            "omitted_fields": ["generated_ids", "prediction", "history"],
            "policy_requests": stripped,
        },
    )
    raw_name = raw.relative_to(root).as_posix()
    receipt = {
        "work_package": "WP10.3",
        "report_fingerprint": config_digest(original),
        "source_run": o_run.relative_to(root).as_posix(),
        "files": {
            p.relative_to(root).as_posix(): file_sha256(p)
            for p in [raw, o_run / "run.json", o_run / "metadata.json"]
        },
    }
    write_json(root / "receipt.json", receipt)

    def pin(path):
        return {
            "path": path.relative_to(root).as_posix(),
            "fingerprint": config_digest(json.loads(path.read_text())),
        }

    cfg = json.loads((ROOT / "configs/evaluation/wp10_review.json").read_text())
    cfg.update(
        project_root=str(root),
        protocol="wp10_review_protocol_v1.json",
        registry=pin(root / "registry.json"),
        evidence={
            "benchmark": pin(b_run / "artifacts/benchmark/benchmark_results.json"),
            "analysis": pin(a_run / "artifacts/analysis/analysis_results.json"),
            "online": pin(report_path),
            "online_timings": pin(root / "timings.json"),
            "online_receipt": pin(root / "receipt.json"),
            "ablation_plan": pin(root / "plan.json"),
        },
        online_raw_requests={"path": raw_name, "sha256": file_sha256(raw)},
    )
    cfg["artifacts"]["root"] = str(root / "review-runs")
    write_json(root / "review.json", cfg)
    return root, bank, cfg, original, read_rows(raw), codec


def test_review_is_repeatable_model_free_and_reports_scope_limits(source, monkeypatch):
    from llm_scratch.reasoning import calibrators
    from llm_scratch.research import confidence_policies, policy_replay

    root, bank, _, _, _, _ = source

    def forbidden(*a, **k):
        raise AssertionError("Review cannot infer, fit, select or create a new replay")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.nn.Module, "__call__", forbidden)
    monkeypatch.setattr(calibrators, "fit_calibrator", forbidden)
    monkeypatch.setattr(confidence_policies, "select_thresholds", forbidden)
    monkeypatch.setattr(policy_replay, "replay_one", forbidden)
    assert main(["review-evaluation", "--config", str(root / "review.json")]) == 0
    first = next((root / "review-runs").iterdir())
    second = review.run(root / "review.json")
    for name in [
        "report.json",
        "report.md",
        "input_manifest.json",
        "failure_cases.json",
        "acceptance.csv",
        "bank_metrics.csv",
        "accuracy_token_tradeoff.csv",
        "reliability_bins.csv",
        "k_ablations.csv",
        "online_timing_audit.jsonl",
    ]:
        assert (first / "artifacts/review" / name).read_bytes() == (
            second / "artifacts/review" / name
        ).read_bytes()
    r = json.loads((first / "artifacts/review/report.json").read_text())
    assert r["domain"] == "authored_fixture" and len(r["failure_cases"]) == 5
    assert r["scientific_acceptance"] == "partial_not_heldout_efficacy"
    assert not r["scopes"]["accuracy_latency_cohorts_pooled"]
    assert not any(
        v for k, v in r["activities"].items() if k != "prior_decisions_and_timings_audited"
    )
    assert len(list((first / "artifacts/review/figures").rglob("*.png"))) == 5
    bank.assert_unchanged()


def test_timing_semantics_and_frozen_output_guards_reject_tampering(source):
    root, bank, cfg, report, raw, codec = source
    timing = json.loads((root / "timings.json").read_text())
    changed = copy.deepcopy(raw)
    changed[0]["request_elapsed_ns"] = 1
    sanitized = copy.deepcopy(timing)
    sanitized["policy_requests"] = [
        {k: v for k, v in row.items() if k not in timing["omitted_fields"]} for row in changed
    ]
    with pytest.raises(ValueError, match="Evidence numeric|Nonmonotonic"):
        audit_profile(report, sanitized, changed, bank, codec)
    with pytest.raises(ValueError, match="outside frozen"):
        review.run(root / "review.json", bank.root / "oops")
    bad = copy.deepcopy(cfg)
    bad["evidence"]["online"]["fingerprint"] = "0" * 64
    write_json(root / "bad.json", bad)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        review.run(root / "bad.json")


def test_reserved_partition_rejected_before_label_read(source, monkeypatch):
    root, _, cfg, _, _, _ = source
    cohort = json.loads((root / "cohort.json").read_text())
    cohort["partition"] = "evaluation"
    cohort["fingerprint"] = config_digest({k: v for k, v in cohort.items() if k != "fingerprint"})
    write_json(root / "reserved-cohort.json", cohort)
    registry = json.loads((root / "registry.json").read_text())
    registry["collections"][0].update(
        cohort_manifest="reserved-cohort.json", cohort_fingerprint=cohort["fingerprint"]
    )
    write_json(root / "reserved-registry.json", registry)
    changed = copy.deepcopy(cfg)
    changed["registry"] = {"path": "reserved-registry.json", "fingerprint": config_digest(registry)}
    write_json(root / "reserved-review.json", changed)

    def forbidden(*a, **k):
        raise AssertionError("Reserved labels must never be opened")

    monkeypatch.setattr(benchmarks, "load_references", forbidden)
    with pytest.raises(ValueError, match="partition is not authorized"):
        review.run(root / "reserved-review.json")


def test_manifest_covers_transitive_protocol_and_portable_review(source, monkeypatch):
    root, _, cfg, _, _, _ = source

    def forbidden(*a, **k):
        raise AssertionError("Portable review cannot load or forward model")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.nn.Module, "__call__", forbidden)
    run = review.run(root / "review.json", root / "portability-source-runs")
    art = run / "artifacts/review"
    manifest = json.loads((art / "input_manifest.json").read_text())
    assert "wp10_protocol_v1.json" in manifest["source_file_checksums"]
    portable = root / "portable"
    for name, sha in manifest["source_file_checksums"].items():
        dest = portable / "evidence" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, dest)
        assert file_sha256(dest) == sha
    config = copy.deepcopy(cfg)
    config["project_root"] = "../evidence"
    config["artifacts"]["root"] = "../reruns"
    write_json(portable / "configs/review.json", config)
    fresh = review.run(portable / "configs/review.json")
    for name in ["report.json", "report.md", "input_manifest.json", "failure_cases.json"]:
        assert (fresh / "artifacts/review" / name).read_bytes() == (art / name).read_bytes()
