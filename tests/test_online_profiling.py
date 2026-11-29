"""Batch overshoot, gold boundary, measured CPU integration and protocol guards."""

import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_confidence_pilot
import torch

from llm_scratch.cli import main
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.evaluation import online_profiling
from llm_scratch.inference import online_policy_profile as timing
from llm_scratch.inference.config import GenerationConfig
from llm_scratch.reasoning.stopping import Policy
from llm_scratch.research import confidence_pilot
from llm_scratch.research.sample_bank import SampleBank
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


def test_physical_batch_is_charged_and_only_consumed_prefix_enters_policy(monkeypatch):
    codec = ByteBPETokenizer(vocab_size=264)
    tokens = codec.encode(
        "R1 = 2 + 2 = 4.</think><final>4</final>",
        allowed_special={"</think>", "<final>", "</final>"},
        add_eos=True,
    )
    calls, prefixes = [], []

    def fake_generate(model, ids, mask, *, on_token, **kwargs):
        calls.append(ids.shape[0])
        batch = ids.shape[0]
        generated = torch.tensor([tokens] * batch)
        for step in range(len(tokens)):
            on_token(step, generated[:, step], torch.ones(batch, dtype=torch.bool))
        return SimpleNamespace(
            generated_ids=generated,
            generated_mask=torch.ones_like(generated, dtype=torch.bool),
            generated_logprobs=torch.full(generated.shape, -1.0),
            finish_reasons=("eos",) * batch,
        )

    original = timing.evaluate_prefix

    def guarded(group, policy):
        prefixes.append(len(group.candidates))
        assert len(group.candidates) in (1, 2)
        assert not hasattr(group, "reference")
        return original(group, policy)

    monkeypatch.setattr(timing, "generate", fake_generate)
    monkeypatch.setattr(timing, "evaluate_prefix", guarded)
    ids = torch.tensor([[1, 9]])
    sample = timing.measure_policy_request(
        None,
        codec,
        {"question_id": "a", "question": "Compute", "difficulty": "easy"},
        ids,
        torch.ones_like(ids),
        GenerationConfig(max_new_tokens=128, do_sample=True, eos_token_id=codec.eos_token_id),
        checkpoint_sha256="a" * 64,
        trial_seed=42,
        batch_size=8,
        max_draws=16,
        policy=Policy("unanimous", "agreement", 2, 16),
    )
    assert calls == [8] and prefixes == [1, 2]
    assert sample["logical_draws"] == 2 and sample["launched_candidates"] == 8
    assert sample["unused_candidates"] == 6
    assert sample["physical_generated_tokens"] == 8 * len(tokens)
    assert sample["consumed_prefix_tokens"] == 2 * len(tokens)
    assert sample["padded_generation_slots"] == sample["physical_generated_tokens"]
    assert (
        0 < sample["ttft_ms"] <= sample["first_candidate_ready_ms"] <= sample["decision_latency_ms"]
    )
    assert sample["vram_bytes"] is None
    expected = {}
    timing.verify_shared_outputs(sample, expected)
    bad = copy.deepcopy(sample)
    bad["generated_ids"][0] = [codec.eos_token_id]
    with pytest.raises(AssertionError, match="shared sampled"):
        timing.verify_shared_outputs(bad, expected)


def test_summary_counts_physical_tokens_and_does_not_invent_decode_intervals():
    sample = {
        "policy_id": "fixed-k1",
        "question_id": "q",
        "trial_seed": 42,
        "ttft_ms": 2.0,
        "first_candidate_ready_ms": 3.0,
        "decision_latency_ms": 4.0,
        "physical_tokens_per_second": 2000.0,
        "logical_draws": 1,
        "launched_candidates": 8,
        "unused_candidates": 7,
        "consumed_prefix_tokens": 1,
        "physical_generated_tokens": 8,
        "padded_generation_slots": 8,
        "vram_bytes": None,
        "batches": [{"next_token_latencies_ms": []}],
        "stored_bank_tokens_match": False,
    }
    result = timing.summarize_policy_samples([sample])[0]
    assert result["next_token_latency_ms"] is result["vram_bytes"] is None
    assert (
        result["mean_consumed_prefix_tokens"] == 1 and result["mean_physical_generated_tokens"] == 8
    )
    assert (
        result["stored_bank_match_status"] == "different_online_tokens_no_offline_equivalence_claim"
    )
    with pytest.raises(ValueError, match="CPU and CUDA"):
        timing.summarize_policy_samples([sample, sample | {"vram_bytes": {"peak_allocated": 42}}])


def test_eos_mask_counts_valid_tokens_separately_from_padded_slots(monkeypatch):
    codec = ByteBPETokenizer(vocab_size=264)
    eos = codec.eos_token_id

    def fake_generate(model, ids, mask, *, on_token, **kwargs):
        generated = torch.tensor([[eos, 0]] * 4 + [[10, eos]] * 4)
        valid = torch.tensor([[True, False]] * 4 + [[True, True]] * 4)
        for i in range(2):
            on_token(i, generated[:, i], valid[:, i])
        return SimpleNamespace(
            generated_ids=generated,
            generated_mask=valid,
            generated_logprobs=torch.full(generated.shape, -1.0),
            finish_reasons=("eos",) * 8,
        )

    monkeypatch.setattr(timing, "generate", fake_generate)
    ids = torch.tensor([[1, 9]])
    sample = timing.measure_policy_request(
        None,
        codec,
        {"question_id": "a", "question": "Compute", "difficulty": "easy"},
        ids,
        torch.ones_like(ids),
        GenerationConfig(max_new_tokens=2, do_sample=True, eos_token_id=eos),
        checkpoint_sha256="a" * 64,
        trial_seed=42,
        batch_size=8,
        max_draws=16,
        policy=Policy("fixed-k1", "fixed", 1, 1),
    )
    assert sample["physical_generated_tokens"] == 12
    assert sample["padded_generation_slots"] == 16 and sample["consumed_prefix_tokens"] == 1
    assert sample["batches"][0]["active_token_counts"] == [8, 4]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root, _, checkpoint, plan = test_confidence_pilot.inputs.__wrapped__(tmp_path_factory)
    run = confidence_pilot.generate_pilot(
        root / "inputs", plan["fingerprint"], checkpoint, root / "source-runs", "cpu"
    )
    bank = SampleBank(run / "artifacts/bank")
    questions = confidence_pilot.read_rows(bank.root / "questions.jsonl")
    cohort = {
        "schema_version": 1,
        "id": "online-authored-fixture",
        "domain": "authored_fixture",
        "partition": "calibration_fit",
        "question_ids": bank.manifest["question_ids"],
        "questions_fingerprint": config_digest(sorted(questions, key=lambda q: q["question_id"])),
        "pilot_plan": {"path": "inputs/plan.json", "fingerprint": plan["fingerprint"]},
    }
    cohort["fingerprint"] = config_digest(cohort)
    write_json(root / "cohort.json", cohort)
    (root / "checkpoints").mkdir()
    shutil.copyfile(checkpoint, root / "checkpoints/selected.pt")
    protocol = json.loads((ROOT / "experiments/wp10_online_protocol_v1.json").read_text())
    protocol["device"] = "cpu"
    protocol["system_matrix"].update(
        prompt_lengths=[4, 8], new_tokens=3, context_length=512, warmup=1, repeats=1
    )
    protocol["policy_workload"].update(
        question_ids=[q["question_id"] for q in questions],
        questions_fingerprint=config_digest(questions),
        trial_seeds=[42],
        warmup=1,
        repeats=2,
    )
    protocol["fingerprint"] = config_digest(
        {k: v for k, v in protocol.items() if k != "fingerprint"}
    )
    write_json(root / "protocol.json", protocol)
    cp = bank.manifest["checkpoints"][0]
    cfg = json.loads((ROOT / "configs/evaluation/wp10_online.json").read_text())
    cfg.update(
        project_root=str(root),
        protocol="protocol.json",
        protocol_fingerprint=protocol["fingerprint"],
        bank=bank.root.relative_to(root).as_posix(),
        bank_fingerprint=bank.fingerprint,
        cohort_manifest="cohort.json",
        cohort_fingerprint=cohort["fingerprint"],
        checkpoint={
            "id": cp["id"],
            "kind": cp["kind"],
            "sha256": cp["sha256"],
            "path": "checkpoints/selected.pt",
        },
    )
    cfg["artifacts"]["root"] = str(root / "online-runs")
    path = root / "online.json"
    write_json(path, cfg)
    return root, path, bank, cfg, cohort


def test_actual_cpu_cli_has_measured_timings_no_gold_fit_selection_or_replay(source, monkeypatch):
    from llm_scratch.reasoning import calibrators
    from llm_scratch.research import confidence_policies, policy_replay

    root, path, bank, _, _ = source
    original = Path.open

    def guarded(p, *args, **kwargs):
        assert "references" not in p.name and "scored" not in p.name
        return original(p, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("Profiling must not fit/select/replay")

    monkeypatch.setattr(Path, "open", guarded)
    monkeypatch.setattr(calibrators, "fit_calibrator", forbidden)
    monkeypatch.setattr(confidence_policies, "select_thresholds", forbidden)
    monkeypatch.setattr(policy_replay, "replay_one", forbidden)
    assert main(["profile-online", "--config", str(path)]) == 0
    run = next((root / "online-runs").iterdir())
    report = json.loads((run / "artifacts/online/online_results.json").read_text())
    assert report["domain"] == "authored_fixture" and report["accuracy"] is None
    assert report["policy_request_count"] == 20 and len(report["system_records"]) == 4
    assert report["activities"]["online_model_inference"]
    assert not any(v for k, v in report["activities"].items() if k != "online_model_inference")
    assert all(r["vram_bytes"] is None for r in report["policy_summaries"])
    assert all(r["decision_latency_ms"]["p50"] > 0 for r in report["policy_summaries"])
    assert all(
        r["stored_bank_match_status"] == "exact_token_ids"
        for r in report["policy_summaries"]
        if r["policy_id"] != "greedy"
    )
    rows = confidence_pilot.read_rows(run / "artifacts/online/policy_requests.jsonl")
    assert len(rows) == 20
    assert all(
        r["launched_candidates"] == 8 for r in rows if r["policy_id"] in {"fixed-k1", "fixed-k4"}
    )
    bank.assert_unchanged()
    monkeypatch.setattr(online_profiling, "_load", forbidden)
    monkeypatch.setattr(torch.nn.Module, "__call__", forbidden)
    rendered = online_profiling.render_report(
        run / "artifacts/online/online_results.json", root / "rendered"
    )
    assert len(list(rendered.glob("*.png"))) == 2
    assert (
        json.loads((rendered / "plot_source.json").read_text())["mode"]
        == "render_existing_measurements_no_inference"
    )


def test_output_bank_checkpoint_and_unknown_reference_guards(source):
    root, path, bank, cfg, _ = source
    for target in (bank.root / "oops", root / "checkpoints/oops", root / "inputs/oops"):
        with pytest.raises(ValueError, match="outside frozen"):
            online_profiling.prepare(path, target)
    bad = copy.deepcopy(cfg)
    bad["references"] = "must-never-open.jsonl"
    write_json(root / "bad-config.json", bad)
    with pytest.raises(ValueError, match="reference/gold fields"):
        online_profiling.prepare(root / "bad-config.json")


def test_reserved_partition_rejected_before_checkpoint_load(source, monkeypatch):
    root, _, _, cfg, cohort = source
    changed = copy.deepcopy(cohort)
    changed["partition"] = "evaluation"
    changed["fingerprint"] = config_digest({k: v for k, v in changed.items() if k != "fingerprint"})
    write_json(root / "reserved-cohort.json", changed)
    bad = copy.deepcopy(cfg)
    bad.update(cohort_manifest="reserved-cohort.json", cohort_fingerprint=changed["fingerprint"])
    write_json(root / "reserved.json", bad)

    def forbidden(*args, **kwargs):
        raise AssertionError("Reserved split must fail before model loading")

    monkeypatch.setattr(online_profiling, "_load", forbidden)
    with pytest.raises(ValueError, match="partition is not authorized"):
        online_profiling.run(root / "reserved.json")
