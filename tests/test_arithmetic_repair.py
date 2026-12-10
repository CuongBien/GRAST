"""Behavioral checks for fact isolation, new task forms and exact full-state continuation."""

import json
from pathlib import Path

import pytest

from llm_scratch.arithmetic_repair import data, runner
from llm_scratch.curriculum.evaluation import export_selected, snapshot, weights_digest
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.easy_recovery.data import pair
from llm_scratch.model.config import ModelConfig
from llm_scratch.model.transformer import CausalLM
from llm_scratch.research.training_acceptance import _same
from llm_scratch.utils.config import canonical_json
from llm_scratch.utils.io import write_json
from llm_scratch.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def repair_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("arithmetic-repair")
    seed_everything(42, deterministic=True, num_threads=1)
    codec = ByteBPETokenizer(vocab_size=264)
    tokenizer = root / "tokenizer"
    codec.save(tokenizer)
    model = CausalLM(
        ModelConfig(
            vocab_size=264,
            context_length=256,
            hidden_size=16,
            num_layers=1,
            num_heads=4,
            ffn_hidden_size=32,
            dropout=0.1,
        ),
        tokenizer_fingerprint=codec.fingerprint,
    )
    weights = snapshot(model)
    checkpoint = root / "source.pt"
    export_selected(checkpoint, weights, {"step": 0, "weights_sha256": weights_digest(weights)}, {})
    protected = root / "index.jsonl"
    protected.write_text(
        canonical_json(
            {
                "question_id": "fixture",
                "partition": "evaluation",
                "difficulty": "fixture",
                "semantic_id": "fixture",
                "fact_groups": [pair(19, 100)],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    prior = root / "prior.jsonl"
    prior.write_text(canonical_json({"operands": [7, 8]}) + "\n", encoding="utf-8")
    plan = root / "diagnosis.json"
    write_json(plan, {"rows": [{"a": 2, "b": 2}]})
    cfg = {
        "schema_version": 1,
        "seed": 20261202,
        "facts_per_regime": {"train": 2, "selection": 2, "gate": 2},
        "block_size": 256,
        "tokenizer_fingerprint": codec.fingerprint,
        "source_checkpoint_sha256": file_sha256(checkpoint),
        "protected_index_sha256": file_sha256(protected),
        "prior_train_sha256": file_sha256(prior),
        "diagnostic_plan_sha256": file_sha256(plan),
    }
    config = root / "data.json"
    write_json(config, cfg)
    prepared = data.prepare(config, tokenizer, protected, prior, plan, root / "data")
    recipe = (ROOT / "configs/training/arithmetic_repair.toml").read_text(encoding="utf-8")
    for old, new in {
        "vocab_size = 8192": "vocab_size = 264",
        "context_length = 1024": "context_length = 256",
        "hidden_size = 512": "hidden_size = 16",
        "num_layers = 10": "num_layers = 1",
        "num_heads = 8": "num_heads = 4",
        "ffn_hidden_size = 2048": "ffn_hidden_size = 32",
        "dropout = 0.0": "dropout = 0.1",
        "max_steps = 2000": "max_steps = 4",
        "warmup_steps = 100": "warmup_steps = 0",
        'precision = "float16"': 'precision = "float32"',
        "block_size = 128": "block_size = 256",
        "batch_size = 8": "batch_size = 16",
        "gradient_accumulation_steps = 4": "gradient_accumulation_steps = 1",
        "validate_every = 200": "validate_every = 2",
        "checkpoint_every = 200": "checkpoint_every = 2",
        "milestones = [1000, 2000]": "milestones = [2, 4]",
        "max_new_tokens = 64": "max_new_tokens = 4",
        "6b24c29a7be8b4700bbd92b6e1d87e88e64e670fe2378437b18dc97abd8d4a97": file_sha256(checkpoint),
    }.items():
        recipe = recipe.replace(old, new)
    training = root / "repair.toml"
    training.write_text(recipe, encoding="utf-8")
    return {
        "config": training,
        "prepared_root": prepared,
        "tokenizer": tokenizer,
        "source_checkpoint": checkpoint,
        "output_root": root / "runs",
    }


def test_all_ranges_and_templates_with_fact_group_isolation(repair_inputs):
    codec = ByteBPETokenizer.load(repair_inputs["tokenizer"])
    parts = {
        k: data.Corpus(repair_inputs["prepared_root"], k, codec)
        for k in ("train", "selection", "gate")
    }
    runner.audit_parts(parts)
    for name, corpus in parts.items():
        assert {r["regime"] for r in corpus.examples} == set(data.REGIMES)
        assert pair(19, 100) not in {r["group"] for r in corpus.examples}
        assert pair(2, 2) not in {r["group"] for r in corpus.examples}
        assert {r["template"] for r in corpus.examples} == set(
            data.TEMPLATES if name == "gate" else data.TEMPLATES[:-1]
        )
        for regime in data.REGIMES:
            rows = [r for r in corpus.examples if r["regime"] == regime]
            if regime.endswith("sub"):
                assert sum(r["negative_result"] for r in rows) == len(rows) // 2


def test_control_changes_only_training_distribution(repair_inputs):
    codec = ByteBPETokenizer.load(repair_inputs["tokenizer"])
    root = repair_inputs["prepared_root"]
    control, repair = (
        data.Corpus(root, "train", codec, "control"),
        data.Corpus(root, "train", codec),
    )
    assert len(control) * 3 == len(repair)
    assert {r["regime"] for r in control.examples} == data.CONTROL
    for part in ("selection", "gate"):
        assert (
            data.Corpus(root, part, codec, "control").examples
            == data.Corpus(root, part, codec).examples
        )


def test_swap_operator_and_wording_cannot_move_a_fact_between_splits():
    for a, b in ((3, 97), (105, 19), (44, 55)):
        assert pair(a, b) == pair(b, a)
        assert data.partition(pair(a, b), 42) == data.partition(pair(b, a), 42)


def test_regime_and_invalid_operator_cannot_be_mislabeled():
    codec = ByteBPETokenizer(vocab_size=264)
    with pytest.raises(ValueError, match="regime"):
        data.make_row(17, 110, "+", "small-small-add", "train", "r1", codec)
    with pytest.raises(ValueError, match="operator"):
        data.regime_for(17, 110, "*")


def test_reserved_wording_is_rejected_even_after_payload_rehash(repair_inputs, tmp_path):
    import shutil

    root = tmp_path / "tampered"
    shutil.copytree(repair_inputs["prepared_root"], root)
    codec = ByteBPETokenizer.load(repair_inputs["tokenizer"])
    rows = data.read_rows(root / "selection.jsonl")
    r = rows[0]
    wrong = data.make_row(
        *r["operands"], r["operator"], r["regime"], "validation", "unseen_wording", codec
    ) | {"partition": "selection"}
    rows[0] = wrong
    (root / "selection.jsonl").write_text(
        "".join(canonical_json(r) + "\n" for r in rows), encoding="utf-8"
    )
    meta = json.loads((root / "manifest.json").read_text())
    meta["splits"]["selection"]["sha256"] = file_sha256(root / "selection.jsonl")
    from llm_scratch.utils.config import config_digest

    meta["fingerprint"] = config_digest({k: v for k, v in meta.items() if k != "fingerprint"})
    write_json(root / "manifest.json", meta)
    with pytest.raises(ValueError, match="template mismatch"):
        data.Corpus(root, "selection", codec)


def test_checkpoint_resume_matches_continuous_and_gate_waits_for_budget(repair_inputs):
    import torch

    full = runner.run(**repair_inputs)
    stopped = runner.run(**repair_inputs, stop_after=2)
    stopped_report = json.loads((stopped / "artifacts/repair_report.json").read_text())
    assert stopped_report["status"] == "controlled_stop"
    assert not stopped_report["gate_evaluated"]
    assert not (stopped / "artifacts/gate_report.json").exists()
    resumed = runner.run(**repair_inputs, resume=stopped / "checkpoints/latest.pt")
    a = torch.load(full / "checkpoints/latest.pt", weights_only=True)
    b = torch.load(resumed / "checkpoints/latest.pt", weights_only=True)
    assert _same(a, b)
    report = json.loads((resumed / "artifacts/repair_report.json").read_text())
    assert report["status"] == "completed" and report["gate_evaluated"]
    generated = json.loads((resumed / "artifacts/generated_selection.json").read_text())
    assert [r["step"] for r in generated] == [0, 2, 4]
    assert all("numeric_diagnostics" in r for r in generated)
    assert (resumed / "artifacts/numeric_losses.csv").read_text().count("\n") == 4
    assert report["best"]["step"] == 0  # all four-token outputs fail: earliest tie wins
    with pytest.raises(ValueError):
        runner.run(**repair_inputs, arm="control", resume=stopped / "checkpoints/latest.pt")


def test_correct_final_with_wrong_trace_cannot_select_verified_checkpoint(repair_inputs):
    codec = ByteBPETokenizer.load(repair_inputs["tokenizer"])
    rows = data.Corpus(repair_inputs["prepared_root"], "selection", codec).examples
    from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example

    predictions = []
    for r in rows:
        example = encode_sft_example(codec, r["prompt"], "R1 = 1 + 1 = 9.", r["final_answer"])
        prefix = len(encode_reasoning_prompt(codec, r["prompt"]))
        predictions.append(
            {
                "question_id": r["question_id"],
                "generated_ids": example["input_ids"][prefix:],
                "finish_reason": "eos",
            }
        )
    _, summary = runner.score(predictions, rows, codec)
    assert summary["macro_final"] == 1 and summary["macro_verified"] == 0
    assert runner.rank(summary)[0] == 0


def test_local_bundle_roundtrip_and_corruption_rejection(repair_inputs, tmp_path):
    import zipfile

    from llm_scratch.arithmetic_repair import bundle

    wheel = tmp_path / "grast-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for p in sorted((ROOT / "src/llm_scratch").rglob("*.py")):
            z.write(p, p.relative_to(ROOT / "src").as_posix())
    archive = tmp_path / "kit.zip"
    receipt = bundle.create(
        repair_inputs["prepared_root"],
        repair_inputs["tokenizer"],
        repair_inputs["config"],
        wheel,
        repair_inputs["source_checkpoint"],
        archive,
        "a" * 40,
    )
    extracted = bundle.extract(archive, tmp_path / "kit", receipt["sha256"])
    assert (extracted / "source_model.pt").read_bytes() == repair_inputs[
        "source_checkpoint"
    ].read_bytes()
    with (extracted / "data/train.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify(extracted)
    with pytest.raises(ValueError, match="SHA256"):
        bundle.extract(archive, tmp_path / "wrong", "0" * 64)


def test_bundle_rejects_unexpected_or_traversal_entries(tmp_path):
    import zipfile

    from llm_scratch.arithmetic_repair import bundle

    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escaped.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        bundle.extract(archive, tmp_path / "target", file_sha256(archive))
    assert not (tmp_path / "escaped.txt").exists()
