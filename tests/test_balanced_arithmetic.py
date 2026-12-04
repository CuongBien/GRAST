"""Addition carry correctness, fresh fact isolation and exact complete-state continuation."""

import json
from pathlib import Path

import pytest
from test_arithmetic_repair import repair_inputs as repair_inputs
from test_digit_subtraction import digit_inputs as digit_inputs

from llm_scratch.balanced_arithmetic import data, runner
from llm_scratch.curriculum.evaluation import export_selected, snapshot, weights_digest
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.model.config import ModelConfig
from llm_scratch.model.transformer import CausalLM
from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example
from llm_scratch.research.training_acceptance import _same
from llm_scratch.utils.io import write_json
from llm_scratch.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def balanced_inputs(request, tmp_path_factory):
    parent = request.getfixturevalue("repair_inputs")
    history = request.getfixturevalue("digit_inputs")
    root = tmp_path_factory.mktemp("balanced")
    codec = ByteBPETokenizer.load(parent["tokenizer"])
    seed_everything(42, deterministic=True, num_threads=1)
    model = CausalLM(
        ModelConfig(
            vocab_size=264,
            context_length=512,
            hidden_size=16,
            num_layers=1,
            num_heads=4,
            ffn_hidden_size=32,
            dropout=0.1,
        ),
        tokenizer_fingerprint=codec.fingerprint,
    )
    weights = snapshot(model)
    source = root / "source.pt"
    export_selected(source, weights, {"step": 0, "weights_sha256": weights_digest(weights)}, {})
    pm = json.loads((parent["prepared_root"] / "manifest.json").read_text())
    hm = json.loads((history["prepared_root"] / "manifest.json").read_text())
    cfg = {
        "schema_version": 1,
        "seed": 20261205,
        "block_size": 512,
        "parent_fingerprint": pm["fingerprint"],
        "history_fingerprint": hm["fingerprint"],
        "source_checkpoint_sha256": file_sha256(source),
        "tokenizer_fingerprint": codec.fingerprint,
        "selection_facts": 2,
        "gate_facts": 2,
        "offset_per_cell": 1,
    }
    write_json(root / "data.json", cfg)
    prepared = data.prepare(
        root / "data.json",
        parent["prepared_root"],
        history["prepared_root"],
        parent["tokenizer"],
        root / "data",
    )
    recipe = (ROOT / "configs/training/balanced_arithmetic.toml").read_text()
    for old, new in {
        "vocab_size = 8192": "vocab_size = 264",
        "context_length = 1024": "context_length = 512",
        "hidden_size = 512": "hidden_size = 16",
        "num_layers = 10": "num_layers = 1",
        "num_heads = 8": "num_heads = 4",
        "ffn_hidden_size = 2048": "ffn_hidden_size = 32",
        "dropout = 0.0": "dropout = 0.1",
        "max_steps = 2000": "max_steps = 4",
        "warmup_steps = 100": "warmup_steps = 0",
        'precision = "float16"': 'precision = "float32"',
        "block_size = 256": "block_size = 512",
        "batch_size = 8": "batch_size = 16",
        "gradient_accumulation_steps = 4": "gradient_accumulation_steps = 1",
        "validate_every = 400": "validate_every = 2",
        "checkpoint_every = 200": "checkpoint_every = 2",
        "milestones = [1000, 2000]": "milestones = [2, 4]",
        "max_new_tokens = 256": "max_new_tokens = 4",
        "cce2f17510b7712c24f69d75769c5849d91bd0c75fcb15b0eecc9dfe451d9e47": file_sha256(source),
    }.items():
        recipe = recipe.replace(old, new)
    training = root / "balanced.toml"
    training.write_text(recipe)
    return {
        "config": training,
        "prepared_root": prepared,
        "tokenizer": parent["tokenizer"],
        "source_checkpoint": source,
        "output_root": root / "runs",
    }


def test_exhaustive_addition_carries_and_recomposition():
    for a in range(200):
        for b in range(200):
            u = data.addition_step(a % 10, b % 10, 0)
            t = data.addition_step(a // 10 % 10, b // 10 % 10, u["carry"])
            h = a // 100 + b // 100 + t["carry"]
            assert h * 100 + t["digit"] * 10 + u["digit"] == a + b
    assert "V = 398" in data.addition_trace(199, 199)
    assert data.addition_step(9, 9, 1) == {"total": 19, "carry": 1, "digit": 9}
    for args in ((True, 1, 0), (10, 1, 0), (1, 2, 2)):
        with pytest.raises(ValueError):
            data.addition_step(*args)


def test_fresh_groups_forms_and_token_balance(balanced_inputs):
    codec = ByteBPETokenizer.load(balanced_inputs["tokenizer"])
    parts = {k: data.Corpus(balanced_inputs["prepared_root"], k, codec) for k in data.PARTS}
    runner.audit_parts(parts)
    assert len([r for r in parts["train"].unique_examples if r["task"] == "digit_cell"]) == 800
    for c in parts.values():
        assert {r["operator"] for r in c.examples} == {"+", "-"}
    assert {r["template"] for r in parts["selection"].examples} == set(data.SELECTION_FORMS)
    assert {r["template"] for r in parts["gate"].examples} == set(data.GATE_FORMS)
    assert not any(r["template"].startswith("heldout_") for r in parts["train"].examples)
    assert all(0.4 <= v <= 0.6 for v in parts["train"].meta["operator_target_token_share"].values())
    for c in (parts["selection"], parts["gate"], parts["offset_gate"]):
        assert not {r["group"] for r in c.examples} & set(c.meta["fresh_excluded_groups"])
    with pytest.raises(ValueError, match="held-out"):
        data.whole(19, 23, "+", "train", "heldout_pair", codec)


def test_balance_rank_protects_the_weakest_group():
    assert runner.rank(
        {"balanced_min_final": 0.5, "macro_final": 0.6, "macro_verified": 0.6}
    ) > runner.rank({"balanced_min_final": 0.25, "macro_final": 0.9, "macro_verified": 0.9})


def test_correct_final_with_wrong_column_trace_is_not_verified(balanced_inputs):
    codec = ByteBPETokenizer.load(balanced_inputs["tokenizer"])
    refs = data.Corpus(balanced_inputs["prepared_root"], "selection", codec).examples
    predictions = []
    for r in refs:
        f = encode_sft_example(codec, r["prompt"], "R1 = 1 + 1 = 9.", r["final_answer"])
        prefix = len(encode_reasoning_prompt(codec, r["prompt"]))
        predictions.append(
            {
                "question_id": r["question_id"],
                "generated_ids": f["input_ids"][prefix:],
                "finish_reason": "eos",
            }
        )
    _, s = runner.score(predictions, refs, codec)
    assert s["macro_final"] == 1 and s["macro_verified"] == 0


def test_full_resume_exact_and_fresh_gates_wait_for_budget(balanced_inputs):
    import torch

    full = runner.run(**balanced_inputs)
    stopped = runner.run(**balanced_inputs, stop_after=2)
    report = json.loads((stopped / "artifacts/balanced_report.json").read_text())
    assert not report["gate_evaluated"] and not (stopped / "artifacts/gate_report.json").exists()
    resumed = runner.run(**balanced_inputs, resume=stopped / "checkpoints/latest.pt")
    a, b = (torch.load(p / "checkpoints/latest.pt", weights_only=True) for p in (full, resumed))
    assert _same(a, b)
    h = json.loads((resumed / "artifacts/history.json").read_text())
    assert all(sum(r["target_tokens_by_operator"].values()) == r["loss_tokens"] for r in h["train"])
    gate = json.loads((resumed / "artifacts/gate_report.json").read_text())
    assert not gate["gate_selects_checkpoint"]
    assert gate["results"]["selected"]["questions"] == 96
    assert gate["fresh_offset"]["selected"]["summary"]["questions"] == 32
    assert json.loads((resumed / "artifacts/balanced_report.json").read_text())["best"]["step"] == 0
    with pytest.raises(ValueError):
        runner.run(**balanced_inputs, arm="digit", resume=stopped / "checkpoints/latest.pt")


def test_bundle_checksums_and_unsafe_archive(balanced_inputs, tmp_path):
    import zipfile

    from llm_scratch.balanced_arithmetic import bundle

    wheel = tmp_path / "grast-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for p in sorted((ROOT / "src/llm_scratch").rglob("*.py")):
            z.write(p, p.relative_to(ROOT / "src").as_posix())
    archive = tmp_path / "kit.zip"
    r = bundle.create(
        balanced_inputs["prepared_root"],
        balanced_inputs["tokenizer"],
        balanced_inputs["config"],
        wheel,
        balanced_inputs["source_checkpoint"],
        archive,
        "a" * 40,
    )
    extracted = bundle.extract(archive, tmp_path / "kit", r["sha256"])
    with (extracted / "data/train.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify(extracted)
    wrong = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(wrong, "w") as z:
        z.writestr("../escaped.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        bundle.extract(wrong, tmp_path / "unsafe", file_sha256(wrong))
