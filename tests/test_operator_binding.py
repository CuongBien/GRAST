"""Role invariance, independent interpretation scoring and exact complete-state continuation."""

import importlib.util
import json
from pathlib import Path

import pytest
from test_arithmetic_repair import repair_inputs as repair_inputs
from test_balanced_arithmetic import balanced_inputs as balanced_inputs
from test_digit_subtraction import digit_inputs as digit_inputs

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.operator_binding import data, runner
from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example
from llm_scratch.research.training_acceptance import _same
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def binding_inputs(request, tmp_path_factory):
    balanced = request.getfixturevalue("balanced_inputs")
    root = tmp_path_factory.mktemp("binding")
    codec = ByteBPETokenizer.load(balanced["tokenizer"])
    pm = json.loads((balanced["prepared_root"] / "manifest.json").read_text())
    cfg = {
        "schema_version": 1,
        "seed": 20261208,
        "block_size": 512,
        "parent_fingerprint": pm["fingerprint"],
        "source_checkpoint_sha256": file_sha256(balanced["source_checkpoint"]),
        "tokenizer_fingerprint": codec.fingerprint,
        "selection_facts": 2,
        "gate_facts": 2,
        "offset_per_cell": 1,
    }
    write_json(root / "data.json", cfg)
    prepared = data.prepare(
        root / "data.json",
        balanced["prepared_root"],
        balanced["tokenizer"],
        root / "data",
    )
    recipe = (
        Path(balanced["config"])
        .read_text()
        .replace("balanced-arithmetic-v1", "operator-binding-v1")
    )
    training = root / "binding.toml"
    training.write_text(recipe)
    return {
        **balanced,
        "config": training,
        "prepared_root": prepared,
        "output_root": root / "runs",
    }


def test_role_preserving_fields_match_frozen_diagnostic():
    spec = importlib.util.spec_from_file_location(
        "binding_diagnostic", ROOT / "scripts/diagnose_prompt_binding.py"
    )
    diagnostic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diagnostic)
    for op in ("+", "-"):
        for form in data.TRAIN_FORMS:
            assert data.prompt(71, 81, op, form) == diagnostic.render(71, 81, op, form)
    assert data.interpretation(71, 81, "-") == "Op = -; A = 71; B = 81."


def test_fresh_isolation_train_pairs_masking_and_balance(binding_inputs):
    codec = ByteBPETokenizer.load(binding_inputs["tokenizer"])
    parts = {k: data.Corpus(binding_inputs["prepared_root"], k, codec) for k in data.PARTS}
    runner.audit_parts(parts)
    train = parts["train"]
    assert all(0.4 <= v <= 0.6 for v in train.meta["operator_target_token_share"].values())
    assert len({r["question_id"] for r in train.unique_examples}) == len(train.unique_examples)
    index = {
        (tuple(r["operands"]), r["operator"], r["template"]): r
        for r in train.unique_examples
        if r["task"] == "single"
    }
    for (operands, op, form), r in index.items():
        a, b = operands
        assert ((b, a), op, form) in index
        assert (operands, "-" if op == "+" else "+", form) in index
        if form.endswith("_lr"):
            other = index[(operands, op, form[:-2] + "rl")]
            assert (
                r["reasoning"] == other["reasoning"] and r["final_answer"] == other["final_answer"]
            )
        prefix = encode_reasoning_prompt(codec, r["prompt"])
        assert r["input_ids"][: len(prefix)] == prefix
        assert r["labels"][: len(prefix)] == [-100] * len(prefix)
        assert r["labels"][len(prefix)] != -100
    assert not set(data.HELDOUT_FORMS) & {r["template"] for r in train.examples}
    for k in ("selection", "gate", "offset_gate"):
        assert not {r["group"] for r in parts[k].examples} & set(
            train.meta["fresh_excluded_groups"]
        )
    with pytest.raises(ValueError, match="held-out"):
        data.whole(71, 81, "-", "train", "heldout_roles_lr", codec)


@pytest.mark.parametrize(
    "mode,expected_present,expected_interpretation,expected_verified",
    [
        ("old_column", False, False, True),
        ("old_one_line", False, False, True),
        ("new", True, True, True),
        ("wrong_interpretation", True, False, True),
        ("wrong_math", True, True, False),
    ],
)
def test_answer_and_interpretation_are_scored_independently(
    binding_inputs, mode, expected_present, expected_interpretation, expected_verified
):
    codec = ByteBPETokenizer.load(binding_inputs["tokenizer"])
    refs = data.Corpus(binding_inputs["prepared_root"], "selection", codec).examples
    predictions = []
    for r in refs:
        trace = {
            "old_column": r["digit_reasoning"],
            "old_one_line": r["one_line_reasoning"],
            "new": r["reasoning"],
            "wrong_interpretation": "Op = +; A = 999; B = 998.\n" + r["digit_reasoning"],
            "wrong_math": data.interpretation(*r["operands"], r["operator"]) + "\nR1 = 1 + 1 = 9.",
        }[mode]
        f = encode_sft_example(codec, r["prompt"], trace, r["final_answer"])
        prefix = len(encode_reasoning_prompt(codec, r["prompt"]))
        predictions.append(
            {
                "question_id": r["question_id"],
                "generated_ids": f["input_ids"][prefix:],
                "finish_reason": "eos",
            }
        )
    rows, summary = runner.score(predictions, refs, codec)
    assert summary["accuracy"] == 1
    assert all(r["interpretation_present"] == expected_present for r in rows)
    assert all(r["interpretation_correct"] == expected_interpretation for r in rows)
    assert all(r["verified"] == expected_verified for r in rows)
    assert all(r["joint_verified"] == (expected_interpretation and expected_verified) for r in rows)


def test_complete_resume_and_budget_only_gate(binding_inputs):
    import torch

    full = runner.run(**binding_inputs)
    stopped = runner.run(**binding_inputs, stop_after=2)
    assert not json.loads((stopped / "artifacts/binding_report.json").read_text())["gate_evaluated"]
    resumed = runner.run(**binding_inputs, resume=stopped / "checkpoints/latest.pt")
    a, b = (torch.load(p / "checkpoints/latest.pt", weights_only=True) for p in (full, resumed))
    assert _same(a, b)
    report = json.loads((resumed / "artifacts/binding_report.json").read_text())
    assert report["step"] == 4 and report["gate_evaluated"]
    gate = report["gate"]
    assert not gate["gate_selects_checkpoint"]
    assert gate["results"]["selected"]["questions"] == 432
    assert gate["fresh_offset"]["selected"]["summary"]["questions"] == 32
    history = json.loads((resumed / "artifacts/history.json").read_text())
    assert all(
        sum(r["target_tokens_by_operator"].values()) == r["loss_tokens"] for r in history["train"]
    )
    with pytest.raises(ValueError):
        runner.run(**binding_inputs, arm="balanced", resume=stopped / "checkpoints/latest.pt")


def test_bundle_payload_checks(binding_inputs, tmp_path):
    import zipfile

    from llm_scratch.operator_binding import bundle

    wheel = tmp_path / "grast-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for p in sorted((ROOT / "src/llm_scratch").rglob("*.py")):
            z.write(p, p.relative_to(ROOT / "src").as_posix())
    archive = tmp_path / "kit.zip"
    receipt = bundle.create(
        binding_inputs["prepared_root"],
        binding_inputs["tokenizer"],
        binding_inputs["config"],
        wheel,
        binding_inputs["source_checkpoint"],
        archive,
        "a" * 40,
    )
    extracted = bundle.extract(archive, tmp_path / "kit", receipt["sha256"])
    with (extracted / "data/train.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify(extracted)
    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as z:
        z.writestr("../escaped.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        bundle.extract(unsafe, tmp_path / "unsafe", file_sha256(unsafe))
