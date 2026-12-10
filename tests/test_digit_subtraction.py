"""Column arithmetic, identical-question controls, isolation and exact continuation."""

import json
from pathlib import Path

import pytest
from test_arithmetic_repair import repair_inputs as repair_inputs

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.digit_subtraction import data, runner
from llm_scratch.easy_recovery.data import pair
from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example
from llm_scratch.research.training_acceptance import _same
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def digit_inputs(request, tmp_path_factory):
    base_inputs = request.getfixturevalue("repair_inputs")
    root = tmp_path_factory.mktemp("digit-subtraction")
    codec = ByteBPETokenizer.load(base_inputs["tokenizer"])
    parent = json.loads((base_inputs["prepared_root"] / "manifest.json").read_text())
    plan = root / "diagnosis.json"
    write_json(plan, {"rows": []})
    config = root / "data.json"
    write_json(
        config,
        {
            "schema_version": 1,
            "seed": 20261204,
            "block_size": 256,
            "parent_fingerprint": parent["fingerprint"],
            "source_checkpoint_sha256": file_sha256(base_inputs["source_checkpoint"]),
            "diagnostic_plan_sha256": file_sha256(plan),
            "tokenizer_fingerprint": codec.fingerprint,
            "offset_per_cell": 1,
        },
    )
    prepared = data.prepare(
        config, base_inputs["prepared_root"], plan, base_inputs["tokenizer"], root / "data"
    )
    recipe = (
        base_inputs["config"].read_text().replace("arithmetic-repair-v1", "digit-subtraction-v1")
    )
    training = root / "digit.toml"
    training.write_text(recipe)
    return base_inputs | {
        "config": training,
        "prepared_root": prepared,
        "output_root": root / "runs",
    }


def test_all_two_digit_pairs_reconstruct_and_offsets_preserve_difference():
    for a in range(200):
        for b in range(200):
            s = data.steps(a, b)
            assert s["magnitude"] == abs(a - b)
            assert s["negative"] == (a < b)
            assert 0 <= s["units"]["digit"] <= 9
            assert 0 <= s["tens"]["digit"] <= 9
            assert data.steps(a + 100, b + 100)["magnitude"] == s["magnitude"]
    assert data.column(0, 9, 1)["digit"] == 0
    assert data.column(0, 9, 1)["borrow"] == 1
    assert data.steps(100, 1)["tens"]["borrow"] == 1


@pytest.mark.parametrize("args", [(-1, 1, 0), (10, 1, 0), (1, 2, 2), (True, 1, 0)])
def test_column_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        data.column(*args)


def test_state_spans_identify_values_not_register_indices():
    trace = data.digit_trace(116, 65)
    assert {k: trace[lo:hi] for k, (lo, hi) in runner.state_spans(trace).items()} == {
        "units_borrow": "0",
        "tens_borrow": "1",
        "units_digit": "1",
        "tens_digit": "5",
        "hundreds_digit": "0",
    }
    assert "V = 51" in trace
    assert "S = -" in data.digit_trace(65, 116)


def test_arms_share_questions_cells_and_addition_but_subtraction_targets_differ(digit_inputs):
    codec = ByteBPETokenizer.load(digit_inputs["tokenizer"])
    root = digit_inputs["prepared_root"]
    left, right = (data.Corpus(root, "train", codec, arm) for arm in ("digit", "control"))
    assert len(left) == len(right)
    for a, b in zip(left.examples, right.examples, strict=True):
        for field in ("question_id", "group", "prompt", "final_answer"):
            assert a[field] == b[field]
        if a["task"] == "digit_cell" or a.get("operator") == "+":
            assert a == b
        else:
            assert a["reasoning"] != b["reasoning"]
            assert a["supervision"] == "column" and b["supervision"] == "one_line"
    cells = [r for r in left.unique_examples if r["task"] == "digit_cell"]
    assert len(cells) == 400
    assert len({(r["left"], r["right"], r["incoming"]) for r in cells}) == 200
    assert sum(r["task"] == "digit_cell" for r in left.examples) / len(left) >= 0.25
    parts = {k: data.Corpus(root, k, codec) for k in data.PARTS}
    runner.audit_parts(parts)
    assert len(parts["offset_gate"]) == 16
    assert {r["template"] for r in parts["selection"].examples} == {"r1", "symbolic"}
    groups = [
        {r["group"] for r in c.unique_examples if r["task"] == "single"} for c in parts.values()
    ]
    assert len(set.union(*groups)) == sum(map(len, groups))
    assert not set(parts["train"].meta["legacy_confidence_groups"]) & set.union(*groups)
    for r in cells:
        assert pair(r["left"], r["right"]) not in parts["train"].meta["legacy_confidence_groups"]


def test_format_and_exact_trace_are_separate_from_numeric_correctness(digit_inputs):
    codec = ByteBPETokenizer.load(digit_inputs["tokenizer"])
    refs = data.Corpus(digit_inputs["prepared_root"], "selection", codec).examples
    for detailed, corrupt, expected in ((False, False, 1), (True, False, 1), (True, True, 0)):
        predictions = []
        for r in refs:
            trace = (
                (r["digit_reasoning"] or r["one_line_reasoning"])
                if detailed
                else r["one_line_reasoning"]
            )
            if corrupt:
                trace = "R1 = 0 - 0 = 9."
            frame = encode_sft_example(codec, r["prompt"], trace, r["final_answer"])
            prefix = len(encode_reasoning_prompt(codec, r["prompt"]))
            predictions.append(
                {
                    "question_id": r["question_id"],
                    "generated_ids": frame["input_ids"][prefix:],
                    "finish_reason": "eos",
                }
            )
        _, summary = runner.score(predictions, refs, codec)
        assert summary["macro_final"] == 1
        assert summary["macro_verified"] == expected
    # A naked correct numeral is not a valid native reasoning/final frame.
    invalid = [
        {
            "question_id": r["question_id"],
            "generated_ids": codec.encode(r["final_answer"]),
            "finish_reason": "length",
        }
        for r in refs
    ]
    assert runner.score(invalid, refs, codec)[1]["macro_final"] == 0


def test_resume_is_exact_and_no_gate_before_fixed_budget(digit_inputs):
    import torch

    full = runner.run(**digit_inputs)
    stopped = runner.run(**digit_inputs, stop_after=2)
    report = json.loads((stopped / "artifacts/digit_repair_report.json").read_text())
    assert report["status"] == "controlled_stop" and not report["gate_evaluated"]
    assert not (stopped / "artifacts/gate_report.json").exists()
    resumed = runner.run(**digit_inputs, resume=stopped / "checkpoints/latest.pt")
    assert _same(
        torch.load(full / "checkpoints/latest.pt", weights_only=True),
        torch.load(resumed / "checkpoints/latest.pt", weights_only=True),
    )
    gate = json.loads((resumed / "artifacts/gate_report.json").read_text())
    assert not gate["gate_selects_checkpoint"]
    assert gate["fresh_offset"]["selected"]["paired"]["base_pairs"] == 4
    generated = json.loads((resumed / "artifacts/generated_selection.json").read_text())
    assert [r["step"] for r in generated] == [0, 2, 4]
    assert all("column_state_diagnostics" in r for r in generated)
    report = json.loads((resumed / "artifacts/digit_repair_report.json").read_text())
    assert report["best"]["step"] == 0  # all four-token outputs fail, earliest tie
    with pytest.raises(ValueError):
        runner.run(**digit_inputs, arm="control", resume=stopped / "checkpoints/latest.pt")
    control = runner.run(**digit_inputs, arm="control", stop_after=2)
    assert (control / "artifacts/digit_repair_report.json").exists()


def test_bundle_roundtrip_tamper_and_unsafe_paths(digit_inputs, tmp_path):
    import zipfile

    from llm_scratch.digit_subtraction import bundle

    wheel = tmp_path / "grast-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for p in sorted((ROOT / "src/llm_scratch").rglob("*.py")):
            z.write(p, p.relative_to(ROOT / "src").as_posix())
    archive = tmp_path / "kit.zip"
    result = bundle.create(
        digit_inputs["prepared_root"],
        digit_inputs["tokenizer"],
        digit_inputs["config"],
        wheel,
        digit_inputs["source_checkpoint"],
        archive,
        "a" * 40,
    )
    extracted = bundle.extract(archive, tmp_path / "kit", result["sha256"])
    assert (extracted / "source_model.pt").read_bytes() == digit_inputs[
        "source_checkpoint"
    ].read_bytes()
    with (extracted / "data/digit_cells.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify(extracted)
    with pytest.raises(ValueError, match="SHA256"):
        bundle.extract(archive, tmp_path / "wrong", "0" * 64)
    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as z:
        z.writestr("../escaped.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        bundle.extract(unsafe, tmp_path / "unsafe", file_sha256(unsafe))
    assert not (tmp_path / "escaped.txt").exists()
