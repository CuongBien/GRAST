"""Check decimal targets independently, reuse boundaries, fair scoring and full resume."""

import json
import re
from pathlib import Path

import pytest
from test_arithmetic_repair import repair_inputs as repair_inputs
from test_balanced_arithmetic import balanced_inputs as balanced_inputs
from test_digit_subtraction import digit_inputs as digit_inputs
from test_operator_binding import binding_inputs as binding_inputs

from llm_scratch.context_arithmetic import data, runner
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example
from llm_scratch.research.training_acceptance import _same
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def context_inputs(request, tmp_path_factory):
    parent = request.getfixturevalue("binding_inputs")
    base = request.getfixturevalue("balanced_inputs")
    root = tmp_path_factory.mktemp("context")
    pm = json.loads((parent["prepared_root"] / "manifest.json").read_text())
    bm = json.loads((base["prepared_root"] / "manifest.json").read_text())
    cfg = {
        "schema_version": 1,
        "seed": 20261210,
        "block_size": 512,
        "parent_fingerprint": pm["fingerprint"],
        "base_fingerprint": bm["fingerprint"],
        "source_checkpoint_sha256": pm["config"]["source_checkpoint_sha256"],
        "tokenizer_fingerprint": pm["tokenizer_fingerprint"],
        "stress_features": [
            k
            for k in data.FEATURES
            if any(
                k in data.features(*r["operands"], op)
                for r in data.read_rows(base["prepared_root"] / "train.jsonl")
                for op in ("+", "-")
                if r["template"] == "r1"
            )
        ],
    }
    write_json(root / "data.json", cfg)
    prepared = data.prepare(
        root / "data.json",
        parent["prepared_root"],
        base["prepared_root"],
        parent["tokenizer"],
        root / "data",
    )
    recipe = parent["config"].read_text().replace("operator-binding-v1", "context-arithmetic-v1")
    (root / "context.toml").write_text(recipe)
    return {
        **parent,
        "config": root / "context.toml",
        "prepared_root": prepared,
        "output_root": root / "runs",
    }


def test_exhaustive_target_column_math_and_state_order():
    for a in range(1, 200):
        for b in range(1, 200):
            for op in ("+", "-"):
                text = data.bridge_body(a, b, op)
                assert text.endswith(f"R1 = {a} {op} {b} = {a + b if op == '+' else a - b}.")
                if op == "+":
                    for column in ("U", "T"):
                        m = re.search(
                            rf"{column} = (\d+) \+ (\d+) \+ (\d+) = (\d+); "
                            r"C[12] = (\d); D[12] = (\d)\.",
                            text,
                        )
                        x, y, c, total, carry, digit = map(int, m.groups())
                        assert x + y + c == total and carry == total // 10 and digit == total % 10
                else:
                    for column in ("U", "T"):
                        m = re.search(
                            rf"{column}0 = (\d+) - (\d+) - (\d) = (-?\d+); B[12] = (\d); "
                            rf"{column} = (-?\d+) \+ (\d+) = (\d)\.",
                            text,
                        )
                        x, y, c, raw, borrow, repeated, adjust, digit = map(int, m.groups())
                        assert raw == repeated == x - y - c and borrow == int(raw < 0)
                        assert adjust == 10 * borrow and digit == raw + adjust
                    relation = "<" if a < b else ">" if a > b else "="
                    assert f"Order = A {relation} B." in text
                m = re.search(r"Digits = (\d) (\d) (\d); V = (\d+)\.", text)
                h, t, u, value = map(int, m.groups())
                assert 100 * h + 10 * t + u == value == (a + b if op == "+" else abs(a - b))
    for args in ((0, 2, "+"), (200, 2, "-"), (True, 2, "+")):
        with pytest.raises(ValueError):
            data.bridge_body(*args)


def test_role_forms_keep_paired_fields_and_casing():
    for seed in (1, 2, 20261210):
        forms = data.forms_for_pair(71, 81, seed)
        assert len(forms) == len(set(forms)) == 12 and forms == data.forms_for_pair(81, 71, seed)
        for form in forms:
            if form.endswith("_lr"):
                assert form[:-2] + "rl" in forms
    for order in ("lr", "rl"):
        assert data.prompt(71, 81, "-", f"lower_fields_noun_first_{order}") == data.prompt(
            71, 81, "-", f"fields_noun_first_{order}"
        ).replace("Left operand", "left operand")
        known = data.prompt(71, 81, "-", f"sentence_operand_lower_{order}")
        assert (known.index("71") < known.index("81")) == (order == "lr")


def test_declared_stress_category_cannot_be_silently_dropped():
    codec = ByteBPETokenizer()
    row = data.whole(71, 81, "+", "train", "r1", codec)
    atom = data.cell(1, 2, 0, "+", "column", codec)
    with pytest.raises(ValueError, match="Missing contextual stress"):
        data.virtual_rows([row], [atom], 42, ("incoming_tens_borrow",))


def test_reused_groups_isolation_masks_and_schedule(context_inputs, request):
    from llm_scratch.operator_binding.data import Corpus as Parent

    parent = request.getfixturevalue("binding_inputs")
    codec = ByteBPETokenizer.load(context_inputs["tokenizer"])
    parts = {p: data.Corpus(context_inputs["prepared_root"], p, codec) for p in data.PARTS}
    runner.audit_parts(parts)
    for part in ("selection", "gate", "offset_gate"):
        old = Parent(parent["prepared_root"], part, codec)
        assert {r["group"] for r in old.examples} == {r["group"] for r in parts[part].examples}
    train = parts["train"]
    m = train.meta
    assert all(0.49 <= v <= 0.51 for v in m["curriculum"]["operator_target_token_share"].values())
    assert set(m["curriculum"]["stress_unique_groups"]) == set(m["config"]["stress_features"])
    assert not set(m["train_allowed_groups"]) & {
        r["group"] for p in ("selection", "gate", "offset_gate") for r in parts[p].examples
    }
    for row in train.unique_examples:
        prefix = encode_reasoning_prompt(codec, row["prompt"])
        assert row["input_ids"][: len(prefix)] == prefix and row["labels"][: len(prefix)] == [
            -100
        ] * len(prefix)
    assert "reused" in m["evaluation_scope"].lower()
    assert len(train) == sum(m["curriculum"]["slot_counts"].values())


@pytest.mark.parametrize("style", ["one_line", "old_column", "new_column", "wrong_decomposition"])
def test_primary_and_canonical_scores_accept_source_style(context_inputs, style):
    codec = ByteBPETokenizer.load(context_inputs["tokenizer"])
    refs = data.Corpus(context_inputs["prepared_root"], "selection", codec).examples
    ps = []
    for r in refs:
        trace = (
            r["one_line_reasoning"]
            if style == "one_line"
            else r["digit_reasoning"]
            if style == "old_column"
            else r["reasoning"]
        )
        if style == "wrong_decomposition":
            trace = trace.replace("A digits =", "A digits = 9", 1)
        f = encode_sft_example(codec, r["prompt"], trace, r["final_answer"])
        prefix = encode_reasoning_prompt(codec, r["prompt"])
        ps.append(
            {
                "question_id": r["question_id"],
                "generated_ids": f["input_ids"][len(prefix) :],
                "finish_reason": "eos",
            }
        )
    scored, summary = runner.score(ps, refs, codec)
    assert summary["accuracy"] == 1
    assert all(p["verified"] == (style != "wrong_decomposition") for p in scored)
    if style in ("one_line", "old_column"):
        assert all(p["legacy_trace_correct"] for p in scored)
    if style == "new_column":
        assert all(p["bridge_trace_correct"] for p in scored)


def test_full_resume_curriculum_history_and_budget_only_gates(context_inputs):
    import torch

    full = runner.run(**context_inputs)
    stopped = runner.run(**context_inputs, stop_after=2)
    assert not json.loads((stopped / "artifacts/context_report.json").read_text())["gate_evaluated"]
    resumed = runner.run(**context_inputs, resume=stopped / "checkpoints/latest.pt")
    a, b = (torch.load(p / "checkpoints/latest.pt", weights_only=True) for p in (full, resumed))
    assert _same(a, b)
    history = json.loads((resumed / "artifacts/history.json").read_text())
    assert all(
        sum(v["curriculum_slots"].values()) <= 16
        and sum(v["target_tokens_by_operator"].values()) == v["loss_tokens"]
        for v in history["train"]
    )
    report = json.loads((resumed / "artifacts/context_report.json").read_text())
    assert report["step"] == 4 and report["gate_evaluated"]
    assert report["gate"]["scope"] == "reused_observed_development_only"
    assert report["gate"]["results"]["selected"]["questions"] == 288
    assert not report["gate"]["gate_selects_checkpoint"]
    with pytest.raises(ValueError):
        runner.run(**context_inputs, arm="binding", resume=stopped / "checkpoints/latest.pt")


def test_bundle_checksums_and_unsafe_archive(context_inputs, tmp_path):
    import zipfile

    from llm_scratch.context_arithmetic import bundle
    from llm_scratch.data.datasets import file_sha256

    wheel = tmp_path / "grast-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for p in sorted((ROOT / "src/llm_scratch").rglob("*.py")):
            z.write(p, p.relative_to(ROOT / "src").as_posix())
    archive = tmp_path / "kit.zip"
    r = bundle.create(
        context_inputs["prepared_root"],
        context_inputs["tokenizer"],
        context_inputs["config"],
        wheel,
        context_inputs["source_checkpoint"],
        archive,
        "a" * 40,
    )
    extracted = bundle.extract(archive, tmp_path / "kit", r["sha256"])
    with (extracted / "data/train.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify(extracted)
    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as z:
        z.writestr("../outside.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        bundle.extract(unsafe, tmp_path / "unsafe", file_sha256(unsafe))
