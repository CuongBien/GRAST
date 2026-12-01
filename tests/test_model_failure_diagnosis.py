"""Protect diagnostic scoring against correct-final/wrong-trace confounding."""

import importlib.util
import json
from pathlib import Path

import pytest

from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example

SPEC = importlib.util.spec_from_file_location(
    "failure_diagnosis", Path(__file__).resolve().parents[1] / "scripts/diagnose_model_failure.py"
)
diagnosis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnosis)


@pytest.mark.parametrize(
    ("trace", "final", "failure", "correct"),
    [
        ("R1 = 112 - 30 = 82.", "82", "correct", True),
        ("R1 = 12 - 30 = -18.", "-18", "operand_or_operator_changed", False),
        ("R1 = 112 - 30 = 26.", "26", "arithmetic_wrong_with_correct_operands", False),
        ("R1 = 112 - 30 = 82.", "26", "final_wrong_after_correct_equation", False),
        ("R1 = 12 - 30 = -18.", "82", "operand_or_operator_changed", True),
        ("I cannot solve this.", "82", "unparsed_trace", True),
    ],
)
def test_first_failure_and_final_correctness_are_separate(trace, final, failure, correct):
    codec = ByteBPETokenizer(vocab_size=264)
    example = diagnosis.row(112, 30, "-", "fixture")
    framed = encode_sft_example(codec, example["prompt"], trace, final)
    offset = len(encode_reasoning_prompt(codec, example["prompt"]))
    scored = diagnosis.classify(example, framed["input_ids"][offset:], codec, "eos")
    assert scored["first_failure"] == failure
    assert scored["correct"] is correct
    assert json.loads(json.dumps(scored)) == scored


@pytest.mark.parametrize(("a", "b", "op"), [(112, 30, "-"), (16, 55, "-"), (27, 65, "+")])
def test_numeric_token_scopes_exclude_register_and_include_negative_sign(a, b, op):
    codec = ByteBPETokenizer(vocab_size=264)
    example = diagnosis.row(a, b, op, "fixture")
    ids, offset, target, tags = diagnosis.target_and_scopes(codec, example)
    assert ids[offset:] == target
    for tag, expected in {
        "operand": f"{a}{b}",
        "result": example["reference"],
        "final": example["reference"],
    }.items():
        selected = [token for token, role in zip(target, tags, strict=True) if role == tag]
        assert codec.decode(selected) == expected
    syntax = codec.decode([t for t, role in zip(target, tags, strict=True) if role == "syntax"])
    assert syntax.startswith("R1 = ")
