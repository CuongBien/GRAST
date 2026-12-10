"""Preserve mathematical meaning and the gold-free inference boundary in prompt probes."""

import importlib.util
from pathlib import Path

import pytest

from llm_scratch.arithmetic_repair.data import BANDS, REGIMES
from llm_scratch.balanced_arithmetic.data import prompt, whole
from llm_scratch.curriculum.evaluation import questions_only
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.easy_recovery.data import pair
from llm_scratch.evaluation.capability import QUESTION_KEYS
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.utils.config import config_digest

SPEC = importlib.util.spec_from_file_location(
    "binding_diagnosis", Path(__file__).resolve().parents[1] / "scripts/diagnose_prompt_binding.py"
)
diagnosis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnosis)


@pytest.mark.parametrize("op", ["+", "-"])
def test_cached_control_questions_remain_byte_identical(op):
    for variant, original in diagnosis.CACHED_FORMS.items():
        assert diagnosis.render(138, 57, op, variant) == prompt(138, 57, op, original)


@pytest.mark.parametrize("cue", ["noun", "symbol", "word"])
def test_field_order_does_not_swap_labeled_subtraction_operands(cue):
    left = diagnosis.render(23, 17, "-", f"fields_{cue}_first_lr")
    right = diagnosis.render(23, 17, "-", f"fields_{cue}_first_rl")
    assert "Left operand: 23" in left and "right operand: 17" in left
    assert "Left operand: 23" in right and "right operand: 17" in right
    assert left.index("Left operand") < left.index("right operand")
    assert right.index("right operand") < right.index("Left operand")
    assert left.startswith("operation:") and right.startswith("operation:")


def test_inference_schema_strips_all_references_and_reasoning():
    codec = ByteBPETokenizer(vocab_size=264)
    base = whole(23, 17, "+", "gate", "r1", codec)
    base["final_answer"] = "HIDDEN_ANSWER"
    base["reasoning"] = "HIDDEN_REASONING"
    refs = [diagnosis.diagnostic_reference(base, v) for v in diagnosis.VARIANTS]
    assert len({r["question_id"] for r in refs}) == 16
    assert all("input_ids" not in r and "labels" not in r for r in refs)
    for q in questions_only(refs):
        assert set(q) == QUESTION_KEYS
        assert "HIDDEN_ANSWER" not in q["question"] and "HIDDEN_REASONING" not in q["question"]


def test_selection_is_balanced_deterministic_and_ignores_outcomes():
    refs = []
    for regime in REGIMES[::2]:
        left_band, right_band, _ = regime.split("-")
        lo = BANDS[left_band][0]
        hi = BANDS[right_band][0]
        for order in (True, False):
            for i in range(3):
                a, b = lo + i, hi + 10 + i
                if not order:
                    a, b = b + 3, a + 3
                for op in ("+", "-"):
                    refs.append(
                        {
                            "operator": op,
                            "template": "r1",
                            "regime": regime.removesuffix("add") + ("add" if op == "+" else "sub"),
                            "operands": [a, b],
                            "group": pair(a, b),
                            "correct": False,
                        }
                    )
    selected = diagnosis.select_cases(refs, 123)
    assert len(selected) == 24 and len({r["group"] for r in selected}) == 12
    altered = [r | {"correct": True} for r in reversed(refs)]
    assert [(r["group"], r["operator"]) for r in selected] == [
        (r["group"], r["operator"]) for r in diagnosis.select_cases(altered, 123)
    ]
    assert sum(r["operands"][0] < r["operands"][1] for r in selected if r["operator"] == "-") == 6


def test_cache_rejects_changed_prompt_even_with_same_expression():
    codec = ByteBPETokenizer(vocab_size=264)
    ref = diagnosis.diagnostic_reference(whole(23, 17, "+", "gate", "r1", codec), "r1")
    cached = {
        "question_id": "source",
        "question": ref["prompt"],
        "prompt_ids_sha256": config_digest(encode_reasoning_prompt(codec, ref["prompt"])),
        "generated_ids": [codec.eos_token_id],
        "finish_reason": "eos",
    }
    result = diagnosis.cached_prediction(ref, cached, codec)
    assert result["question_id"] == ref["question_id"] and result["source_question_id"] == "source"
    with pytest.raises(ValueError, match="exact same model input"):
        diagnosis.cached_prediction(ref, cached | {"question": ref["prompt"] + " "}, codec)
