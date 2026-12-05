"""Keep logical roles, primitive references and conditional next-token alignment separate."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from llm_scratch.balanced_arithmetic.data import cell
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.operator_binding.data import prompt, whole
from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example
from llm_scratch.utils.config import config_digest

SPEC = importlib.util.spec_from_file_location(
    "mechanism_diagnosis",
    Path(__file__).resolve().parents[1] / "scripts/diagnose_binding_mechanisms.py",
)
diagnosis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnosis)


@pytest.mark.parametrize("op", ["+", "-"])
def test_cached_wordings_match_exact_raw_inputs(op):
    for order in ("lr", "rl"):
        assert diagnosis.render(71, 81, op, "sentence_hand_" + order) == prompt(
            71, 81, op, "heldout_roles_" + order
        )
        assert diagnosis.render(71, 81, op, "trained_case_" + order) == prompt(
            71, 81, op, "fields_noun_first_" + order
        )


def test_lexical_factor_keeps_case_and_syntax_constant_within_family():
    for order in ("lr", "rl"):
        assert diagnosis.render(71, 81, "-", "trained_case_" + order).replace(
            "Left operand", "left operand"
        ) == diagnosis.render(71, 81, "-", "fields_operand_" + order)
    for family in ("sentence", "fields"):
        for order in ("lr", "rl"):
            hand = diagnosis.render(71, 81, "-", f"{family}_hand_{order}")
            known = diagnosis.render(71, 81, "-", f"{family}_operand_{order}")
            assert (
                hand.replace("left-hand value", "left operand").replace(
                    "right-hand value", "right operand"
                )
                == known
            )
            assert (known.index("71") < known.index("81")) == (order == "lr")


@pytest.mark.parametrize(
    "a,b,op,unit,tens",
    [
        (83, 180, "-", (0, 3, 0), (8, 8, 1)),
        (131, 41, "-", (1, 1, 0), (3, 4, 0)),
        (152, 38, "+", (2, 8, 0), (5, 3, 1)),
        (199, 13, "+", (9, 3, 0), (9, 1, 1)),
    ],
)
def test_primitive_inputs_use_true_incoming_state(a, b, op, unit, tens):
    codec = ByteBPETokenizer()
    atoms = diagnosis.case_atoms({"operands": [a, b], "operator": op}, codec)
    for name, args in (("units", unit), ("tens", tens)):
        assert atoms[name] == [cell(*args, op, form, codec) for form in ("column", "numeric")]


def test_question_schema_never_contains_gold_interpretation_or_labels():
    ref = whole(71, 81, "-", "gate", "r1", ByteBPETokenizer())
    q = diagnosis.question(ref)
    assert set(q) == diagnosis.QUESTION_KEYS and q["question"] == ref["prompt"]
    assert "Op =" not in q["question"]


class NextTokenFixture(torch.nn.Module):
    """Noncausal unit-test fixture, used only to check scoring offsets, never inference."""

    def __init__(self):
        super().__init__()
        self.token_embedding = torch.nn.Embedding(264, 1)

    def forward(self, ids, mask):
        logits = torch.full((*ids.shape, 264), -20.0)
        target = torch.cat((ids[:, 1:], torch.zeros_like(ids[:, :1])), dim=1)
        logits.scatter_(-1, target.unsqueeze(-1), 20.0)
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("a,b,op", [(199, 13, "+"), (83, 180, "-")])
def test_teacher_fields_use_shifted_logits_and_are_marked_oracle(a, b, op):
    codec = ByteBPETokenizer()
    ref = whole(a, b, op, "gate", "r1", codec)
    result = diagnosis.teacher_fields(
        NextTokenFixture(), codec, [{"reference": ref, "role": "test"}]
    )[0]
    assert result["oracle_conditioned"] and len(result["fields"]) == 15
    assert all(
        v["all_tokens_top1_correct"] and v["mean_nll"] < 1e-6 for v in result["fields"].values()
    )
    assert result["fields"]["R1_result"]["reference"] == ref["final_answer"]


def test_atomic_correct_digit_with_wrong_state_does_not_count_as_verified():
    codec = ByteBPETokenizer()
    ref = cell(5, 3, 1, "+", "column", codec) | {"domain": "atomic"}
    trace = ref["reasoning"].replace("C = 0.", "C = 1.")
    frame = encode_sft_example(codec, ref["prompt"], trace, ref["final_answer"])
    prefix = encode_reasoning_prompt(codec, ref["prompt"])
    p = {
        "question_id": ref["question_id"],
        "question": ref["prompt"],
        "prompt_ids_sha256": config_digest(prefix),
        "generated_ids": frame["input_ids"][len(prefix) :],
        "finish_reason": "eos",
    }
    result = diagnosis.score([p], [ref], codec)[0]
    assert result["correct"] and not result["state_correct"] and not result["canonical_verified"]
