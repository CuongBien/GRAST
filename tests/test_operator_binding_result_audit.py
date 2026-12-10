"""Protect raw inference inputs, stage identity, replay batch order and archive boundaries."""

import importlib.util
import zipfile
from pathlib import Path

import pytest

from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.utils.config import config_digest

SPEC = importlib.util.spec_from_file_location(
    "binding_auditor",
    Path(__file__).resolve().parents[1] / "scripts/audit_operator_binding_result.py",
)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def test_binding_result_cannot_claim_another_stage_contract():
    report, contract = {"arm": "binding"}, {"arm": "binding", "kind": "operator-binding-v1"}
    auditor.validate_arm(report, contract, "binding")
    for field, value in (("arm", "balanced"), ("kind", "balanced-arithmetic-v1")):
        with pytest.raises(ValueError):
            auditor.validate_arm(report, contract | {field: value}, "binding")


def test_inference_prefix_must_be_raw_question_without_interpretation_hint():
    codec = ByteBPETokenizer()
    question = "right operand: 81; Left operand: 71; operation: subtraction. What is the result?"
    refs = [{"question_id": "q", "prompt": question}]
    p = {
        "question_id": "q",
        "question": question,
        "prompt_ids_sha256": config_digest(encode_reasoning_prompt(codec, question)),
    }
    auditor.verify_prompts([p], refs, codec)
    for changed in (
        p | {"question": question + " Op = -; A = 71; B = 81."},
        p | {"prompt_ids_sha256": config_digest([*encode_reasoning_prompt(codec, question), 99])},
    ):
        with pytest.raises(ValueError, match="raw-question"):
            auditor.verify_prompts([changed], refs, codec)
    with pytest.raises(ValueError, match="exactly once"):
        auditor.verify_prompts([p, p], refs, codec)


def test_replay_keeps_original_batches_and_rejects_invalid_selection():
    refs = list(range(24))
    assert auditor.replay_rows(refs, {"batches": {"gate": [0, 2]}}, "gate", 8) == list(
        range(8)
    ) + list(range(16, 24))
    assert auditor.replay_rows(refs, None, "gate", 8) == refs
    for ids in ([], [2, 0], [0, 0], [3], [True], [-1]):
        with pytest.raises(ValueError):
            auditor.replay_rows(refs, {"batches": {"gate": ids}}, "gate", 8)


def test_downloaded_archive_cannot_escape_destination(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escaped.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        auditor.audit(archive, tmp_path / "no-model", tmp_path / "no-data", tmp_path / "out", False)
    assert not (tmp_path / "escaped.txt").exists()
