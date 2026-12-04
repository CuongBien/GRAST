"""Verify paired comparisons, visible column diagnostics and result archive safety."""

import copy
import importlib.util
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_scratch.digit_subtraction.data import digit_trace

SPEC = importlib.util.spec_from_file_location(
    "balanced_auditor",
    Path(__file__).resolve().parents[1] / "scripts/audit_balanced_arithmetic_result.py",
)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def exposure_fixture():
    corpus = SimpleNamespace(
        examples=[
            {"operator": "+", "labels": [-100, 1, 2]},
            {"operator": "-", "labels": [-100, 3]},
        ]
    )
    row = {
        "attempt": 1,
        "step": 1,
        "skipped": False,
        "loss_tokens": 3,
        "batch_sha256": "batch",
        "target_tokens_by_operator": {"+": 2, "-": 1},
    }
    event = {
        "event": "data_window_committed",
        "attempt": 1,
        "step": 1,
        "batch_sha256": "batch",
        "block_indices": [[0, 1]],
    }
    return corpus, row, event


def test_operator_exposure_is_reconstructed_from_consumed_labels():
    corpus, row, event = exposure_fixture()
    result = auditor.verify_operator_exposure([row], [event], corpus, require_complete=True)
    assert result["optimized_tokens_by_operator"] == {"+": 2, "-": 1}
    assert result["windows_reconstructed"] == 1
    assert result["addition_share"] == 2 / 3
    row["target_tokens_by_operator"] = {"+": 1, "-": 2}
    with pytest.raises(ValueError, match="reconstructed"):
        auditor.verify_operator_exposure([row], [event], corpus, require_complete=True)


def test_missing_duplicate_or_invalid_window_is_rejected():
    corpus, row, event = exposure_fixture()
    for events in (
        [],
        [event, event],
        [event | {"block_indices": [[2]]}],
        [event | {"batch_sha256": "another"}],
    ):
        with pytest.raises(ValueError):
            auditor.verify_operator_exposure([row], events, corpus, require_complete=True)
    result = auditor.verify_operator_exposure([row], [], corpus, require_complete=False)
    assert result["windows_absent_from_exported_log"] == 1 and result["windows_reconstructed"] == 0


def test_amp_skips_do_not_count_as_optimized_tokens():
    corpus, row, event = exposure_fixture()
    skipped = row | {"attempt": 2, "skipped": True}
    result = auditor.verify_operator_exposure(
        [row, skipped], [event, event | {"attempt": 2}], corpus, require_complete=True
    )
    assert result["optimized_tokens_by_operator"] == {"+": 2, "-": 1}


@pytest.mark.parametrize("arm", ["balanced"])
def test_audit_binds_report_and_contract_to_requested_arm(arm):
    contract = {"arm": arm, "kind": "balanced-arithmetic-v1"}
    auditor.validate_arm({"arm": arm}, contract, arm)
    other = "digit"
    with pytest.raises(ValueError, match="requested arm"):
        auditor.validate_arm({"arm": other}, contract, arm)
    with pytest.raises(ValueError, match="requested arm"):
        auditor.validate_arm({"arm": arm}, contract | {"arm": other}, arm)
    with pytest.raises(ValueError, match="requested arm"):
        auditor.validate_arm({"arm": arm}, contract | {"kind": "another-stage"}, arm)


def test_paired_changes_match_question_identity_not_row_order():
    old = [{"question_id": str(i), "correct": a} for i, a in enumerate([False, False, True, True])]
    new = [{"question_id": str(i), "correct": a} for i, a in enumerate([False, True, False, True])]
    assert auditor.paired_changes(old, new[::-1]) == {
        "both_wrong": 1,
        "newly_correct": 1,
        "regressed": 1,
        "both_correct": 1,
    }
    with pytest.raises(AssertionError):
        auditor.paired_changes(old, new + [new[0]])


def test_gate_checkpoint_hashes_are_bound_to_source_and_selected_weights():
    report = {"source_sha256": "old", "selected_sha256": "new"}
    gate = {
        "results": {
            k: {"checkpoint_sha256": v} for k, v in (("baseline", "old"), ("selected", "new"))
        },
        "fresh_offset": {
            k: {"summary": {"checkpoint_sha256": v}}
            for k, v in (("baseline", "old"), ("selected", "new"))
        },
    }
    assert auditor.gate_hashes_match_report(report, gate)
    tampered = copy.deepcopy(gate)
    tampered["fresh_offset"]["selected"]["summary"]["checkpoint_sha256"] = "old"
    assert not auditor.gate_hashes_match_report(report, tampered)


@pytest.mark.parametrize(
    ("old", "new", "stage"),
    [
        ("S = +", "S = -", "sign_and_order"),
        ("B1 = 0", "B1 = 1", "units"),
        ("B2 = 1", "B2 = 0", "tens"),
        ("C = 1 - 0 - 1 = 0", "C = 1 - 0 - 1 = 1", "hundreds"),
        ("V = 51", "V = 61", "recomposition"),
        ("R1 = 116 - 65 = 51", "R1 = 116 - 65 = 61", "final_equation"),
    ],
)
def test_visible_column_error_is_not_hidden_by_correct_final(old, new, stage):
    ref = {"question_id": "q", "operands": [116, 65], "operator": "-"}
    pred = {
        "question_id": "q",
        "generated_text": digit_trace(116, 65).replace(old, new),
        "correct": True,
    }
    result = auditor.column_analysis([pred], [ref])
    assert result["correct_finals_with_column_trace"] == 1
    assert result["first_visible_mismatch"] == {stage: 1}


def test_one_line_correctness_is_not_inferred_to_be_column_failure():
    refs = [{"question_id": "q", "operands": [116, 65], "operator": "-"}]
    p = {"question_id": "q", "generated_text": "R1 = 116 - 65 = 51.", "correct": True}
    result = auditor.column_analysis([p], refs)
    assert result["column_traces"] == 0
    assert result["first_visible_mismatch"] == {"one_line_or_missing_column_trace": 1}
    p["generated_text"] = digit_trace(116, 65)
    assert auditor.column_analysis([p], refs)["first_visible_mismatch"] == {
        "all_visible_fields_correct": 1
    }


def test_zip_cannot_escape_result_destination(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escaped.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        auditor.audit(archive, tmp_path / "no-model", tmp_path / "no-data", tmp_path / "out", False)
    assert not (tmp_path / "escaped.txt").exists()
