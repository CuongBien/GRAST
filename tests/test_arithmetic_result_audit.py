"""Do not let tolerant float comparisons hide incorrect counts or unsafe result files."""

import importlib.util
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "repair_auditor",
    Path(__file__).resolve().parents[1] / "scripts/audit_arithmetic_repair_result.py",
)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def test_aggregation_roundoff_is_distinct_from_discrete_scoring_error():
    differences = []
    auditor.equivalent(
        {"correct": 25, "macro": 0.05000000000000001},
        {"correct": 25, "macro": 0.049999999999999996},
        roundoff=differences,
    )
    assert len(differences) == 1 and differences[0]["path"] == "/macro"
    for left, right in ((25, 24), (True, 1), (0.05, 0.06), ([1], [1, 2])):
        with pytest.raises(AssertionError):
            auditor.equivalent(left, right)


@pytest.mark.parametrize(
    ("a", "b", "op", "expected"),
    [
        (57, 16, "+", "carry"),
        (23, 34, "+", "no_carry"),
        (199, 1, "+", "carry"),
        (113, 11, "-", "no_magnitude_borrow"),
        (190, 182, "-", "magnitude_borrow"),
        (50, 125, "-", "magnitude_borrow"),
    ],
)
def test_decimal_difficulty_features_follow_exact_reference_arithmetic(a, b, op, expected):
    assert auditor.decimal_feature(a, b, op) == expected


def test_wrong_trace_can_coexist_with_correct_final():
    refs = [
        {
            "question_id": "one",
            "operands": [113, 11],
            "operator": "-",
            "group": "g1",
            "regime": "three-small-sub",
            "template": "r1",
            "final_answer": "102",
        }
    ]
    pred = [
        {
            "question_id": "one",
            "generated_text": "R1 = 13 - 11 = 2.",
            "correct": True,
            "verified": False,
        }
    ]
    result = auditor.error_analysis(pred, refs)
    assert result["first_failure"] == {"operand_or_operator_changed": 1}
    assert result["features"][0]["correct"] == 1


def test_result_zip_cannot_escape_extraction_directory(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escaped.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        auditor.audit(archive, tmp_path / "no-model", tmp_path / "no-data", tmp_path / "out", False)
    assert not (tmp_path / "escaped.txt").exists()
