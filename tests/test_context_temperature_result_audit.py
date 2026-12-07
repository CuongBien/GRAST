"""Post-decision audit oracles and archive integrity; no model generation."""

import importlib.util
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "final_temperature_audit",
    Path(__file__).resolve().parents[1] / "scripts/audit_context_temperature_result.py",
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def candidate(answer, tokens=10, native=True):
    return SimpleNamespace(
        extracted_answer=answer,
        answer_valid=answer is not None,
        format_valid=native,
        token_count=tokens,
    )


def test_oracle_tie_invalid_votes_native_format_and_observed_cost():
    r = audit.oracle(
        [candidate("8"), candidate("7"), candidate("7"), candidate("8"), candidate(None, 12)], "7"
    )
    assert r == dict(
        numeric_correct=False,
        primary_correct=False,
        coverage=True,
        tokens=52,
        winner="8",
        winner_votes=2,
        distinct_valid_answers=2,
    )
    r = audit.oracle([candidate("7", native=False), candidate("7")], "7")
    assert r["numeric_correct"] and not r["primary_correct"] and r["coverage"]
    r = audit.oracle([candidate(None)], "7")
    assert not r["coverage"] and not r["primary_correct"] and r["winner"] is None


@pytest.mark.parametrize("bad", ["../escape", "/absolute", "t0.4\\evil", "unexpected.pt"])
def test_archive_rejects_unknown_and_unsafe_members(tmp_path, bad):
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr(bad, b"bad")
    with pytest.raises(ValueError):
        audit.extract(zpath, tmp_path / "extracted")
    assert not (tmp_path / "extracted").exists()


def test_archive_requires_complete_exact_grid_before_extracting(tmp_path):
    assert len(audit.expected_members()) == 84
    zpath = tmp_path / "complete.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for name in sorted(audit.expected_members()):
            z.writestr(name, b"{}")
    audit.extract(zpath, tmp_path / "extracted")
    assert len([p for p in (tmp_path / "extracted").rglob("*") if p.is_file()]) == 84
