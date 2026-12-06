"""Keep curriculum provenance, stage identity and replay boundaries verifiable."""

import copy
import importlib.util
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "context_auditor",
    Path(__file__).resolve().parents[1] / "scripts/audit_context_arithmetic_result.py",
)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def fixture():
    row = {
        "attempt": 1,
        "step": 1,
        "skipped": False,
        "batch_sha256": "batch",
        "curriculum_slots": {"whole": 1, "stress": 1, "balance": 1},
    }
    event = {
        "event": "data_window_committed",
        "attempt": 1,
        "step": 1,
        "batch_sha256": "batch",
        "block_indices": [[0, 1, 2]],
    }
    return row, event, SimpleNamespace(slot_kinds=["whole", "stress", "balance"])


def test_curriculum_counts_are_reconstructed_from_consumed_indices():
    row, event, corpus = fixture()
    r = auditor.verify_curriculum_exposure([row], [event], corpus, True)
    assert r["windows_reconstructed"] == 1 and r["optimized_slot_counts"] == row["curriculum_slots"]
    bad = row | {"curriculum_slots": {"whole": 3}}
    with pytest.raises(ValueError, match="counts differ"):
        auditor.verify_curriculum_exposure([bad], [event], corpus, True)


@pytest.mark.parametrize("variant", ["missing", "duplicate", "index", "hash", "unknown_kind"])
def test_curriculum_tampering_is_rejected(variant):
    row, event, corpus = fixture()
    events = [event]
    if variant == "missing":
        events = []
    if variant == "duplicate":
        events.append(event)
    if variant == "index":
        events = [event | {"block_indices": [[0, 1, 3]]}]
    if variant == "hash":
        events = [event | {"batch_sha256": "other"}]
    if variant == "unknown_kind":
        row = row | {"curriculum_slots": {"other": 3}}
    with pytest.raises(ValueError):
        auditor.verify_curriculum_exposure([row], events, corpus, True)


def test_skips_are_excluded_from_optimized_curriculum_counts():
    row, event, corpus = fixture()
    r = auditor.verify_curriculum_exposure([row | {"skipped": True}], [event], corpus, True)
    assert r["optimized_slot_counts"] == {}
    r = auditor.verify_curriculum_exposure([row], [], corpus, False)
    assert r["windows_absent_from_exported_log"] == 1


def test_context_stage_and_reused_offset_hashes_are_required():
    auditor.validate_arm(
        {"arm": "context"}, {"arm": "context", "kind": "context-arithmetic-v1"}, "context"
    )
    with pytest.raises(ValueError):
        auditor.validate_arm(
            {"arm": "context"}, {"arm": "binding", "kind": "operator-binding-v1"}, "context"
        )
    report = {"source_sha256": "old", "selected_sha256": "new"}
    gate = {
        "results": {
            k: {"checkpoint_sha256": v} for k, v in (("baseline", "old"), ("selected", "new"))
        },
        "reused_offset": {
            k: {"summary": {"checkpoint_sha256": v}}
            for k, v in (("baseline", "old"), ("selected", "new"))
        },
    }
    assert auditor.gate_hashes_match_report(report, gate)
    changed = copy.deepcopy(gate)
    changed["reused_offset"]["selected"]["summary"]["checkpoint_sha256"] = "old"
    assert not auditor.gate_hashes_match_report(report, changed)


@pytest.mark.parametrize(
    "names", [["../outside.txt"], ["artifacts/X.json", "artifacts/x.json"], ["artifacts/x.json."]]
)
def test_result_archive_aliases_cannot_escape_or_overwrite(tmp_path, names):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in names:
            z.writestr(name, "{}")
    with pytest.raises(ValueError, match="Unsafe"):
        auditor.audit(archive, tmp_path / "model", tmp_path / "data", tmp_path / "out", False)
