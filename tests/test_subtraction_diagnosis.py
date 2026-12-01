"""Paired facts must stay isolated and numeric merges must not masquerade as single digits."""

import importlib.util
import json
from pathlib import Path

import pytest

from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.easy_recovery.data import pair
from llm_scratch.utils.config import config_digest

SPEC = importlib.util.spec_from_file_location(
    "subtraction_diagnosis", Path(__file__).resolve().parents[1] / "scripts/diagnose_subtraction.py"
)
diagnosis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnosis)


@pytest.mark.parametrize(
    ("value", "roles"),
    [
        (5, ["units"]),
        (-5, ["sign", "units"]),
        (110, ["hundreds", "tens+units"]),
        (-105, ["sign", "hundreds+tens", "units"]),
        (10, ["tens+units"]),
    ],
)
def test_combined_numeric_tokens_have_joint_position_labels(value, roles):
    codec = ByteBPETokenizer(vocab_size=265, merges=[(57, 56, 264)])
    tokens, actual = diagnosis.result_roles(codec, value)
    assert actual == roles
    assert codec.decode(tokens) == str(value)


def test_same_offset_cancels_and_all_transformed_fact_groups_remain_isolated():
    bases = diagnosis.choose_bases(set(), per_cell=2)
    assert len(bases) == 8 and len(set(bases)) == 8
    seen = set()
    for a, b in bases:
        variants = diagnosis.views(a, b)
        assert variants["nn"][0] - variants["nn"][1] == variants["hh"][0] - variants["hh"][1]
        assert variants["hn"][0] - variants["hn"][1] == a - b + 100
        assert variants["nh"][0] - variants["nh"][1] == a - b - 100
        groups = {pair(x, y) for x, y in variants.values()}
        assert not groups & seen and len(groups) == 4
        seen |= groups
    assert sum(a < b for a, b in bases) == 4
    assert sum(diagnosis.borrow(a, b) for a, b in bases) == 4
    protected = pair(*diagnosis.views(*bases[0])["hh"])
    other = diagnosis.choose_bases({protected}, per_cell=2)
    assert all(
        protected not in {pair(x, y) for x, y in diagnosis.views(a, b).values()} for a, b in other
    )


def test_oracle_prefix_uses_native_token_boundary_instead_of_character_cut():
    codec = ByteBPETokenizer(vocab_size=265, merges=[(57, 56, 264)])
    row = diagnosis.HELPER.row(199, 89, "-", "fixture")
    _, _, gold, _ = diagnosis.HELPER.target_and_scopes(codec, row)
    partial = codec.encode("R1 = 199 - 89 = ") + codec.encode("110")[:-1]
    assert partial == gold[: len(partial)]
    assert codec.decode(partial).endswith(" = 1")
    assert codec.token_bytes(codec.encode("110")[-1]) == b"10"


def test_invalid_predictions_do_not_count_as_offset_consistency(tmp_path):
    rows = [
        {"id": name, "cohort": "paired_" + name, "base_id": "base", "view": name, "reference": "1"}
        for name in ("nn", "hh", "hn", "nh")
    ]
    plan = {"rows": rows}
    records = [
        {
            "id": r["id"],
            "cohort": r["cohort"],
            "mode": "free",
            "correct": False,
            "operands_preserved": False,
            "first_failure": "unparsed_trace",
            "predicted_answer": None,
        }
        for r in rows
    ]
    diagnosis.write(tmp_path / "plan.json", plan)
    diagnosis.write(
        tmp_path / "results.json",
        {
            "plan_fingerprint": config_digest(plan),
            "status": "completed",
            "records": records,
            "teacher_forcing": [],
        },
    )
    diagnosis.analyze(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["paired_offset"]["equal_answer_prediction_nn_hh"] == 0


def test_input_drift_fails_before_model_execution(tmp_path):
    source = tmp_path / "source.json"
    source.write_text("{}")
    diagnosis.write(tmp_path / "plan.json", {"inputs": {str(source): "0" * 64}})
    with pytest.raises(ValueError, match="input drift"):
        diagnosis.run(tmp_path)
