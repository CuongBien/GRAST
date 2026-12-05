"""Verify native inputs and independently derived arithmetic in the frozen diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import subprocess
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.evaluation.pilot_metrics import extract_generated_final
from llm_scratch.operator_binding.data import whole
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "frozen_mechanism_diagnosis", ROOT / "scripts/diagnose_binding_mechanisms.py"
)
D = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(D)


def paired_changes(pairs):
    pairs = list(pairs)
    return {
        "paired_context_trials": len(pairs),
        "from_correct": sum(a for a, b in pairs),
        "to_correct": sum(b for a, b in pairs),
        "fixed": sum(not a and b for a, b in pairs),
        "regressed": sum(a and not b for a, b in pairs),
    }


def verify(output, receipt_path):
    output = Path(output)
    plan = D.check_plan(output)
    result = D.read(output / "results.json")
    assert result["plan_fingerprint"] == plan["fingerprint"] and result["status"] == "completed"
    assets, _ = D.load_assets(ROOT / "configs/demo/operator_binding_1600.json")
    assert file_sha256(assets["checkpoint"]["path"]) == plan["checkpoint_sha256"]
    codec = ByteBPETokenizer.load(
        assets["tokenizer"]["path"], expected_fingerprint=plan["tokenizer_fingerprint"]
    )
    refs = D.rows(output / "references.jsonl")
    questions = D.rows(output / "questions.jsonl")
    cases = D.rows(output / "cases.jsonl")
    new = D.rows(output / "new-predictions.jsonl")
    cache = D.rows(output / "cached.jsonl")
    replay = D.rows(output / "replay.jsonl")
    original = D.rows(output / "replay-source.jsonl")
    stored = D.rows(output / "scored.jsonl")
    raw = {p["question_id"]: p for p in [*cache, *new]}
    assert (
        len(refs) == len(questions) == len(raw) == len(stored) == 278
        and len(cache) == 96
        and len(new) == 182
    )
    assert len(replay) == 8 and all(
        a["generated_ids"] == b["generated_ids"] and a["finish_reason"] == b["finish_reason"]
        for a, b in zip(replay, original, strict=True)
    )
    replay_questions = D.rows(output / "replay-questions.jsonl")
    for p, q in zip(replay, replay_questions, strict=True):
        assert set(q) == D.QUESTION_KEYS and p["question"] == q["question"]
        assert p["prompt_ids_sha256"] == config_digest(
            encode_reasoning_prompt(codec, q["question"])
        )
    assert len(cases) == 10
    source = {
        p["question_id"]: p for p in D.rows(D.SOURCE / "summary/artifacts/gate-selected.jsonl")
    }
    for p in cache:
        assert p["generated_ids"] == source[p["source_question_id"]]["generated_ids"]
        assert p["finish_reason"] == source[p["source_question_id"]]["finish_reason"]
    for q, r in zip(questions, refs, strict=True):
        assert q == D.question(r) and set(q) == D.QUESTION_KEYS
        p = raw[r["question_id"]]
        assert p["question"] == r["prompt"]
        assert p["prompt_ids_sha256"] == config_digest(encode_reasoning_prompt(codec, r["prompt"]))
        parsed = extract_generated_final(p["generated_ids"], codec, p["finish_reason"])
        if r["domain"] == "role":
            a, b = r["operands"]
            answer = a + b if r["operator"] == "+" else a - b
            assert r["prompt"] == D.render(a, b, r["operator"], r["template"])
        else:
            a, b, c = r["left"], r["right"], r["incoming"]
            answer = (a + b + c if r["operator"] == "+" else a - b - c) % 10
        assert str(answer) == r["final_answer"]
        archived = next(x for x in stored if x["question_id"] == r["question_id"])
        assert archived["correct"] == (
            parsed["format_valid"] and parsed["predicted_answer"] == str(answer)
        )
        assert len(p["generated_ids"]) <= 256
    for c in cases:
        r = c["reference"]
        assert r == whole(*r["operands"], r["operator"], "gate", "r1", codec)
        assert c["archived_prediction"] == source[r["question_id"]]
        assert c["archived_prediction"]["correct"] == (c["role"] == "correct_control")
        expected = D.case_atoms(r, codec)
        assert c["atoms"] == {
            k: [v["question_id"] for v in values] for k, values in expected.items()
        }
    rescored = D.score([raw[r["question_id"]] for r in refs], refs, codec)
    assert canonical_json(rescored) == canonical_json(stored)
    assert D.summarize(rescored, cases) == result["summary"]
    tokens = sum(len(p["generated_ids"]) for p in [*new, *replay])
    assert tokens == result["new_generated_tokens"] <= plan["maximum_new_generated_tokens"]
    oracle = D.read(output / "oracle_fields.json")
    assert len(oracle) == 10 and all(r["oracle_conditioned"] for r in oracle)
    for c, r in zip(cases, oracle, strict=True):
        assert c["reference"]["question_id"] == r["question_id"]
        for name, span in D.field_spans(c["reference"]).items():
            assert r["fields"][name]["reference"] == c["reference"]["reasoning"][slice(*span)]
            assert r["fields"][name]["tokens"] > 0 and r["fields"][name]["mean_nll"] >= 0
    by_id = {r["question_id"]: r for r in refs}
    role_index = {
        (tuple(by_id[p["question_id"]]["operands"]), p["operator"], p["template"]): p
        for p in rescored
        if p["domain"] == "role"
    }
    contrasts = {}
    for op in ("+", "-"):
        expressions = sorted({key[0] for key in role_index if key[1] == op})
        contrasts[op] = {}
        pairs = [
            (f"{family}_hand_{order}", f"{family}_operand_{order}")
            for family in ("sentence", "fields")
            for order in ("lr", "rl")
        ]
        pairs += [
            (f"sentence_{label}_{order}", f"fields_{label}_{order}")
            for label in ("hand", "operand")
            for order in ("lr", "rl")
        ]
        pairs += [(f"trained_case_{order}", f"fields_operand_{order}") for order in ("lr", "rl")]
        for old, new_form in pairs:
            contrasts[op][old + " -> " + new_form] = {
                key: paired_changes(
                    (role_index[(ab, op, old)][key], role_index[(ab, op, new_form)][key])
                    for ab in expressions
                )
                for key in ("correct", "interpretation_correct")
            }
    commit = subprocess.check_output(["git", "rev-parse", "4a73ee3"], cwd=ROOT, text=True).strip()
    blob = subprocess.check_output(
        ["git", "show", commit + ":scripts/diagnose_binding_mechanisms.py"], cwd=ROOT
    )
    assert (
        hashlib.sha256(blob).hexdigest() == plan["inputs"]["scripts/diagnose_binding_mechanisms.py"]
    )
    receipt = {
        "schema_version": 1,
        "date": "2026-12-05",
        "timezone": "Asia/Bangkok",
        "status": "bounded_mechanism_diagnosis_verified",
        "protocol_commit_before_generation": commit,
        "plan_fingerprint": plan["fingerprint"],
        "checkpoint_sha256": plan["checkpoint_sha256"],
        "implementation_package_fingerprint": plan["implementation_package_fingerprint"],
        "environment": result["environment"],
        "free_outputs_rescored": len(rescored),
        "raw_prompt_hashes_checked_including_replay": len(rescored) + len(replay),
        "new_completions": len(new) + 8,
        "cached_outputs": 96,
        "cached_replay_exact": 8,
        "new_generated_tokens": tokens,
        "summary": result["summary"],
        "paired_contrasts": contrasts,
        "oracle_fields": oracle,
        "free_generation_gold_prefill": False,
        "oracle_fields_are_not_free_generation_metrics": True,
        "oracle_measurement_inputs": (
            "Gold interpretation and prior reasoning supplied; oracle-conditioned only"
        ),
        "arithmetic_case_selection_is_outcome_conditioned": True,
        "role_case_selection_is_outcome_blind": True,
        "scope": "Reused development facts and trained atomic primitives; not a new heldout score",
        "checkpoint_unchanged": True,
        "new_training": False,
        "threshold_fitting": False,
        "reserved_confidence_payloads_opened": False,
        "inputs": {
            name: file_sha256(output / name)
            for name in (
                "plan.json",
                "references.jsonl",
                "questions.jsonl",
                "cached.jsonl",
                "cases.jsonl",
                "replay-source.jsonl",
                "replay-questions.jsonl",
                "replay.jsonl",
                "new-predictions.jsonl",
                "scored.jsonl",
                "oracle_fields.json",
                "results.json",
            )
        },
        "verification_script_sha256": file_sha256(Path(__file__)),
    }
    write_json(receipt_path, receipt)
    print(
        canonical_json(
            {
                "event": "mechanism_diagnosis_verified",
                "free_outputs": len(rescored),
                "new_completions": len(new) + 8,
            }
        ),
        flush=True,
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--receipt", required=True, type=Path)
    a = p.parse_args()
    verify(a.output, a.receipt)
