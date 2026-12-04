"""Rescore the frozen prompt intervention and derive paired input-order contrasts."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.demo import load_assets
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.environment import package_fingerprint
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "frozen_binding_diagnosis", ROOT / "scripts/diagnose_prompt_binding.py"
)
D = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(D)


def paired_counts(pairs):
    pairs = list(pairs)
    return {
        "paired_context_trials": len(pairs),
        "from_correct": sum(a for a, b in pairs),
        "to_correct": sum(b for a, b in pairs),
        "fixed": sum(not a and b for a, b in pairs),
        "regressed": sum(a and not b for a, b in pairs),
        "both_correct": sum(a and b for a, b in pairs),
        "both_wrong": sum(not a and not b for a, b in pairs),
    }


def reversed_subtraction(prediction, reference):
    match = D.HELPER.EQUATION.search(prediction["generated_text"])
    return bool(
        reference["operator"] == "-"
        and match
        and match[2] == "-"
        and (int(match[1]), int(match[3])) == tuple(reversed(reference["operands"]))
    )


def verify(directory, output):
    directory = Path(directory)
    plan = D.read(directory / "plan.json")
    result = D.read(directory / "results.json")
    if config_digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan["fingerprint"]:
        raise ValueError("Plan fingerprint mismatch")
    assert result["status"] == "completed" and result["plan_fingerprint"] == plan["fingerprint"]
    for name, digest in plan["inputs"].items():
        assert file_sha256(ROOT / name) == digest, name
    for name, digest in plan["files"].items():
        assert file_sha256(directory / name) == digest, name
    assert package_fingerprint()["sha256"] == plan["implementation_package_fingerprint"]
    assets, _ = load_assets(ROOT / "configs/demo/balanced_arithmetic_800.json")
    assert file_sha256(assets["checkpoint"]["path"]) == plan["checkpoint_sha256"]
    codec = ByteBPETokenizer.load(
        assets["tokenizer"]["path"], expected_fingerprint=plan["tokenizer_fingerprint"]
    )
    refs = D.rows(directory / "references.jsonl")
    questions = D.rows(directory / "questions.jsonl")
    cache = D.rows(directory / "cached.jsonl")
    new = D.rows(directory / "new-predictions.jsonl")
    replay = D.rows(directory / "replay.jsonl")
    stored = D.rows(directory / "scored.jsonl")
    assert (
        len(refs) == len(questions) == len(stored) == 384
        and len(cache) == 96
        and len(new) == 288
        and len(replay) == 8
    )
    assert len({r["question_id"] for r in questions}) == 384
    qmap = {r["question_id"]: r for r in questions}
    for r in refs:
        a, b = r["operands"]
        op = r["operator"]
        assert r["final_answer"] == str(a + b if op == "+" else a - b)
        assert qmap[r["question_id"]]["question"] == D.render(a, b, op, r["template"])
        assert set(qmap[r["question_id"]]) == D.QUESTION_KEYS
    raw = {r["question_id"]: r for r in [*cache, *new]}
    assert len(raw) == 384 and set(raw) == qmap.keys()
    for r in [*cache, *new, *replay]:
        assert r["prompt_ids_sha256"] == config_digest(
            encode_reasoning_prompt(codec, qmap[r["question_id"]]["question"])
        )
        assert len(r["generated_ids"]) <= plan["generation"]["max_new_tokens"]
    old = {r["question_id"]: r for r in D.rows(D.SOURCE / "summary/artifacts/gate-selected.jsonl")}
    for r in cache:
        source = old[r["source_question_id"]]
        assert (
            r["generated_ids"] == source["generated_ids"]
            and r["finish_reason"] == source["finish_reason"]
        )
    assert [r["question_id"] for r in replay] == plan["replay_ids"]
    assert all(r["generated_ids"] == raw[r["question_id"]]["generated_ids"] for r in replay)
    scored, overall = D.score([raw[r["question_id"]] for r in refs], refs, codec)
    assert canonical_json(scored) == canonical_json(stored)
    assert overall == result["overall"] and D.summarize(scored, refs) == result["by_variant"]
    token_count = sum(len(r["generated_ids"]) for r in [*new, *replay])
    assert token_count == result["new_generated_tokens"] <= plan["maximum_new_generated_tokens"]
    refmap = {r["question_id"]: r for r in refs}
    groups = {}
    for p in scored:
        r = refmap[p["question_id"]]
        groups.setdefault((r["case_id"], r["operator"]), {})[r["template"]] = p
    contrasts = {}
    for op in ("+", "-"):
        selected = [g for (case, operator), g in groups.items() if operator == op]
        contrasts[op] = {
            "noun_to_symbol": paired_counts(
                (
                    g[f"fields_noun_{pos}_{order}"]["correct"],
                    g[f"fields_symbol_{pos}_{order}"]["correct"],
                )
                for g in selected
                for pos in ("first", "last")
                for order in ("lr", "rl")
            ),
            "noun_to_familiar_word": paired_counts(
                (
                    g[f"fields_noun_{pos}_{order}"]["correct"],
                    g[f"fields_word_{pos}_{order}"]["correct"],
                )
                for g in selected
                for pos in ("first", "last")
                for order in ("lr", "rl")
            ),
            "operator_last_to_first": paired_counts(
                (
                    g[f"fields_{cue}_last_{order}"]["correct"],
                    g[f"fields_{cue}_first_{order}"]["correct"],
                )
                for g in selected
                for cue in ("noun", "symbol", "word")
                for order in ("lr", "rl")
            ),
            "fields_lr_to_rl": paired_counts(
                (g[f"fields_{cue}_{pos}_lr"]["correct"], g[f"fields_{cue}_{pos}_rl"]["correct"])
                for g in selected
                for cue in ("noun", "symbol", "word")
                for pos in ("first", "last")
            ),
        }
    reverse_counts = {
        v: sum(
            reversed_subtraction(p, refmap[p["question_id"]])
            for p in scored
            if refmap[p["question_id"]]["template"] == v
        )
        for v in D.FACTORIAL
        if v.endswith("_rl")
    }
    commit = subprocess.check_output(["git", "rev-parse", "75fb682"], cwd=ROOT, text=True).strip()
    blob = subprocess.check_output(
        ["git", "show", commit + ":scripts/diagnose_prompt_binding.py"], cwd=ROOT
    )
    import hashlib

    assert hashlib.sha256(blob).hexdigest() == plan["inputs"]["scripts/diagnose_prompt_binding.py"]
    receipt = {
        "schema_version": 1,
        "date": plan["date"],
        "timezone": "Asia/Bangkok",
        "status": "diagnosis_independently_verified",
        "scope": plan["scope"],
        "protocol_commit_before_generation": commit,
        "plan_fingerprint": plan["fingerprint"],
        "checkpoint_sha256": plan["checkpoint_sha256"],
        "implementation_package_fingerprint": plan["implementation_package_fingerprint"],
        "analyzed_predictions_rescored": 384,
        "new_completions": 296,
        "cached_controls": 96,
        "cached_replay_exact": 8,
        "new_generated_tokens": token_count,
        "by_variant": result["by_variant"],
        "paired_contrasts": contrasts,
        "reversed_subtraction_R1_counts": reverse_counts,
        "environment": result["environment"],
        "source_checkpoint_unchanged": True,
        "new_training": False,
        "gold_supplied_to_model": False,
        "threshold_fitting": False,
        "reserved_confidence_payloads_opened": False,
        "limits": [
            "Small posthoc pilot on reused expressions; context trials are correlated.",
            (
                "Equivalent questions rendered from known semantics; "
                "no autonomous normalization claim."
            ),
            "Canonical verification can reject semantically valid commuted addition traces.",
        ],
        "input_hashes": {
            str(directory / name): file_sha256(directory / name)
            for name in (
                "plan.json",
                "questions.jsonl",
                "references.jsonl",
                "cached.jsonl",
                "new-predictions.jsonl",
                "replay.jsonl",
                "scored.jsonl",
                "results.json",
            )
        },
        "verification_script_sha256": file_sha256(Path(__file__)),
    }
    write_json(output, receipt)
    print(
        canonical_json(
            {
                "event": "prompt_binding_verified",
                "output": str(output),
                "reverse_counts": reverse_counts,
            }
        ),
        flush=True,
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    verify(a.directory, a.output)
