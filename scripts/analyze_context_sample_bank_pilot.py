"""Reproduce descriptive feasibility diagnostics after immutable bank/replay verification."""

from __future__ import annotations

import argparse
import importlib.util
from collections import Counter
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.reasoning.stopping import Policy
from llm_scratch.research.policy_replay import replay_one
from llm_scratch.research.sample_bank import SampleBank
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "context_sampling", ROOT / "scripts/context_sample_bank_pilot.py"
)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)
STAGE_SPEC = importlib.util.spec_from_file_location(
    "context_stages", ROOT / "scripts/analyze_context_arithmetic_result.py"
)
stages = importlib.util.module_from_spec(STAGE_SPEC)
STAGE_SPEC.loader.exec_module(stages)


def classify(trials):
    """Count question-level gaps separately from per-trial vote errors."""
    return {
        "questions": len(trials),
        "no_primary_correct_in_either_trial": sum(
            all(t["primary_correct_candidates"] == 0 for t in ts) for ts in trials
        ),
        "correct_candidate_but_numeric_vote_wrong_trials": sum(
            t["primary_correct_candidates"] > 0 and not t["numeric_plurality_correct"]
            for ts in trials
            for t in ts
        ),
        "k1_primary_correct_k16_primary_wrong_trials": sum(
            t["k1_primary_correct"] and not t["primary_plurality_correct"]
            for ts in trials
            for t in ts
        ),
        "numeric_vote_correct_but_representative_format_invalid_trials": sum(
            t["numeric_plurality_correct"] and not t["primary_plurality_correct"]
            for ts in trials
            for t in ts
        ),
        "wrong_numeric_vote_at_least_80pct_agreement_trials": sum(
            not t["numeric_plurality_correct"] and t["winner_votes"] * 5 >= 16 * 4
            for ts in trials
            for t in ts
        ),
    }


def analyze(config, output):
    # This verifies hashes, repeatability and replay decisions before reading any gold.
    report = pilot.summarize(config)
    cfg = pilot.read(config)
    root = ROOT / cfg["output"]
    bank = SampleBank(root / "bank")
    refs = {r["question_id"]: r for r in pilot.rows(root / "references.jsonl")}
    raw, scored = (
        pilot.rows(bank.root / "candidates.jsonl"),
        pilot.rows(root / "scored_candidates.jsonl"),
    )
    annotations = {}
    for r, s in zip(raw, scored, strict=True):
        annotations.setdefault((r["question_id"], r["trial_seed"]), []).append(s)
    greedy = {r["question_id"]: r for r in pilot.rows(root / "scored_greedy.jsonl")}
    details = {
        qid: {
            "question_id": qid,
            "panel": ref["panel"],
            "question": ref["prompt"],
            "operands": ref["operands"],
            "operator": ref["operator"],
            "regime": ref["regime"],
            "template": ref["template"],
            "expected_answer": ref["final_answer"],
            "greedy_primary_correct": greedy[qid]["correct"],
            "greedy_predicted_answer": greedy[qid]["predicted_answer"],
            "greedy_joint_verified": greedy[qid]["joint_verified"],
            "trials": [],
        }
        for qid, ref in refs.items()
    }
    for group in bank.observations():
        qid = group.question_id
        ss = annotations[qid, group.trial_seed]
        decision = replay_one(group, Policy("fixed-k16", "fixed", 16, 16))
        metrics = pilot.evaluate_prefix(ss, decision, refs[qid])
        winner = decision["answer"]
        details[qid]["trials"].append(
            {
                "seed": group.trial_seed,
                "primary_correct_candidates": sum(s["correct"] for s in ss),
                "numeric_correct_candidates": sum(s["numeric_exact"] for s in ss),
                "joint_verified_candidates": sum(s["joint_verified"] for s in ss),
                "format_valid_candidates": sum(s["format_valid"] for s in ss),
                "interpretation_correct_candidates": sum(s["interpretation_correct"] for s in ss),
                "first_visible_difference_counts": dict(
                    Counter(
                        (parts["first_difference"] or "none")
                        if parts["style"] == "context"
                        else parts["style"]
                        for parts in (stages.visible_stages(s, refs[qid]) for s in ss)
                    )
                ),
                "first_primary_correct_index": next(
                    (i for i, s in enumerate(ss) if s["correct"]), None
                ),
                "numeric_plurality_answer": winner,
                "numeric_plurality_correct": metrics["numeric_majority_correct"],
                "primary_plurality_correct": metrics["primary_representative_correct"],
                "k1_primary_correct": ss[0]["correct"],
                "winner_votes": decision["history"][-1]["top_votes"],
                "distinct_valid_answers": len(
                    {c.extracted_answer for c in group.candidates if c.answer_valid}
                ),
                "answer_counts": dict(
                    Counter(
                        c.extracted_answer if c.answer_valid else "<invalid>"
                        for c in group.candidates
                    )
                ),
                "generated_tokens": decision["observed_generated_tokens"],
            }
        )
    audit_art = ROOT / cfg["audit"] / "summary/artifacts"
    archived = {
        r["question_id"]: r
        for part in ("gate", "offset")
        for r in pilot.rows(audit_art / f"{part}-selected.jsonl")
    }
    evidence = {
        "scope": "descriptive_reused_development_not_calibration",
        "report_sha256": file_sha256(root / "report.json"),
        "bank_fingerprint": report["bank_fingerprint"],
        "replay_fingerprint": report["replay_fingerprint"],
        "interpretation_correct_candidates": sum(s["interpretation_correct"] for s in scored),
        "greedy_archived_exact_generated_ids": sum(
            g["generated_ids"] == archived[refs[qid]["original_question_id"]]["generated_ids"]
            for qid, g in greedy.items()
        ),
        "analysis_sources_sha256": {
            name: file_sha256(ROOT / name)
            for name in (
                "scripts/analyze_context_sample_bank_pilot.py",
                "scripts/analyze_context_arithmetic_result.py",
                "scripts/analyze_operator_binding_result.py",
            )
        },
        "by_panel": {
            p: classify([d["trials"] for d in details.values() if d["panel"] == p])
            for p in pilot.PANELS
        },
        "questions": list(details.values()),
    }
    write_json(output, evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=pilot.DEFAULT)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/context-sample-bank-pilot/v1/analysis.json"
    )
    args = parser.parse_args()
    result = analyze(args.config, args.output)
    print(pilot.canonical_json({"event": "context_pilot_analysis_passed", **result["by_panel"]}))


if __name__ == "__main__":
    main()
