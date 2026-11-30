"""Scorer-only illustrative failures and exact checks of literal arithmetic steps."""

from __future__ import annotations

import re
from fractions import Fraction

from llm_scratch.evaluation.metrics import evaluate_groups
from llm_scratch.reasoning.voting import majority
from llm_scratch.utils.config import config_digest

NUMBER = r"[+-]?\d+(?:\.\d+)?"
STEP = re.compile(
    rf"\bR(\d+)\s*=\s*({NUMBER})\s*([+*/-])\s*({NUMBER})\s*=\s*({NUMBER})(?![\w]|\.\d)"
)


def audit_literal_steps(text):
    """Never evaluate model text as code; unparsed reasoning remains unverified."""
    rows = []
    for match in STEP.finditer(text):
        label, a, op, b, stated = match.groups()
        left, right, claimed = Fraction(a), Fraction(b), Fraction(stated)
        if op == "/" and right == 0:
            computed = None
        elif op == "+":
            computed = left + right
        elif op == "-":
            computed = left - right
        elif op == "*":
            computed = left * right
        else:
            computed = left / right
        rows.append(
            {
                "step": f"R{label}",
                "literal": match.group(),
                "operator": op,
                "computed_exact": str(computed) if computed is not None else None,
                "stated_exact": str(claimed),
                "correct": computed == claimed,
            }
        )
    return {
        "scope": "literal_binary_steps_only_not_semantic_faithfulness",
        "parsed_steps": rows,
        "all_parsed_steps_correct": all(r["correct"] for r in rows) if rows else None,
        "status": "no_literal_steps_parsed"
        if not rows
        else (
            "local_arithmetic_inconsistency"
            if any(not r["correct"] for r in rows)
            else "parsed_steps_consistent_final_answer_still_requires_gold"
        ),
    }


def select_failures(groups, references, *, k=16, minimum=5, seed=42):
    """Post-hoc error reporting; no policy, threshold or training recipe is selected."""
    evaluate_groups(groups, references, [k])
    if len({g.checkpoint_id for g in groups}) != 1:
        raise ValueError("Failure report requires one declared checkpoint")
    first_seed = min(g.trial_seed for g in groups)
    eligible = {}
    for g in groups:
        if g.trial_seed != first_seed:
            continue
        vote = majority(g.prefix(k))  # Gold is attached only after the vote.
        if vote.answer is not None and vote.answer != references[g.question_id]:
            eligible.setdefault(g.difficulty, []).append((g, vote))
    for pool in eligible.values():
        pool.sort(
            key=lambda item: config_digest([seed, "wp10.4-error-case-v1", item[0].question_id])
        )
    chosen = []
    while len(chosen) < minimum:
        advanced = False
        for difficulty in sorted(eligible):
            if eligible[difficulty] and len(chosen) < minimum:
                chosen.append(eligible[difficulty].pop(0))
                advanced = True
        if not advanced:
            raise ValueError("Insufficient distinct nonabstaining failures; do not fabricate cases")
    rows = []
    for g, vote in chosen:
        c = g.candidates[vote.representative_index]
        rows.append(
            {
                "question_id": g.question_id,
                "question": g.question,
                "difficulty": g.difficulty,
                "checkpoint_id": g.checkpoint_id,
                "trial_seed": g.trial_seed,
                "k": k,
                "prediction": vote.answer,
                "reference": references[g.question_id],
                "vote_share": vote.share,
                "top_votes": vote.top_votes,
                "correct_candidates_in_prefix": sum(
                    x.answer_valid and x.extracted_answer == references[g.question_id]
                    for x in g.candidates[:k]
                ),
                "representative_candidate_index": c.candidate_index,
                "representative_text": c.generated_text,
                "representative_token_ids_sha256": config_digest(list(c.generated_ids)),
                "representative_format_valid": c.format_valid,
                "trace_audit": audit_literal_steps(c.generated_text),
                "interpretation": (
                    "Observed wrong plurality with an illustrative literal trace audit; "
                    "not a causal explanation of model internals."
                ),
            }
        )
    return rows
