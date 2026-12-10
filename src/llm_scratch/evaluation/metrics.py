"""Ordered-bank metrics; observed coverage is not an unbiased pass@K estimator."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean

from llm_scratch.reasoning.answer_extraction import normalize_answer
from llm_scratch.reasoning.calibration import agreement_reliability
from llm_scratch.reasoning.voting import majority
from llm_scratch.research.bank_schema import PolicyObservation, integer

PROTOCOL = "ordered-prefix-question-weighted-bank-metrics-v1"


def question_mean(rows, key):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["question_id"]].append(r[key])
    return mean(mean(values) for values in grouped.values())


def evaluate_groups(groups, references, ks):
    """Return CP/stratum/seed/K cells, bin records and scorer-only trial rows.

    Invalid samples count as incorrect, abstain from plurality, and stay in the
    agreement denominator. Each seed is averaged within its question, then each
    question gets equal weight. All source Cartesian grids must be complete.
    """
    if not groups or any(type(g) is not PolicyObservation for g in groups):
        raise ValueError("Benchmark requires immutable source observations")
    if (
        not ks
        or list(ks) != sorted(set(ks))
        or any(not integer(k, 1, 16) for k in ks)
        or max(ks) > min(len(g.candidates) for g in groups)
    ):
        raise ValueError("Invalid K grid or bank too short")
    qids, cps, seeds = (
        {g.question_id for g in groups},
        {g.checkpoint_id for g in groups},
        {g.trial_seed for g in groups},
    )
    identities = {(g.checkpoint_id, g.question_id, g.trial_seed) for g in groups}
    if len(identities) != len(groups) or len(groups) != len(qids) * len(cps) * len(seeds):
        raise ValueError("Benchmark needs a complete distinct checkpoint-question-seed grid")
    if set(references) != qids or any(
        not isinstance(a, str) or normalize_answer(a) != a for a in references.values()
    ):
        raise ValueError("References must exactly cover canonical source questions")
    descriptions = {}
    for g in groups:
        pair = g.question, g.difficulty
        if g.question_id in descriptions and descriptions[g.question_id] != pair:
            raise ValueError("Question text/difficulty changed across factors")
        descriptions[g.question_id] = pair
    trials = []
    for g in groups:
        for k in ks:
            prefix = g.prefix(k)
            vote = majority(prefix)  # No references enter aggregation.
            matches = [
                c.answer_valid and c.extracted_answer == references[g.question_id]
                for c in prefix.candidates
            ]
            trials.append(
                {
                    "checkpoint_id": g.checkpoint_id,
                    "question_id": g.question_id,
                    "difficulty": g.difficulty,
                    "trial_seed": g.trial_seed,
                    "k": k,
                    "draws": k,
                    "prediction": vote.answer,
                    "reference": references[g.question_id],
                    "correct": vote.answer is not None and vote.answer == references[g.question_id],
                    "agreement": vote.share,
                    "covered": any(matches),
                    "first_correct": matches[0],
                    "candidate_correct_fraction": mean(matches),
                    "correct_candidates": sum(matches),
                    "valid_answer_fraction": mean(c.answer_valid for c in prefix.candidates),
                    "format_valid_fraction": mean(c.format_valid for c in prefix.candidates),
                    "eos_fraction": mean(c.finish_reason == "eos" for c in prefix.candidates),
                    "abstained": vote.answer is None,
                    "consumed_prefix_tokens": sum(c.token_count for c in prefix.candidates),
                }
            )
    cells, bin_rows = [], []
    for cp in sorted(cps):
        for difficulty in [None, *sorted({g.difficulty for g in groups})]:
            for seed in [None, *sorted(seeds)]:
                for k in ks:
                    selected = [
                        r
                        for r in trials
                        if r["checkpoint_id"] == cp
                        and r["k"] == k
                        and (difficulty is None or r["difficulty"] == difficulty)
                        and (seed is None or r["trial_seed"] == seed)
                    ]
                    rel = agreement_reliability(selected, [i / 10 for i in range(11)])
                    logs = [
                        r
                        | {
                            "logloss": -math.log(
                                max(1e-15, r["agreement"] if r["correct"] else 1 - r["agreement"])
                            )
                        }
                        for r in selected
                    ]
                    dimensions = {
                        "checkpoint_id": cp,
                        "scope": "overall" if difficulty is None else "difficulty",
                        "difficulty": difficulty,
                        "seed_scope": "mean_over_seeds" if seed is None else "single_seed",
                        "trial_seed": seed,
                        "k": k,
                    }
                    cell = {
                        **dimensions,
                        "unique_questions": len({r["question_id"] for r in selected}),
                        "question_seed_trials": len(selected),
                        "candidate_observations": len(selected) * k,
                        "correct_candidates": sum(r["correct_candidates"] for r in selected),
                        "sampled_at_1_accuracy": question_mean(selected, "first_correct"),
                        "candidate_accuracy_at_k": question_mean(
                            selected, "candidate_correct_fraction"
                        ),
                        "coverage_at_k": question_mean(selected, "covered"),
                        "majority_accuracy_at_k": question_mean(selected, "correct"),
                        "mean_agreement": rel["mean_agreement"],
                        "raw_agreement_ece": rel["raw_agreement_ece"],
                        "raw_agreement_brier": rel["raw_agreement_brier"],
                        "raw_agreement_log_loss": question_mean(logs, "logloss"),
                        "correctness_classes": rel["correctness_classes"],
                        "discrimination_status": rel["discrimination_status"],
                        "calibration_status": "uncalibrated_descriptive_single_outcome"
                        if rel["correctness_classes"] == 1
                        else "uncalibrated_descriptive_two_outcome",
                        "calibrated_ece": None,
                        "calibrated_brier": None,
                        "calibrated_status": "not_available_no_model_artifact",
                        "valid_answer_rate": question_mean(selected, "valid_answer_fraction"),
                        "format_valid_rate": question_mean(selected, "format_valid_fraction"),
                        "eos_rate": question_mean(selected, "eos_fraction"),
                        "abstention_rate": question_mean(selected, "abstained"),
                        "mean_consumed_prefix_tokens": question_mean(
                            selected, "consumed_prefix_tokens"
                        ),
                    }
                    cells.append(cell)
                    bin_rows.extend(dimensions | b for b in rel["bins"])
    return {"cells": cells, "bins": bin_rows, "trials": trials}
