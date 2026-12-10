"""Retrospective finite-bank modal stability, paired errors and prefix ablations."""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

from llm_scratch.evaluation.metrics import evaluate_groups, question_mean
from llm_scratch.reasoning.voting import majority

PROTOCOL = "wp10-2-modal-errors-paired-ablation-v1"


def distribution_path(group, ks):
    """Gold-free description of a finite bank; NEVER a deployable stopping policy.

    Stability deliberately inspects every future prefix through max(ks). Invalid
    contributes one entropy category but cannot win or add a valid answer class.
    """
    n = max(ks)
    votes = [majority(group.prefix(k)) for k in range(1, n + 1)]
    rows, previous, previous_counts = [], 0, set()
    for k in ks:
        prefix = group.prefix(k)
        counts = Counter(c.extracted_answer for c in prefix.candidates if c.answer_valid)
        invalid = k - sum(counts.values())
        frequencies = list(counts.values()) + ([invalid] if invalid else [])
        entropy = -math.fsum((v / k) * math.log(v / k) for v in frequencies)
        ordered = sorted(counts.values(), reverse=True) + [0, 0]
        novel = set(counts) - previous_counts
        rows.append(
            {
                "checkpoint_id": group.checkpoint_id,
                "question_id": group.question_id,
                "difficulty": group.difficulty,
                "trial_seed": group.trial_seed,
                "k": k,
                "observed_max_k": n,
                "prediction": votes[k - 1].answer,
                "modal_share": votes[k - 1].share,
                "modal_margin": (ordered[0] - ordered[1]) / k,
                "unique_valid_answers": len(counts),
                "invalid_fraction": invalid / k,
                "entropy_nats_including_invalid": entropy,
                "normalized_entropy_including_invalid": entropy / math.log(k) if k > 1 else 0,
                "previous_k": previous,
                "new_unique_answers": len(novel),
                "new_unique_answers_per_added_draw": len(novel) / (k - previous),
                "novel_answer_draw_fraction": sum(
                    c.answer_valid and c.extracted_answer not in previous_counts
                    for c in group.candidates[previous:k]
                )
                / (k - previous),
                "winner_changed_from_previous": votes[k - 1].answer != votes[previous - 1].answer
                if previous
                else None,
                "winner_stable_through_observed_max": votes[k - 1].answer is not None
                and all(v.answer == votes[k - 1].answer for v in votes[k - 1 :]),
            }
        )
        previous, previous_counts = k, set(counts)
    return rows


def scopes(rows):
    yield "overall", None, rows
    for difficulty in sorted({r["difficulty"] for r in rows}):
        yield "difficulty", difficulty, [r for r in rows if r["difficulty"] == difficulty]


def pair_summary(rows):
    """Symmetric binary-error phi; constants are undefined, including all wrong."""
    p1 = question_mean(rows, "error_a")
    p2 = question_mean(rows, "error_b")
    p11 = question_mean(rows, "both_wrong")
    variance = p1 * (1 - p1) * p2 * (1 - p2)
    return {
        "unique_questions": len({r["question_id"] for r in rows}),
        "paired_trials": len(rows),
        "error_rate_a": p1,
        "error_rate_b": p2,
        "joint_error_rate": p11,
        "same_wrong_answer_rate": question_mean(rows, "same_wrong"),
        "same_valid_answer_rate": question_mean(rows, "same_valid"),
        "error_covariance": p11 - p1 * p2,
        "error_phi": max(-1.0, min(1.0, (p11 - p1 * p2) / math.sqrt(variance)))
        if variance > 0
        else None,
        "error_phi_status": "descriptive_across_questions"
        if variance > 0
        else "undefined_constant_error_indicator",
    }


def error_row(qid, difficulty, a, b, reference):
    ea, eb = a != reference, b != reference
    return {
        "question_id": qid,
        "difficulty": difficulty,
        "error_a": ea,
        "error_b": eb,
        "both_wrong": ea and eb,
        "same_wrong": a is not None and a == b and ea,
        "same_valid": a is not None and a == b,
    }


def paired_deltas(left, right):
    """Question/seed matched right-minus-left; repeated seeds are not replicates."""

    def keys(r):
        return r["question_id"], r["trial_seed"]

    a, b = {keys(r): r for r in left}, {keys(r): r for r in right}
    if len(a) != len(left) or len(b) != len(right) or not a or set(a) != set(b):
        raise ValueError("Ablation requires a complete matched question-seed grid")
    rows = []
    for key, x in a.items():
        y = b[key]
        if (x["reference"], x["difficulty"]) != (y["reference"], y["difficulty"]):
            raise ValueError("Ablation references/strata changed across factors")
        rows.append(
            {
                "question_id": key[0],
                "difficulty": x["difficulty"],
                "majority_accuracy_delta": int(y["correct"]) - int(x["correct"]),
                "coverage_delta": int(y["covered"]) - int(x["covered"]),
                "candidate_accuracy_delta": y["candidate_correct_fraction"]
                - x["candidate_correct_fraction"],
                "prefix_tokens_delta": y["consumed_prefix_tokens"] - x["consumed_prefix_tokens"],
                "newly_covered_rate": y["covered"] and not x["covered"],
                "gained_majority_rate": y["correct"] and not x["correct"],
                "lost_majority_rate": x["correct"] and not y["correct"],
            }
        )
    return [
        {
            "scope": scope,
            "difficulty": difficulty,
            "unique_questions": len({r["question_id"] for r in selected}),
            "paired_trials": len(selected),
            **{
                key: question_mean(selected, key)
                for key in rows[0]
                if key not in {"question_id", "difficulty"}
            },
        }
        for scope, difficulty, selected in scopes(rows)
    ]


def analyze_groups(groups, references, ks):
    benchmark = evaluate_groups(groups, references, ks)  # Also validates the source grid.
    if len({len(g.candidates) for g in groups}) != 1:
        raise ValueError("Modal analysis requires an equal observed candidate budget")
    paths, cells, pairs, ablations = [], [], [], []
    for g in groups:
        for r in distribution_path(g, ks):
            r["modal_correct"] = (
                r["prediction"] is not None and r["prediction"] == references[g.question_id]
            )
            r["stable_wrong"] = r["winner_stable_through_observed_max"] and not r["modal_correct"]
            paths.append(r)
    for cp in sorted({g.checkpoint_id for g in groups}):
        cp_paths = [r for r in paths if r["checkpoint_id"] == cp]
        cp_groups = [g for g in groups if g.checkpoint_id == cp]
        for k in ks:
            for scope, difficulty, selected in scopes([r for r in cp_paths if r["k"] == k]):
                cell = {
                    "checkpoint_id": cp,
                    "scope": scope,
                    "difficulty": difficulty,
                    "k": k,
                    "observed_max_k": max(ks),
                    "unique_questions": len({r["question_id"] for r in selected}),
                    "question_seed_trials": len(selected),
                }
                for key in selected[0]:
                    if key in {
                        "checkpoint_id",
                        "question_id",
                        "difficulty",
                        "trial_seed",
                        "k",
                        "observed_max_k",
                        "prediction",
                        "previous_k",
                    }:
                        continue
                    cell[key] = (
                        question_mean(selected, key) if selected[0][key] is not None else None
                    )
                cells.append(cell)
        for i, j in combinations(range(max(ks)), 2):
            rows = []
            for g in cp_groups:
                a, b = g.candidates[i], g.candidates[j]
                rows.append(
                    error_row(
                        g.question_id,
                        g.difficulty,
                        a.extracted_answer if a.answer_valid else None,
                        b.extracted_answer if b.answer_valid else None,
                        references[g.question_id],
                    )
                )
            for scope, difficulty, selected in scopes(rows):
                pairs.append(
                    {
                        "checkpoint_id": cp,
                        "axis": "candidate_position",
                        "scope": scope,
                        "difficulty": difficulty,
                        "k": max(ks),
                        "left": i,
                        "right": j,
                        **pair_summary(selected),
                    }
                )
        seeds = sorted({g.trial_seed for g in cp_groups})
        for k in ks:
            for sa, sb in combinations(seeds, 2):
                left = {
                    r["question_id"]: r for r in cp_paths if r["k"] == k and r["trial_seed"] == sa
                }
                right = {
                    r["question_id"]: r for r in cp_paths if r["k"] == k and r["trial_seed"] == sb
                }
                rows = [
                    error_row(
                        q, a["difficulty"], a["prediction"], right[q]["prediction"], references[q]
                    )
                    for q, a in left.items()
                ]
                for scope, difficulty, selected in scopes(rows):
                    pairs.append(
                        {
                            "checkpoint_id": cp,
                            "axis": "trial_seed",
                            "scope": scope,
                            "difficulty": difficulty,
                            "k": k,
                            "left": sa,
                            "right": sb,
                            **pair_summary(selected),
                        }
                    )
        contrasts = sorted({(ks[0], k) for k in ks[1:]} | set(zip(ks, ks[1:], strict=False)))
        for a, b in contrasts:
            left = [r for r in benchmark["trials"] if r["checkpoint_id"] == cp and r["k"] == a]
            right = [r for r in benchmark["trials"] if r["checkpoint_id"] == cp and r["k"] == b]
            ablations.extend(
                {"checkpoint_id": cp, "left_k": a, "right_k": b, **r}
                for r in paired_deltas(left, right)
            )
    return {
        "modal_cells": cells,
        "modal_trials": paths,
        "error_pairs": pairs,
        "k_ablations": ablations,
        "benchmark_trials": benchmark["trials"],
    }


def factor_ablations(entries, ks):
    """Audit every prospective pair; compute deltas only when one factor changes."""
    audit, contrasts = [], []
    for a, b in combinations(entries, 2):
        da, db = a["descriptor"], b["descriptor"]
        changed = [k for k in ("checkpoint_sha256", "temperature") if da[k] != db[k]]
        controls = sorted(
            k
            for k in set(da["controls"]) | set(db["controls"])
            if da["controls"].get(k) != db["controls"].get(k)
        )
        status = (
            "controlled" if len(changed) == 1 and not controls else "rejected_uncontrolled_pair"
        )
        identity = {
            "left_collection": da["collection_id"],
            "left_checkpoint": da["checkpoint_id"],
            "right_collection": db["collection_id"],
            "right_checkpoint": db["checkpoint_id"],
            "factor": changed[0] if len(changed) == 1 else None,
        }
        audit.append(
            {**identity, "changed_factors": changed, "changed_controls": controls, "status": status}
        )
        if status != "controlled":
            continue
        for k in ks:
            contrasts.extend(
                {**identity, "k": k, **r}
                for r in paired_deltas(
                    [r for r in a["trials"] if r["k"] == k], [r for r in b["trials"] if r["k"] == k]
                )
            )
    return audit, contrasts
