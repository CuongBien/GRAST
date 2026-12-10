"""Separate observed role binding, equation preservation and arithmetic on an audited gate."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.operator_binding.data import TRAIN_FORMS, Corpus
from llm_scratch.operator_binding.runner import INTERPRETATION
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "balanced_output_common", ROOT / "scripts/analyze_balanced_arithmetic_result.py"
)
COMMON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMMON)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def annotate(predictions, references):
    base = COMMON.annotate(predictions, references)
    refs = {r["question_id"]: r for r in references}
    ps = {r["question_id"]: r for r in predictions}
    for r in base:
        ref, p = refs[r["question_id"]], ps[r["question_id"]]
        match = INTERPRETATION.match(p["generated_text"].split("</think>", 1)[0])
        a, b = ref["operands"]
        parsed = None if match is None else (match[1], int(match[2]), int(match[3]))
        r.update(
            interpretation_present=parsed is not None,
            interpretation_correct=parsed == (ref["operator"], a, b),
            interpretation_operator_correct=parsed is not None and parsed[0] == ref["operator"],
            interpretation_ordered_roles_correct=parsed is not None and parsed[1:] == (a, b),
            interpretation_roles_reversed=parsed is not None and a != b and parsed[1:] == (b, a),
        )
        equation = COMMON.EQUATION.search(p["generated_text"])
        r["subtraction_R1_reversed"] = bool(
            equation
            and ref["operator"] == "-"
            and equation[2] == "-"
            and (int(equation[1]), int(equation[3])) == (b, a)
        )
        if (
            p["interpretation_present"] != r["interpretation_present"]
            or p["interpretation_correct"] != r["interpretation_correct"]
        ):
            raise ValueError("Independent interpretation parser disagrees with archived flags")
    return base


def stats(values):
    return COMMON.stats(values) | {
        k: sum(r[k] for r in values)
        for k in (
            "interpretation_present",
            "interpretation_correct",
            "interpretation_operator_correct",
            "interpretation_ordered_roles_correct",
            "interpretation_roles_reversed",
            "subtraction_R1_reversed",
        )
    }


def field_pairs(predictions, references):
    ref = {r["question_id"]: r for r in references}
    index = {
        (
            tuple(ref[p["question_id"]]["operands"]),
            ref[p["question_id"]]["operator"],
            ref[p["question_id"]]["template"],
        ): p
        for p in predictions
    }
    result = {}
    for op in ("+", "-"):
        comparisons = []
        for (operands, operator, form), left in index.items():
            if operator != op or not form.startswith("fields_") or not form.endswith("_lr"):
                continue
            right = index[(operands, op, form[:-2] + "rl")]
            comparisons.append((left, right))
        result[op] = {
            "paired_context_trials": len(comparisons),
            "both_interpretations_correct": sum(
                a["interpretation_correct"] and b["interpretation_correct"] for a, b in comparisons
            ),
            "same_extracted_final": sum(
                a["predicted_answer"] == b["predicted_answer"]
                and a["format_valid"]
                and b["format_valid"]
                for a, b in comparisons
            ),
            "both_finals_correct": sum(a["correct"] and b["correct"] for a, b in comparisons),
            "lr_correct_rl_wrong": sum(a["correct"] and not b["correct"] for a, b in comparisons),
            "lr_wrong_rl_correct": sum(not a["correct"] and b["correct"] for a, b in comparisons),
        }
    return result


def persistent_errors(predictions, references):
    ref = {r["question_id"]: r for r in references}
    grouped = {}
    for p in predictions:
        r = ref[p["question_id"]]
        if r["template"] in TRAIN_FORMS:
            grouped.setdefault((tuple(r["operands"]), r["operator"]), []).append(p)
    if any(len(v) != len(TRAIN_FORMS) for v in grouped.values()):
        raise ValueError("Every trained form must appear for each expression")
    return [
        {
            "operands": list(ab),
            "operator": op,
            "forms": len(v),
            "wrong_finals": sum(not p["correct"] for p in v),
            "correct_interpretations": sum(p["interpretation_correct"] for p in v),
            "wrong_final_distribution": dict(
                Counter(
                    "<unparsed>" if p["predicted_answer"] is None else p["predicted_answer"]
                    for p in v
                    if not p["correct"]
                )
            ),
        }
        for (ab, op), v in sorted(grouped.items())
        if sum(not p["correct"] for p in v) >= 14
    ]


def analyze(audit_root, prepared, output, review_date):
    audit_root = Path(audit_root)
    receipt = read(audit_root / "audit.json")
    if not receipt["source_recipe_data_and_implementation_verified"]:
        raise ValueError("Complete result audit first")
    art = audit_root / "summary/artifacts"
    codec = ByteBPETokenizer.load(art / "tokenizer")
    gate = Corpus(prepared, "gate", codec)
    offset = Corpus(prepared, "offset_gate", codec)
    if gate.meta["fingerprint"] != receipt["dataset_fingerprint"]:
        raise ValueError("Analysis and audited dataset differ")
    analyses, predictions, annotations = {}, {}, {}
    for name, corpus in (("gate", gate), ("offset", offset)):
        analyses[name], predictions[name], annotations[name] = {}, {}, {}
        for label in ("baseline", "selected"):
            ps = rows(art / f"{name}-{label}.jsonl")
            annotated = annotate(ps, corpus.examples)
            predictions[name][label], annotations[name][label] = ps, annotated
            analyses[name][label] = {
                "overall": stats(annotated),
                "by_template_and_operator": {
                    form: {
                        op: stats(
                            [r for r in annotated if r["template"] == form and r["operator"] == op]
                        )
                        for op in ("+", "-")
                    }
                    for form in sorted({r["template"] for r in annotated})
                },
            }
            if name == "gate":
                analyses[name][label].update(
                    trained_forms=stats([r for r in annotated if r["template"] in TRAIN_FORMS]),
                    new_role_forms=stats(
                        [r for r in annotated if r["template"] not in TRAIN_FORMS]
                    ),
                    field_order_pairs=field_pairs(ps, corpus.examples),
                    persistent_trained_expression_errors=persistent_errors(ps, corpus.examples),
                )
    refs = {r["question_id"]: r for r in gate.examples}
    selected = {p["question_id"]: p for p in predictions["gate"]["selected"]}
    baseline = {p["question_id"]: p for p in predictions["gate"]["baseline"]}
    annotated = {r["question_id"]: r for r in annotations["gate"]["selected"]}
    rules = [
        (
            "trained_addition_arithmetic_failure",
            lambda r, p, a: r["operator"] == "+"
            and r["template"] == "r1"
            and not p["correct"]
            and p["interpretation_correct"]
            and a["category"] == "arithmetic_error",
        ),
        (
            "trained_subtraction_arithmetic_failure",
            lambda r, p, a: r["operator"] == "-"
            and r["template"] == "r1"
            and not p["correct"]
            and p["interpretation_correct"]
            and a["category"] == "arithmetic_error",
        ),
        (
            "new_role_right_first_subtraction_reversal",
            lambda r, p, a: r["template"] == "heldout_roles_rl"
            and a["subtraction_R1_reversed"]
            and not p["correct"],
        ),
        ("correct_final_with_unverified_trace", lambda r, p, a: p["correct"] and not p["verified"]),
        (
            "regressed_from_source",
            lambda r, p, a: baseline[r["question_id"]]["correct"] and not p["correct"],
        ),
        (
            "trained_field_role_repair",
            lambda r, p, a: r["operator"] == "-"
            and r["template"] == "fields_noun_last_rl"
            and not baseline[r["question_id"]]["correct"]
            and p["correct"],
        ),
    ]
    cases = []
    used = set()
    for title, condition in rules:
        candidates = [
            qid
            for qid, p in selected.items()
            if qid not in used and condition(refs[qid], p, annotated[qid])
        ]
        if not candidates:
            raise ValueError("No evidence for curated case: " + title)
        qid = min(candidates, key=lambda q: config_digest([review_date, title, q]))
        used.add(qid)
        r = refs[qid]
        cases.append(
            {
                "kind": title,
                "question_id": qid,
                "group": r["group"],
                "question": r["prompt"],
                "logical_operands": r["operands"],
                "operator": r["operator"],
                "reference": r["final_answer"],
                "source": {
                    k: baseline[qid][k]
                    for k in ("generated_text", "predicted_answer", "correct", "verified")
                },
                "selected": {
                    k: selected[qid][k]
                    for k in (
                        "generated_text",
                        "predicted_answer",
                        "correct",
                        "verified",
                        "interpretation_correct",
                    )
                },
            }
        )
    result = {
        "schema_version": 1,
        "date": review_date,
        "status": "audited_visible_output_analysis",
        "audit_sha256": file_sha256(audit_root / "audit.json"),
        "selected_model_sha256": receipt["selected_model_sha256"],
        "dataset_fingerprint": receipt["dataset_fingerprint"],
        "analyses": analyses,
        "curated_cases": cases,
        "limits": [
            "Posthoc visible traces, not proof of internal algorithm or causal mechanism.",
            "Trained wording transfer differs from new role-family transfer.",
            "Forms and views share fact groups; context trials are correlated.",
            "Absence of the new prefix does not penalize source primary/arithmetical correctness.",
        ],
    }
    write_json(output, result)
    print(
        json.dumps(
            {
                "event": "binding_analysis_written",
                "output": str(output),
                "persistent_expression_failures": len(
                    analyses["gate"]["selected"]["persistent_trained_expression_errors"]
                ),
            }
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit-root", "prepared", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--review-date", default="2026-12-05")
    a = p.parse_args()
    analyze(a.audit_root, a.prepared, a.output, a.review_date)
