"""Localize visible prompt/operation/arithmetic failures in an already audited run."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from llm_scratch.balanced_arithmetic.data import Corpus
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.utils.io import write_json

EQUATION = re.compile(r"R1\s*=\s*(-?\d+)\s*([+-])\s*(-?\d+)\s*=\s*(-?\d+)")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def annotate(predictions, references):
    refs = {r["question_id"]: r for r in references}
    if (
        len(refs) != len(references)
        or len(predictions) != len(refs)
        or {r["question_id"] for r in predictions} != refs.keys()
    ):
        raise ValueError("Analyze every reference exactly once")
    result = []
    for p in predictions:
        ref = refs[p["question_id"]]
        a, b = ref["operands"]
        text = p["generated_text"]
        match = EQUATION.search(text)
        ordered = values = operator = arithmetic = False
        if match:
            x, op, y, z = match.groups()
            x, y, z = map(int, (x, y, z))
            ordered = (x, y) == (a, b)
            operator = op == ref["operator"]
            values = (sorted((x, y)) == sorted((a, b))) if ref["operator"] == "+" else ordered
            arithmetic = (x + y if op == "+" else x - y) == z
        category = (
            "unparsed_R1"
            if not match
            else "operator_changed"
            if not operator
            else "operands_changed"
            if not values
            else "arithmetic_error"
            if not arithmetic
            else "final_or_frame_error"
            if not p["correct"]
            else "R1_and_final_correct"
        )
        has_add = bool(re.search(r"\bC1\s*=", text))
        has_sub = bool(re.search(r"\bB1\s*=", text))
        style = (
            "mixed"
            if has_add and has_sub
            else "addition"
            if has_add
            else "subtraction"
            if has_sub
            else "one_line_or_other"
        )
        result.append(
            {
                "question_id": p["question_id"],
                "operator": ref["operator"],
                "template": ref["template"],
                "regime": ref["regime"],
                "correct": p["correct"],
                "verified": p["verified"],
                "category": category,
                "column_style": style,
                "operator_preserved": operator,
                "operand_values_preserved": values,
                "ordered_operands_preserved": ordered,
                "equation_arithmetic_correct": arithmetic,
                "opposite_column_style": (ref["operator"] == "+" and style == "subtraction")
                or (ref["operator"] == "-" and style == "addition"),
            }
        )
    return result


def stats(values):
    return {
        "questions": len(values),
        "correct": sum(r["correct"] for r in values),
        "verified": sum(r["verified"] for r in values),
        "operator_preserved": sum(r["operator_preserved"] for r in values),
        "operand_values_preserved": sum(r["operand_values_preserved"] for r in values),
        "opposite_column_style": sum(r["opposite_column_style"] for r in values),
        "categories_all_outputs": dict(Counter(r["category"] for r in values)),
        "categories_wrong_finals_only": dict(
            Counter(r["category"] for r in values if not r["correct"])
        ),
    }


def paired_forms(predictions, references):
    refs = {r["question_id"]: r for r in references}
    grouped = {}
    for p in predictions:
        r = refs[p["question_id"]]
        key = (r["operator"], *r["operands"])
        group = grouped.setdefault(key, {})
        if r["template"] in group:
            raise ValueError("Duplicate expression/form in paired analysis")
        group[r["template"]] = p
    forms = ("r1", "first_second", "heldout_pair", "heldout_operands")
    if any(set(group) != set(forms) for group in grouped.values()):
        raise ValueError("Paired wording analysis requires every form for the same expression")
    return {
        form: {
            op: {
                "expressions": len(groups),
                "r1_correct": sum(g["r1"]["correct"] for g in groups),
                "target_form_correct": sum(g[form]["correct"] for g in groups),
                "r1_correct_target_wrong": sum(
                    g["r1"]["correct"] and not g[form]["correct"] for g in groups
                ),
                "r1_wrong_target_correct": sum(
                    not g["r1"]["correct"] and g[form]["correct"] for g in groups
                ),
                "both_correct": sum(g["r1"]["correct"] and g[form]["correct"] for g in groups),
            }
            for op in ("+", "-")
            if (groups := [g for key, g in grouped.items() if key[0] == op])
        }
        for form in forms[1:]
    }


def analyze(audit_root, prepared, output, review_date):
    audit_root = Path(audit_root)
    art = audit_root / "summary/artifacts"
    receipt = read(audit_root / "audit.json")
    if not receipt["source_recipe_data_and_implementation_verified"]:
        raise ValueError("Complete the independent audit before analysis")
    codec = ByteBPETokenizer.load(art / "tokenizer")
    corpora = {k: Corpus(prepared, k, codec) for k in ("gate", "offset_gate")}
    if any(c.meta["fingerprint"] != receipt["dataset_fingerprint"] for c in corpora.values()):
        raise ValueError("Analysis dataset differs from audited dataset")
    analyses = {}
    predictions = {}
    references = {}
    for name, part in (("gate", "gate"), ("offset", "offset_gate")):
        refs = corpora[part].examples
        references[name] = {r["question_id"]: r for r in refs}
        analyses[name] = {}
        predictions[name] = {}
        for label in ("baseline", "selected"):
            ps = rows(art / f"{name}-{label}.jsonl")
            predictions[name][label] = {r["question_id"]: r for r in ps}
            annotated = annotate(ps, refs)
            analyses[name][label] = {
                "overall": stats(annotated),
                "by_template": {
                    form: stats([r for r in annotated if r["template"] == form])
                    for form in sorted({r["template"] for r in annotated})
                },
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
                analyses[name][label]["paired_wording_same_expression"] = paired_forms(ps, refs)
    selected = predictions["gate"]["selected"]
    baseline = predictions["gate"]["baseline"]
    refs = references["gate"]
    annotations = {
        r["question_id"]: r for r in annotate(list(selected.values()), list(refs.values()))
    }
    rules = [
        (
            "trained_addition_gain",
            lambda q: refs[q]["template"] == "r1"
            and refs[q]["operator"] == "+"
            and selected[q]["verified"]
            and not baseline[q]["correct"],
        ),
        (
            "trained_first_second_gain",
            lambda q: refs[q]["template"] == "first_second"
            and refs[q]["operator"] == "-"
            and selected[q]["verified"]
            and not baseline[q]["correct"],
        ),
        (
            "heldout_operator_misbinding",
            lambda q: refs[q]["template"] == "heldout_operands"
            and refs[q]["operator"] == "+"
            and annotations[q]["category"] == "operator_changed",
        ),
        (
            "heldout_correct_final_unverified",
            lambda q: refs[q]["template"] == "heldout_pair"
            and selected[q]["correct"]
            and not selected[q]["verified"],
        ),
        (
            "remaining_familiar_error",
            lambda q: refs[q]["template"] in ("r1", "first_second") and not selected[q]["correct"],
        ),
        (
            "heldout_subtraction_regression",
            lambda q: refs[q]["template"] == "heldout_operands"
            and refs[q]["operator"] == "-"
            and baseline[q]["correct"]
            and not selected[q]["correct"],
        ),
    ]
    cases = []
    for category, predicate in rules:
        q = next((q for q in selected if predicate(q)), None)
        if q is not None:
            cases.append(
                {
                    "category": category,
                    "question_id": q,
                    "prompt": refs[q]["prompt"],
                    "reference": refs[q]["final_answer"],
                    "baseline_output": baseline[q]["generated_text"],
                    "selected_output": selected[q]["generated_text"],
                    "selected_correct": selected[q]["correct"],
                    "selected_verified": selected[q]["verified"],
                }
            )
    result = {
        "schema_version": 1,
        "date": review_date,
        "timezone": "Asia/Bangkok",
        "scope": "posthoc_visible_output_analysis_of_frozen_development_predictions",
        "analyses": analyses,
        "curated_cases": cases,
        "limits": [
            "R1 parsing is a visible-output diagnostic, not an internal causal mechanism.",
            (
                "A correct final can coexist with an unparsed or incorrect trace; "
                "categories include correct finals."
            ),
            (
                "Addition operand commutation is semantically valid even when "
                "canonical verification is conservative."
            ),
        ],
        "analysis_script_sha256": file_sha256(Path(__file__)),
        "input_hashes": {
            str(p): file_sha256(p)
            for p in [
                audit_root / "audit.json",
                Path(prepared) / "manifest.json",
                Path(prepared) / "gate.jsonl",
                Path(prepared) / "offset_gate.jsonl",
                *sorted((art / "tokenizer").glob("*.json")),
                *sorted(art.glob("*-*.jsonl")),
            ]
        },
        "new_model_generation": False,
        "threshold_fitting": False,
        "reserved_confidence_payloads_opened": False,
    }
    write_json(output, result)
    print(
        json.dumps(
            {
                "event": "balanced_output_analysis_ready",
                "output": str(output),
                "selected_gate": analyses["gate"]["selected"]["overall"],
            }
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit-root", "prepared", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--review-date", required=True)
    a = p.parse_args()
    analyze(a.audit_root, a.prepared, a.output, a.review_date)
