"""Describe visible decimal-stage errors, casing invariance and offset regressions after audit."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

from llm_scratch.context_arithmetic.data import Corpus
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.operator_binding.runner import INTERPRETATION
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "binding_output_common", ROOT / "scripts/analyze_operator_binding_result.py"
)
COMMON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMMON)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def stage_parts(body, op):
    names = (
        ["A digits"]
        + (["Order"] if op == "-" else [])
        + ["S"]
        + (["H digits"] if op == "-" else [])
        + (["U0", "T0"] if op == "-" else ["U", "T"])
        + ["C", "Digits", "R1"]
    )
    pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, names)) + r")\s*=")
    matches = list(pattern.finditer(body))
    parts = {}
    for i, m in enumerate(matches):
        if m[1] in parts:
            return names, parts, "duplicate_stage"
        parts[m[1]] = body[
            m.start() : matches[i + 1].start() if i + 1 < len(matches) else len(body)
        ].split()
    if [m[1] for m in matches] != names:
        return names, parts, "missing_or_reordered_stage"
    return names, parts, None


def visible_stages(prediction, ref):
    trace = prediction["generated_text"].split("</think>", 1)[0]
    prefix = INTERPRETATION.match(trace)
    body = trace[prefix.end() :] if prefix else trace
    if "A digits" not in body:
        return {"style": "legacy_or_other", "first_difference": None}
    names, expected, _ = stage_parts(ref["bridge_body"], ref["operator"])
    _, actual, layout = stage_parts(body, ref["operator"])
    for name in names:
        if actual.get(name) != expected[name]:
            return {"style": "context", "first_difference": name}
    if layout or body.split() != ref["bridge_body"].split():
        return {"style": "context", "first_difference": layout or "extra_or_noncanonical_format"}
    return {
        "style": "context",
        "first_difference": None if prediction["correct"] else "native_final",
    }


def changes(old, new):
    a = {p["question_id"]: p for p in old}
    b = {p["question_id"]: p for p in new}
    if len(a) != len(old) or a.keys() != b.keys() or len(b) != len(new):
        raise ValueError("Paired question identities differ")
    return {
        "questions": len(a),
        "both_correct": sum(a[q]["correct"] and b[q]["correct"] for q in a),
        "newly_correct": sum(not a[q]["correct"] and b[q]["correct"] for q in a),
        "regressed": sum(a[q]["correct"] and not b[q]["correct"] for q in a),
        "both_wrong": sum(not a[q]["correct"] and not b[q]["correct"] for q in a),
    }


def casing_pairs(predictions, references):
    refs = {r["question_id"]: r for r in references}
    index = {
        (
            tuple(refs[p["question_id"]]["operands"]),
            refs[p["question_id"]]["operator"],
            refs[p["question_id"]]["template"],
        ): p
        for p in predictions
    }
    pairs = []
    for (ab, op, form), a in index.items():
        if form not in ("fields_noun_first_lr", "fields_noun_first_rl"):
            continue
        b = index[(ab, op, "lower_" + form)]
        if a["question"].replace("Left operand", "left operand") != b["question"]:
            raise ValueError("Case pair changes more than the label")
        pairs.append((a, b))
    return {
        "paired_context_trials": len(pairs),
        "uppercase_interpretation_correct": sum(a["interpretation_correct"] for a, b in pairs),
        "lowercase_interpretation_correct": sum(b["interpretation_correct"] for a, b in pairs),
        "uppercase_final_correct": sum(a["correct"] for a, b in pairs),
        "lowercase_final_correct": sum(b["correct"] for a, b in pairs),
        "same_extracted_final": sum(
            a["predicted_answer"] == b["predicted_answer"]
            and a["format_valid"]
            and b["format_valid"]
            for a, b in pairs
        ),
        "exact_generated_ids": sum(a["generated_ids"] == b["generated_ids"] for a, b in pairs),
    }


def analyze(audit_root, prepared, output, review_date):
    audit_root = Path(audit_root)
    receipt = read(audit_root / "audit.json")
    art = audit_root / "summary/artifacts"
    if not receipt["source_recipe_data_and_implementation_verified"]:
        raise ValueError("Complete the result audit first")
    codec = ByteBPETokenizer.load(art / "tokenizer")
    corpora = {p: Corpus(prepared, p, codec) for p in ("gate", "offset_gate")}
    if corpora["gate"].meta["fingerprint"] != receipt["dataset_fingerprint"]:
        raise ValueError("Analysis data differs")
    data = {}
    analyses = {}
    for name, part in (("gate", "gate"), ("offset", "offset_gate")):
        refs = corpora[part].examples
        refmap = {r["question_id"]: r for r in refs}
        data[name] = {}
        analyses[name] = {}
        for label in ("baseline", "selected"):
            ps = rows(art / f"{name}-{label}.jsonl")
            data[name][label] = ps
            annotated = COMMON.annotate(ps, refs)
            stages = [visible_stages(p, refmap[p["question_id"]]) for p in ps]
            a = {
                "overall": COMMON.stats(annotated),
                "by_operator": {
                    op: COMMON.stats([r for r in annotated if r["operator"] == op])
                    for op in ("+", "-")
                },
                "by_template_and_operator": {
                    form: {
                        op: COMMON.stats(
                            [r for r in annotated if r["template"] == form and r["operator"] == op]
                        )
                        for op in ("+", "-")
                    }
                    for form in sorted({r["template"] for r in annotated})
                },
                "trace_style_counts": dict(Counter(s["style"] for s in stages)),
                "first_visible_context_difference": dict(
                    Counter(
                        s["first_difference"] or "no_visible_difference"
                        for s in stages
                        if s["style"] == "context"
                    )
                ),
            }
            if name == "gate":
                a["casing_pairs"] = casing_pairs(ps, refs)
            analyses[name][label] = a
        analyses[name]["paired_changes"] = changes(data[name]["baseline"], data[name]["selected"])
        analyses[name]["paired_changes_by_operator"] = {
            op: changes(
                [p for p in data[name]["baseline"] if refmap[p["question_id"]]["operator"] == op],
                [p for p in data[name]["selected"] if refmap[p["question_id"]]["operator"] == op],
            )
            for op in ("+", "-")
        }
    refs = {r["question_id"]: r for r in corpora["gate"].examples}
    selected = {p["question_id"]: p for p in data["gate"]["selected"]}
    baseline = {p["question_id"]: p for p in data["gate"]["baseline"]}
    previous = read(ROOT / "experiments/operator_binding_analysis_20261205.json")["analyses"][
        "gate"
    ]["selected"]["persistent_trained_expression_errors"]
    repaired = []
    for case in previous:
        ids = [
            q
            for q, r in refs.items()
            if r["operands"] == case["operands"] and r["operator"] == case["operator"]
        ]
        if len(ids) != 12:
            raise ValueError("Expected every main-gate form for the old failure expression")
        repaired.append(
            {
                "operands": case["operands"],
                "operator": case["operator"],
                "current_forms": len(ids),
                "source_correct": sum(baseline[q]["correct"] for q in ids),
                "selected_correct": sum(selected[q]["correct"] for q in ids),
                "selected_verified": sum(selected[q]["verified"] for q in ids),
            }
        )
    offset_refs = {r["question_id"]: r for r in corpora["offset_gate"].examples}
    offset_old = {p["question_id"]: p for p in data["offset"]["baseline"]}
    offset_new = {p["question_id"]: p for p in data["offset"]["selected"]}
    cases = []

    def save_case(kind, q, ref, old, new):
        cases.append(
            {
                "kind": kind,
                "question_id": q,
                "question": ref["prompt"],
                "logical_operands": ref["operands"],
                "operator": ref["operator"],
                "reference": ref["final_answer"],
                "source": {
                    k: old[k] for k in ("generated_text", "predicted_answer", "correct", "verified")
                },
                "selected": {
                    k: new[k]
                    for k in (
                        "generated_text",
                        "predicted_answer",
                        "correct",
                        "verified",
                        "interpretation_correct",
                    )
                },
                "visible_stages": visible_stages(new, ref),
            }
        )

    wrong = sorted(
        [q for q, p in selected.items() if not p["correct"]],
        key=lambda q: config_digest([review_date, "wrong", q]),
    )
    used_groups = set()
    for q in wrong:
        if refs[q]["group"] in used_groups:
            continue
        save_case("wrong_final_distinct_fact", q, refs[q], baseline[q], selected[q])
        used_groups.add(refs[q]["group"])
        if len(used_groups) == 4:
            break
    regression = [q for q, p in offset_new.items() if offset_old[q]["correct"] and not p["correct"]]
    for q in sorted(regression, key=lambda q: config_digest([review_date, "offset", q]))[:2]:
        save_case("offset_regression", q, offset_refs[q], offset_old[q], offset_new[q])
    noncanonical = [q for q, p in selected.items() if p["correct"] and not p["verified"]]
    if noncanonical:
        q = min(noncanonical, key=lambda q: config_digest([review_date, "noncanonical", q]))
        save_case("correct_final_unverified_trace", q, refs[q], baseline[q], selected[q])
    results = {
        "schema_version": 1,
        "date": review_date,
        "status": "audited_visible_output_analysis",
        "scope": "Reused observed development; no causal or new-heldout claim",
        "audit_sha256": file_sha256(audit_root / "audit.json"),
        "selected_model_sha256": receipt["selected_model_sha256"],
        "dataset_fingerprint": receipt["dataset_fingerprint"],
        "analyses": analyses,
        "previous_failure_expressions": repaired,
        "curated_cases": cases,
        "limits": [
            "Repeated forms/views share facts; context trials are correlated.",
            "New and old traces are accepted fairly in primary/canonical scoring.",
            "First visible differences are reference comparisons, not internal causal mechanisms.",
            "Offset regression remains material even when the predeclared main screen passes.",
        ],
    }
    write_json(output, results)
    print(
        json.dumps(
            {"event": "context_result_analysis_written", "cases": len(cases), "output": str(output)}
        ),
        flush=True,
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit-root", "prepared", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--review-date", default="2026-12-06")
    a = p.parse_args()
    analyze(a.audit_root, a.prepared, a.output, a.review_date)
