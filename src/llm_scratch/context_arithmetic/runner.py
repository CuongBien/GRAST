"""Contextual SFT with source-compatible scoring and explicitly reused development gates."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from llm_scratch.arithmetic_repair.runner import run as shared_run
from llm_scratch.balanced_arithmetic.runner import RepairJob as BalancedJob
from llm_scratch.balanced_arithmetic.runner import rank
from llm_scratch.context_arithmetic.data import Corpus, trace_primitives
from llm_scratch.curriculum.evaluation import generate_validation, load_selected
from llm_scratch.digit_subtraction.runner import score as column_score
from llm_scratch.easy_recovery.runner import RecoveryJob
from llm_scratch.evaluation.pilot_metrics import extract_generated_final
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.utils.config import canonical_json
from llm_scratch.utils.io import write_json

EVENT_PREFIX = "context_arithmetic"
REPORT_NAME = "context_report.json"
INTERPRETATION = re.compile(r"^\s*Op\s*=\s*([+-]);\s*A\s*=\s*(\d+);\s*B\s*=\s*(\d+)\.\s*")


def audit_parts(parts):
    seen = set()
    for c in parts.values():
        groups = {r["group"] for r in c.unique_examples if r["task"] == "single"}
        forbidden = set(
            c.meta["train_forbidden_groups"]
            if c.partition == "train"
            else c.meta["evaluation_forbidden_groups"]
        )
        if groups & (seen | forbidden):
            raise ValueError("Context fact-group leakage")
        seen |= groups
        if len({r["question_id"] for r in c.unique_examples}) != len(c.unique_examples):
            raise ValueError("Duplicate context IDs")
    if "train" in parts:
        c = parts["train"]
        if set().union(*(trace_primitives(r) for r in c.unique_examples)) & set(
            c.meta["legacy_confidence_groups"]
        ):
            raise ValueError("Protected primitive exposure")


def score(predictions, references, codec):
    # Reuse the established primary final-answer/format scoring unchanged.
    rows, summary = column_score(predictions, references, codec)
    refs = {r["question_id"]: r for r in references}
    for r in rows:
        ref = refs[r["question_id"]]
        parsed = extract_generated_final(r["generated_ids"], codec, r["finish_reason"])
        trace = parsed["generated_text"].split("</think>", 1)[0]
        match = INTERPRETATION.match(trace)
        present = match is not None
        correct = present and (match[1], int(match[2]), int(match[3])) == (
            ref["operator"],
            *ref["operands"],
        )
        body = trace[match.end() :] if present else trace
        # Accept old correct one-line or column reasoning even without the new syntax.
        arithmetic = body.split() in (
            ref["one_line_reasoning"].split(),
            ref["digit_reasoning"].split(),
            ref["bridge_body"].split(),
        )
        r.update(
            interpretation_present=present,
            interpretation_correct=correct,
            verified=r["correct"] and arithmetic,
            digit_trace_correct=r["correct"] and body.split() == ref["digit_reasoning"].split(),
            joint_verified=r["correct"] and arithmetic and correct,
            bridge_trace_correct=r["correct"] and body.split() == ref["bridge_body"].split(),
            legacy_trace_correct=r["correct"]
            and body.split() in (ref["one_line_reasoning"].split(), ref["digit_reasoning"].split()),
        )

    def stats(values):
        return {
            "questions": len(values),
            **{
                key: sum(v[key] for v in values) / len(values)
                for key in (
                    "correct",
                    "verified",
                    "format_valid",
                    "interpretation_present",
                    "interpretation_correct",
                    "joint_verified",
                    "bridge_trace_correct",
                    "legacy_trace_correct",
                )
            },
        }

    summary["by_regime"] = {
        k: stats([r for r in rows if r["regime"] == k]) for k in summary["by_regime"]
    }
    summary["by_template"] = {
        k: stats([r for r in rows if r["template"] == k]) for k in summary["by_template"]
    }
    summary.update(
        verified=sum(r["verified"] for r in rows),
        macro_verified=sum(v["verified"] for v in summary["by_regime"].values())
        / len(summary["by_regime"]),
        interpretation=stats(rows),
        balanced_min_final=min(
            v["correct"] for table in ("by_regime", "by_template") for v in summary[table].values()
        ),
        by_operator={
            op: stats([r for r in rows if refs[r["question_id"]]["operator"] == op])
            for op in ("+", "-")
            if any(refs[r["question_id"]]["operator"] == op for r in rows)
        },
    )
    return rows, summary


class RepairJob(BalancedJob):
    def __init__(self, session, recipe):
        RecoveryJob.__init__(
            self, session, recipe, score_fn=score, rank_fn=rank, kind="context-arithmetic-v1"
        )

    def update(self):
        row = super().update()
        corpus = self.session.train.corpus
        kinds = Counter(corpus.slot_kinds[i] for batch in row["block_indices"] for i in batch)
        self.history["train"][-1]["curriculum_slots"] = dict(kinds)
        self.session.engine._emit(
            "context_curriculum_exposure",
            step=row["step"],
            attempt=row["attempt"],
            skipped=row["skipped"],
            curriculum_slots=dict(kinds),
        )
        return row

    def _validate_extra(self, extra, attempts):
        super()._validate_extra(extra, attempts)
        expected = (
            self.recipe["data"]["batch_size"]
            * self.recipe["training"]["gradient_accumulation_steps"]
        )
        for row in extra["history"]["train"]:
            counts = row.get("curriculum_slots", {})
            if (
                not counts
                or set(counts) - {"whole", "stress", "atomic", "balance"}
                or any(type(v) is not int or v < 0 for v in counts.values())
                or not 1 <= sum(counts.values()) <= expected
            ):
                raise ValueError("Missing/inconsistent curriculum slot history")


def final_gate(
    source_checkpoint, selected_checkpoint, gate, settings, thresholds, device, directory, emit
):
    offset = Corpus(gate.root, "offset_gate", gate.codec)
    audit_parts({"gate": gate, "offset_gate": offset})
    results, paired = {}, {}
    for label, path in (("baseline", source_checkpoint), ("selected", selected_checkpoint)):
        model, meta = load_selected(path, gate.codec)
        model.to(device).eval()
        for name, corpus in (("gate", gate), ("offset", offset)):
            predictions = generate_validation(model, gate.codec, corpus.examples, settings, emit)
            rows, summary = score(predictions, corpus.examples, gate.codec)
            summary["checkpoint_sha256"] = meta["sha256"]
            atomic_text(
                directory / f"{name}-{label}.jsonl", "".join(canonical_json(r) + "\n" for r in rows)
            )
            if name == "gate":
                results[label] = summary
            else:
                refs = {r["question_id"]: r for r in corpus.examples}
                paired[label] = {
                    "summary": summary,
                    "correct_by_operator_and_view": {
                        op: {
                            view: sum(
                                r["correct"]
                                for r in rows
                                if refs[r["question_id"]]["operator"] == op
                                and refs[r["question_id"]]["probe_view"] == view
                            )
                            for view in ("nn", "hh", "hn", "nh")
                        }
                        for op in ("+", "-")
                    },
                }
        del model
    chosen = results["selected"]

    def passes(values):
        return all(
            v["correct"] >= thresholds["minimum_final_accuracy"]
            and v["verified"] >= thresholds["minimum_verified_accuracy"]
            for v in values
        )

    report = {
        "scope": "reused_observed_development_only",
        "results": results,
        "reused_offset": paired,
        "thresholds": thresholds,
        "gate_selects_checkpoint": False,
        "per_regime_screen_passed": passes(chosen["by_regime"].values()),
        "development_form_screen_passed": passes(chosen["by_template"].values()),
        "interpretation_is_separate_not_required_for_source_final_accuracy": True,
        "next": "Audit the fixed-budget result; no automatic extension or confidence fitting.",
    }
    report["joint_screen_passed"] = (
        report["per_regime_screen_passed"] and report["development_form_screen_passed"]
    )
    write_json(directory / "gate_report.json", report)
    emit("context_arithmetic_gate_finished", **report)
    return report


def run(*args, arm="context", **kwargs):
    return shared_run(*args, arm=arm, _workflow=sys.modules[__name__], **kwargs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/training/context_arithmetic.toml"))
    for name in ("prepared-root", "tokenizer", "source-checkpoint"):
        p.add_argument("--" + name, required=True, type=Path)
    for name in ("resume", "output-root"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--arm", choices=("context",), default="context")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--precision", choices=("float32", "float16", "bfloat16"))
    a = p.parse_args()
    run(
        a.config,
        a.prepared_root,
        a.tokenizer,
        a.source_checkpoint,
        arm=a.arm,
        resume=a.resume,
        output_root=a.output_root,
        stop_after=a.stop_after,
        device=a.device,
        precision=a.precision,
    )
