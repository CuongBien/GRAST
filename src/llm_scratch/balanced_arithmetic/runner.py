"""Fixed-budget balanced-column SFT; fresh gates never select weights or extend training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llm_scratch.arithmetic_repair.runner import numeric_diagnostics
from llm_scratch.arithmetic_repair.runner import run as shared_run
from llm_scratch.balanced_arithmetic.data import Corpus, primitives
from llm_scratch.curriculum.evaluation import generate_validation, load_selected
from llm_scratch.digit_subtraction.runner import score as column_score
from llm_scratch.easy_recovery.runner import RecoveryJob
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.utils.config import canonical_json
from llm_scratch.utils.io import write_json

EVENT_PREFIX = "balanced_arithmetic"
REPORT_NAME = "balanced_report.json"


def audit_parts(parts):
    seen = set()
    for c in parts.values():
        groups = {r["group"] for r in c.unique_examples if r["task"] == "single"}
        forbidden = (
            c.meta["train_forbidden_groups"]
            if c.partition == "train"
            else c.meta["fresh_excluded_groups"]
        )
        if groups & (seen | set(forbidden)):
            raise ValueError("Balanced whole-problem fact leakage")
        seen |= groups
        if len({r["question_id"] for r in c.unique_examples}) != len(c.unique_examples):
            raise ValueError("Duplicate balanced question IDs")
    if "train" in parts:
        c = parts["train"]
        if set().union(*(primitives(r) for r in c.unique_examples)) & set(
            c.meta["legacy_confidence_groups"]
        ):
            raise ValueError("Protected confidence primitive in training")


def score(predictions, references, codec):
    rows, summary = column_score(predictions, references, codec)
    operators = {r["question_id"]: r["operator"] for r in references}
    summary["balanced_min_final"] = min(
        v["correct"] for table in ("by_regime", "by_template") for v in summary[table].values()
    )
    summary["by_operator"] = {
        op: {
            "questions": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "verified": sum(r["verified"] for r in rs),
        }
        for op in ("+", "-")
        if (rs := [r for r in rows if operators[r["question_id"]] == op])
    }
    return rows, summary


def rank(summary):
    return summary["balanced_min_final"], summary["macro_final"], summary["macro_verified"]


class RepairJob(RecoveryJob):
    def __init__(self, session, recipe):
        super().__init__(
            session, recipe, score_fn=score, rank_fn=rank, kind="balanced-arithmetic-v1"
        )

    def update(self):
        row = super().update()
        examples = self.session.train.corpus.examples
        consumed = [examples[i] for batch in row["block_indices"] for i in batch]
        tokens = {
            op: sum(sum(v != -100 for v in r["labels"]) for r in consumed if r["operator"] == op)
            for op in ("+", "-")
        }
        if sum(tokens.values()) != row["loss_tokens"]:
            raise ValueError("Per-operator token accounting mismatch")
        self.history["train"][-1]["target_tokens_by_operator"] = tokens
        self.session.engine._emit(
            "operator_token_exposure",
            step=row["step"],
            attempt=row["attempt"],
            skipped=row["skipped"],
            target_tokens_by_operator=tokens,
        )
        return row

    def _validate_extra(self, extra, attempts):
        super()._validate_extra(extra, attempts)
        for row in extra["history"]["train"]:
            tokens = row.get("target_tokens_by_operator", {})
            if (
                set(tokens) != {"+", "-"}
                or any(type(v) is not int or v < 0 for v in tokens.values())
                or sum(tokens.values()) != row["loss_tokens"]
            ):
                raise ValueError("Missing or inconsistent operator token exposure")

    def evaluate(self):
        if self.generated and self.generated[-1]["step"] == self.session.engine.step:
            return
        super().evaluate()
        model = self.session.engine.model
        was_training = model.training
        model.eval()
        try:
            numeric = numeric_diagnostics(
                model, self.session.validation, self.recipe["evaluation"]["batch_size"]
            )
        finally:
            model.train(was_training)
        self.generated[-1]["numeric_diagnostics"] = numeric
        self.session.engine._emit(
            "balanced_numeric_validation",
            step=self.session.engine.step,
            interpretation="R1 result is copy-conditioned after gold Digits/V",
            **numeric,
        )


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
                views = {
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
                }
                paired[label] = {"summary": summary, "correct_by_operator_and_view": views}
        del model
    chosen = results["selected"]
    report = {
        "scope": "fresh_development_only",
        "results": results,
        "fresh_offset": paired,
        "per_regime_screen_passed": all(
            v["correct"] >= thresholds["minimum_final_accuracy"]
            and v["verified"] >= thresholds["minimum_verified_accuracy"]
            for v in chosen["by_regime"].values()
        ),
        "seen_wording_accuracy": sum(
            v["correct"] * v["questions"]
            for k, v in chosen["by_template"].items()
            if not k.startswith("heldout_")
        )
        / sum(
            v["questions"] for k, v in chosen["by_template"].items() if not k.startswith("heldout_")
        ),
        "heldout_wording_accuracy": sum(
            v["correct"] * v["questions"]
            for k, v in chosen["by_template"].items()
            if k.startswith("heldout_")
        )
        / sum(v["questions"] for k, v in chosen["by_template"].items() if k.startswith("heldout_")),
        "thresholds": thresholds,
        "gate_selects_checkpoint": False,
        "next": (
            "Audit the complete run; no automatic extension, old-gate tuning or confidence fitting."
        ),
    }
    report["heldout_wording_screen_passed"] = all(
        v["correct"] >= thresholds["minimum_final_accuracy"]
        and v["verified"] >= thresholds["minimum_verified_accuracy"]
        for k, v in chosen["by_template"].items()
        if k.startswith("heldout_")
    )
    report["joint_screen_passed"] = (
        report["per_regime_screen_passed"] and report["heldout_wording_screen_passed"]
    )
    write_json(directory / "gate_report.json", report)
    emit("balanced_gate_finished", **report)
    return report


def run(*args, arm="balanced", **kwargs):
    return shared_run(*args, arm=arm, _workflow=sys.modules[__name__], **kwargs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/training/balanced_arithmetic.toml"))
    for name in ("prepared-root", "tokenizer", "source-checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("resume", "output-root"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--arm", choices=("balanced",), default="balanced")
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
