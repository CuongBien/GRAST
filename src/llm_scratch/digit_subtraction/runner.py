"""Column-supervised SFT with an identical-question one-line control and frozen final gates."""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from llm_scratch.arithmetic_repair.runner import numeric_diagnostics
from llm_scratch.arithmetic_repair.runner import run as shared_run
from llm_scratch.curriculum.evaluation import generate_validation, load_selected
from llm_scratch.digit_subtraction.data import Corpus, digit_trace, primitive_groups
from llm_scratch.easy_recovery.data import pair
from llm_scratch.easy_recovery.runner import RecoveryJob
from llm_scratch.evaluation.pilot_metrics import extract_generated_final
from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.utils.config import canonical_json
from llm_scratch.utils.io import write_json

EVENT_PREFIX = "digit_subtraction"
REPORT_NAME = "digit_repair_report.json"
FIELDS = {
    "units_borrow": r"B1 = ([01]);",
    "tens_borrow": r"B2 = ([01]);",
    "units_digit": r"U = \d+ - \d+ - 0 = ([0-9])\.",
    "tens_digit": r"T = \d+ - \d+ - [01] = ([0-9])\.",
    "hundreds_digit": r"C = [0-9] - [0-9] - [01] = ([0-9])\.",
}


def audit_parts(parts):
    seen = set()
    for corpus in parts.values():
        whole = [r for r in corpus.unique_examples if r["task"] == "single"]
        groups = {r["group"] for r in whole}
        if groups & seen or groups & set(corpus.meta["excluded_top_level_groups"]):
            raise ValueError("Whole-problem digit curriculum leakage")
        seen |= groups
        if len({r["question_id"] for r in corpus.unique_examples}) != len(corpus.unique_examples):
            raise ValueError("Duplicate digit curriculum IDs")
    train = parts.get("train")
    if train is not None:
        protected, primitive = set(train.meta["legacy_confidence_groups"]), set()
        for r in train.unique_examples:
            if r["task"] == "single" and r["operator"] == "-":
                primitive |= primitive_groups(*r["operands"])
            elif r["task"] == "digit_cell":
                from llm_scratch.digit_subtraction.data import column

                s = column(r["left"], r["right"], r["incoming"])
                primitive |= {
                    pair(s["augmented"], s["right"]),
                    pair(s["augmented"] - s["right"], s["incoming"]),
                }
        if primitive & protected:
            raise ValueError("Protected confidence fact in an atomic step")


def score(predictions, references, codec):
    refs = {r["question_id"]: r for r in references}
    if (
        len(refs) != len(references)
        or len(predictions) != len(refs)
        or {r["question_id"] for r in predictions} != set(refs)
    ):
        raise ValueError("Score every digit-curriculum question exactly once")
    rows = []
    for p in predictions:
        ref = refs[p["question_id"]]
        result = extract_generated_final(p["generated_ids"], codec, p["finish_reason"])
        trace = result["generated_text"].split("</think>", 1)[0].split()
        numeric = result["predicted_answer"] == ref["final_answer"]
        correct = numeric and result["format_valid"]
        plain = trace == ref["one_line_reasoning"].split()
        detailed = ref["digit_reasoning"] is not None and trace == ref["digit_reasoning"].split()
        rows.append(
            p
            | result
            | {
                "correct": correct,
                "numeric_exact": numeric,
                "verified": correct and (plain or detailed),
                "digit_trace_correct": correct and detailed,
                "regime": ref["regime"],
                "template": ref["template"],
                "group": ref["group"],
                "reference": ref["final_answer"],
            }
        )

    def stats(rs):
        return {
            "questions": len(rs),
            **{
                k: sum(r[k] for r in rs) / len(rs)
                for k in ("correct", "verified", "format_valid", "digit_trace_correct")
            },
        }

    regimes = {
        k: stats([r for r in rows if r["regime"] == k]) for k in sorted({r["regime"] for r in rows})
    }
    templates = {
        k: stats([r for r in rows if r["template"] == k])
        for k in sorted({r["template"] for r in rows})
    }
    return rows, {
        "questions": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "verified": sum(r["verified"] for r in rows),
        "accuracy": stats(rows)["correct"],
        "macro_final": sum(r["correct"] for r in regimes.values()) / len(regimes),
        "worst_regime_final": min(r["correct"] for r in regimes.values()),
        "macro_verified": sum(r["verified"] for r in regimes.values()) / len(regimes),
        "by_regime": regimes,
        "by_template": templates,
    }


def rank(summary):
    return summary["macro_final"], summary["worst_regime_final"], summary["macro_verified"]


def state_spans(reasoning):
    spans = {}
    for name, pattern in FIELDS.items():
        match = re.search(pattern, reasoning)
        if match is None:
            raise ValueError(f"Missing column state field: {name}")
        spans[name] = match.span(1)
    return spans


@torch.no_grad()
def state_diagnostics(model, corpus, size):
    """Common gold-column reference for both arms; this is not free-generation accuracy."""
    rows = [r for r in corpus.examples if r["operator"] == "-"]
    sums = {k: [0.0, 0, 0] for k in FIELDS}
    device, codec = model.token_embedding.weight.device, corpus.codec
    for start in range(0, len(rows), size):
        batch = rows[start : start + size]
        frames, positions = [], []
        for r in batch:
            reasoning = digit_trace(*r["operands"])
            frame = encode_sft_example(codec, r["prompt"], reasoning, r["final_answer"])
            prefix = len(encode_reasoning_prompt(codec, r["prompt"]))
            spans, offset, mapped = state_spans(reasoning), 0, {}
            for j, token in enumerate(codec.encode(reasoning)):
                width = len(codec.token_bytes(token))
                for key, (lo, hi) in spans.items():
                    if offset < hi and offset + width > lo:
                        if width != 1 or offset != lo:
                            raise ValueError(
                                "Borrow/digit state must be a standalone numeric token"
                            )
                        mapped[key] = prefix + j
                offset += width
            if mapped.keys() != FIELDS.keys():
                raise ValueError("Column state token alignment mismatch")
            frames.append(frame["input_ids"])
            positions.append(mapped)
        width = max(map(len, frames))
        ids = torch.tensor(
            [f + [codec.pad_token_id] * (width - len(f)) for f in frames], device=device
        )
        mask = torch.tensor([[j < len(f) for j in range(width)] for f in frames], device=device)
        logits = model(ids, mask).logits.float()
        for i, mapped in enumerate(positions):
            for key, at in mapped.items():
                predicted = logits[i, at - 1]
                sums[key][0] += float(F.cross_entropy(predicted[None], ids[i, at : at + 1]))
                sums[key][1] += 1
                sums[key][2] += int(predicted.argmax() == ids[i, at])
    return {
        k: {"tokens": n, "mean_nll": total / n, "top1_accuracy": correct / n}
        for k, (total, n, correct) in sums.items()
    }


class RepairJob(RecoveryJob):
    def __init__(self, session, recipe):
        super().__init__(session, recipe, score_fn=score, rank_fn=rank, kind="digit-subtraction-v1")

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
            states = state_diagnostics(
                model, self.session.validation, self.recipe["evaluation"]["batch_size"]
            )
        finally:
            model.train(was_training)
        self.generated[-1].update(numeric_diagnostics=numeric, column_state_diagnostics=states)
        self.session.engine._emit(
            "digit_state_validation",
            step=self.session.engine.step,
            reference="gold_column_trace_for_both_arms",
            **states,
        )


def offset_summary(scored, refs):
    by_id = {r["question_id"]: r for r in refs}
    bases = defaultdict(dict)
    for r in scored:
        ref = by_id[r["question_id"]]
        bases[ref["probe_base_id"]][ref["probe_view"]] = r
    return {
        "base_pairs": len(bases),
        **{
            view + "_correct": sum(r[view]["correct"] for r in bases.values())
            for view in ("nn", "hh", "hn", "nh")
        },
        "base_correct_offset_wrong": sum(
            r["nn"]["correct"] and not r["hh"]["correct"] for r in bases.values()
        ),
        "equal_base_offset_prediction": sum(
            r["nn"]["predicted_answer"] is not None
            and r["nn"]["predicted_answer"] == r["hh"]["predicted_answer"]
            for r in bases.values()
        ),
    }


def final_gate(
    source_checkpoint, selected_checkpoint, gate, settings, thresholds, device, directory, emit
):
    offset = Corpus(gate.root, "offset_gate", gate.codec, gate.arm)
    audit_parts({"gate": gate, "offset_gate": offset})
    summaries, offsets = {}, {}
    for label, path in (("baseline", source_checkpoint), ("selected", selected_checkpoint)):
        model, meta = load_selected(path, gate.codec)
        model.to(device).eval()
        for name, corpus in (("gate", gate), ("offset", offset)):
            predictions = generate_validation(model, gate.codec, corpus.examples, settings, emit)
            scored, summary = score(predictions, corpus.examples, gate.codec)
            summary["checkpoint_sha256"] = meta["sha256"]
            atomic_text(
                directory / f"{name}-{label}.jsonl",
                "".join(canonical_json(r) + "\n" for r in scored),
            )
            if name == "gate":
                summaries[label] = summary
            else:
                offsets[label] = {
                    "summary": summary,
                    "paired": offset_summary(scored, corpus.examples),
                }
        del model
    chosen = summaries["selected"]
    report = {
        "scope": "development_only",
        "results": summaries,
        "fresh_offset": offsets,
        "per_regime_screen_passed": all(
            r["correct"] >= thresholds["minimum_final_accuracy"]
            and r["verified"] >= thresholds["minimum_verified_accuracy"]
            for r in chosen["by_regime"].values()
        ),
        "thresholds": thresholds,
        "gate_selects_checkpoint": False,
        "next": "Audit the complete run; no automatic extension or confidence scoring.",
    }
    write_json(directory / "gate_report.json", report)
    emit("digit_gate_finished", **report)
    return report


def run(*args, arm="digit", **kwargs):
    return shared_run(*args, arm=arm, _workflow=sys.modules[__name__], **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/training/digit_subtraction.toml"))
    for name in ("prepared-root", "tokenizer", "source-checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("resume", "output-root"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--arm", choices=("digit", "control"), default="digit")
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


if __name__ == "__main__":
    main()
