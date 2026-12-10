"""Fixed-budget repair/control SFT with generated selection, numeric diagnostics and full resume."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from llm_scratch.arithmetic_repair.data import REGIMES, audit
from llm_scratch.arithmetic_repair.data import Corpus as Corpus
from llm_scratch.curriculum.evaluation import export_selected, generate_validation, load_selected
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.easy_recovery.runner import RecoveryJob, load_recipe
from llm_scratch.evaluation.pilot_metrics import extract_generated_final
from llm_scratch.model.config import ModelConfig
from llm_scratch.training.config import TrainingConfig
from llm_scratch.training.curves import export_sft_curves
from llm_scratch.training.data import TrainingCursor
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.training.sft_session import SFTSession
from llm_scratch.training.trainer import TrainingEngine
from llm_scratch.utils.config import canonical_json
from llm_scratch.utils.environment import inspect_environment
from llm_scratch.utils.io import write_json
from llm_scratch.utils.logging import Run
from llm_scratch.utils.seed import seed_everything

EVENT_PREFIX = "arithmetic_repair"
REPORT_NAME = "repair_report.json"


def audit_parts(parts):
    audit(
        {k: [r | {"split": k} for r in c.unique_examples] for k, c in parts.items()},
        set(next(iter(parts.values())).meta["excluded_groups"]),
    )


def score(predictions, references, codec):
    refs = {r["question_id"]: r for r in references}
    if (
        len(refs) != len(references)
        or len(predictions) != len(refs)
        or {p["question_id"] for p in predictions} != set(refs)
    ):
        raise ValueError("Repair scoring must retain every question exactly once")
    scored = []
    for p in predictions:
        r = refs[p["question_id"]]
        result = extract_generated_final(p["generated_ids"], codec, p["finish_reason"])
        trace = result["generated_text"].split("</think>", 1)[0]
        correct = result["predicted_answer"] == r["final_answer"]
        scored.append(
            p
            | result
            | {
                "correct": correct,
                "verified": correct
                and result["format_valid"]
                and trace.split() == r["reasoning"].split(),
                "regime": r["regime"],
                "template": r["template"],
                "group": r["group"],
                "reference": r["final_answer"],
            }
        )

    def summary(rows):
        return {
            "questions": len(rows),
            **{
                k: sum(r[k] for r in rows) / len(rows)
                for k in ("correct", "verified", "format_valid")
            },
        }

    regimes = {k: summary([r for r in scored if r["regime"] == k]) for k in REGIMES}
    templates = {
        k: summary([r for r in scored if r["template"] == k])
        for k in sorted({r["template"] for r in scored})
    }
    return scored, {
        "questions": len(scored),
        "fact_groups": len({r["group"] for r in scored}),
        "correct": sum(r["correct"] for r in scored),
        "verified": sum(r["verified"] for r in scored),
        "accuracy": summary(scored)["correct"],
        "macro_final": sum(r["correct"] for r in regimes.values()) / len(regimes),
        "macro_verified": sum(r["verified"] for r in regimes.values()) / len(regimes),
        "worst_regime_verified": min(r["verified"] for r in regimes.values()),
        "by_regime": regimes,
        "by_template": templates,
    }


def rank(summary):
    return summary["macro_verified"], summary["worst_regime_verified"], summary["macro_final"]


@torch.no_grad()
def numeric_diagnostics(model, corpus, size):
    """Conditional result-digit loss remains separate from format/final-copy loss."""
    sums = {"all": [0.0, 0, 0], "result": [0.0, 0, 0]}
    device = model.token_embedding.weight.device
    codec = corpus.codec
    for start in range(0, len(corpus), size):
        rows = corpus.examples[start : start + size]
        batch = {
            k: v.to(device) for k, v in corpus.batch(list(range(start, start + len(rows)))).items()
        }
        logits = model(batch["input_ids"], batch["attention_mask"]).logits.float()
        for i, r in enumerate(rows):
            first = next(j for j, v in enumerate(r["labels"]) if v != -100)
            gold = torch.tensor(r["input_ids"][first:], device=device)
            relevant = logits[i, first - 1 : len(r["input_ids"]) - 1]
            loss = F.cross_entropy(relevant, gold, reduction="none").tolist()
            predicted = relevant.argmax(-1).tolist()
            begin = r["reasoning"].rfind(" = ") + 3
            end = len(r["reasoning"]) - 1
            offset, indices = 0, []
            for j, token in enumerate(codec.encode(r["reasoning"])):
                width = len(codec.token_bytes(token))
                if offset < end and offset + width > begin:
                    indices.append(j)
                offset += width
            if not indices:
                raise ValueError("Missing arithmetic result token scope")
            for name, ix in (("all", range(len(gold))), ("result", indices)):
                sums[name][0] += sum(loss[j] for j in ix)
                sums[name][1] += len(ix)
                sums[name][2] += sum(predicted[j] == int(gold[j]) for j in ix)
    return {
        name: {"tokens": count, "mean_nll": total / count, "top1_accuracy": correct / count}
        for name, (total, count, correct) in sums.items()
    }


class RepairJob(RecoveryJob):
    def __init__(self, session, recipe):
        super().__init__(session, recipe, score_fn=score, rank_fn=rank, kind="arithmetic-repair-v1")

    def evaluate(self):
        step = self.session.engine.step
        if self.generated and self.generated[-1]["step"] == step:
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
        self.session.engine._emit("arithmetic_numeric_validation", step=step, **numeric)


def final_gate(
    source_checkpoint, selected_checkpoint, gate, settings, thresholds, device, directory, emit
):
    summaries = {}
    for label, checkpoint in (("baseline", source_checkpoint), ("selected", selected_checkpoint)):
        model, meta = load_selected(checkpoint, gate.codec)
        model.to(device).eval()
        predictions = generate_validation(model, gate.codec, gate.examples, settings, emit)
        scored, summaries[label] = score(predictions, gate.examples, gate.codec)
        atomic_text(
            directory / f"gate-{label}.jsonl", "".join(canonical_json(r) + "\n" for r in scored)
        )
        summaries[label]["checkpoint_sha256"] = meta["sha256"]
        del model
    chosen = summaries["selected"]
    report = {
        "scope": "development_only_not_heldout_confidence",
        "results": summaries,
        "thresholds": thresholds,
        "per_regime_screen_passed": all(
            r["correct"] >= thresholds["minimum_final_accuracy"]
            and r["verified"] >= thresholds["minimum_verified_accuracy"]
            for r in chosen["by_regime"].values()
        ),
        "unseen_wording_accuracy": chosen["by_template"]["unseen_wording"]["correct"],
        "limit": "Gate does not select weights or establish calibrated/held-out efficacy.",
        "next": "Review the full result; no automatic training extension or confidence evaluation.",
    }
    write_json(directory / "gate_report.json", report)
    emit("arithmetic_gate_finished", **report)
    return report


def run(
    config,
    prepared_root,
    tokenizer,
    source_checkpoint,
    *,
    arm="repair",
    resume=None,
    device="cpu",
    precision=None,
    stop_after=None,
    output_root=None,
    _workflow=None,
):
    workflow = sys.modules[__name__] if _workflow is None else _workflow
    loaded = load_recipe(config)
    d = loaded.data
    if precision is not None:
        d["training"]["precision"] = precision
    cfg = TrainingConfig.from_dict(d["training"])
    goal = cfg.max_steps if stop_after is None else stop_after
    if type(goal) is not int or not 1 <= goal <= cfg.max_steps:
        raise ValueError("stop_after is an absolute successful step within the fixed budget")
    codec = ByteBPETokenizer.load(tokenizer)
    train, selection = (
        workflow.Corpus(prepared_root, k, codec, arm) for k in ("train", "selection")
    )
    workflow.audit_parts({"train": train, "selection": selection})
    if (
        train.meta["block_size"] != d["data"]["block_size"]
        or train.meta["config"]["source_checkpoint_sha256"] != d["initialization"]["sha256"]
    ):
        raise ValueError("Recipe/data source or context mismatch")
    rng = seed_everything(**d["reproducibility"])
    env = inspect_environment(device)
    if not env["validation"]["ok"]:
        raise RuntimeError(env["validation"]["errors"])
    model, source_meta = load_selected(source_checkpoint, codec, d["initialization"]["sha256"])
    if model.config != ModelConfig.from_dict(d["model"]):
        raise ValueError("Source model architecture differs from recipe")
    if output_root is not None:
        d["artifacts"]["root"] = str(Path(output_root).resolve())
    d["execution"] = {
        "device": device,
        "prepared_root": str(Path(prepared_root).resolve()),
        "tokenizer": str(Path(tokenizer).resolve()),
        "source_checkpoint": str(Path(source_checkpoint).resolve()),
        "resume": str(resume) if resume else None,
        "stop_after": stop_after,
    }
    with Run(loaded) as active:

        def log(record):
            active.log(
                record["event"],
                **{k: v for k, v in record.items() if k not in ("event", "timestamp")},
            )

        engine = TrainingEngine(model.to(device), cfg, generator=rng, log=log)
        cursor = TrainingCursor(
            train,
            batch_size=d["data"]["batch_size"],
            accumulation_steps=cfg.gradient_accumulation_steps,
            seed=d["data"]["shuffle_seed"],
        )
        job = workflow.RepairJob(SFTSession(engine, cursor, selection), d)
        job.contract["arm"] = arm
        if resume is not None:
            job.load(resume)
        if engine.step > goal:
            raise ValueError("stop_after precedes resumed progress")
        art, ckpt = active.path / "artifacts", active.path / "checkpoints"
        write_json(art / "environment.json", env)
        write_json(art / "dataset_manifest.json", train.meta)
        write_json(art / "training_contract.json", job.contract)
        write_json(
            art / "source_lineage.json",
            {
                "sha256": source_meta["sha256"],
                "source_selection": source_meta["selection"],
                "initialization": "weights_only_fresh_optimizer_scheduler_scaler_rng_cursor",
            },
        )
        codec.save(art / "tokenizer")
        engine._emit(
            f"{workflow.EVENT_PREFIX}_started",
            run_directory=str(active.path),
            target_step=goal,
            planned_steps=cfg.max_steps,
            parameters=model.parameter_counts(),
            train_unique=len(train.unique_examples),
            train_virtual=len(train),
            arm=arm,
            selection_questions=len(selection),
        )

        def save():
            engine._emit(
                f"{workflow.EVENT_PREFIX}_checkpoint_started", step=engine.step, directory=str(ckpt)
            )
            export_selected(ckpt / "selected_model.pt", job.best_weights, job.best, job.contract)
            write_json(art / "generated_selection.json", job.generated)
            atomic_text(
                art / "numeric_losses.csv",
                "step,result_nll,result_top1,all_target_nll\n"
                + "".join(
                    f"{r['step']},{r['numeric_diagnostics']['result']['mean_nll']},"
                    f"{r['numeric_diagnostics']['result']['top1_accuracy']},"
                    f"{r['numeric_diagnostics']['all']['mean_nll']}\n"
                    for r in job.generated
                ),
            )
            export_sft_curves(job.history, art)
            job.save(ckpt / "latest.pt")
            if engine.step in d["runner"]["milestones"]:
                job.save(ckpt / f"step-{engine.step:08d}.pt")

        if not job.generated:
            job.evaluate()
        skips = 0
        for row in reversed(job.history["train"]):
            if not row["skipped"]:
                break
            skips += 1
        while engine.step < goal:
            if skips >= d["runner"]["max_attempts_per_step"]:
                raise RuntimeError("AMP attempt budget exceeded; resume last full checkpoint")
            row = job.update()
            skips = skips + 1 if row["skipped"] else 0
            if not row["skipped"] and (
                engine.step % d["runner"]["validate_every"] == 0 or engine.step == cfg.max_steps
            ):
                job.evaluate()
            if (
                engine.attempts % d["runner"]["checkpoint_every"] == 0
                or engine.step == goal
                or (not row["skipped"] and engine.step in d["runner"]["milestones"])
            ):
                save()
        if not (ckpt / "latest.pt").exists():
            save()
        status = "completed" if engine.step == cfg.max_steps else "controlled_stop"
        report = {
            "arm": arm,
            "scope": "development_not_heldout_confidence_efficacy",
            "status": status,
            "step": engine.step,
            "attempts": engine.attempts,
            "amp_skips": engine.attempts - engine.step,
            "best": job.best,
            "source_sha256": source_meta["sha256"],
            "dataset_fingerprint": train.meta["fingerprint"],
            "improved_on_selection": workflow.rank(job.best["summary"])
            > workflow.rank(job.generated[0]["summary"]),
            "gate_evaluated": False,
            "planned_steps": cfg.max_steps,
        }
        if status == "completed":
            gate = workflow.Corpus(prepared_root, "gate", codec, arm)
            workflow.audit_parts({"train": train, "selection": selection, "gate": gate})
            report["gate"] = workflow.final_gate(
                source_checkpoint,
                ckpt / "selected_model.pt",
                gate,
                d["evaluation"],
                d["gate"],
                device,
                art,
                engine._emit,
            )
            report["gate_evaluated"] = True
        report["selected_sha256"] = file_sha256(ckpt / "selected_model.pt")
        write_json(art / workflow.REPORT_NAME, report)
        engine._emit(f"{workflow.EVENT_PREFIX}_finished", run_directory=str(active.path), **report)
    return active.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/training/arithmetic_repair.toml")
    )
    for name in ("prepared-root", "tokenizer", "source-checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("resume", "output-root"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--arm", choices=("repair", "control"), default="repair")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"))
    args = parser.parse_args()
    run(
        args.config,
        args.prepared_root,
        args.tokenizer,
        args.source_checkpoint,
        arm=args.arm,
        resume=args.resume,
        output_root=args.output_root,
        stop_after=args.stop_after,
        device=args.device,
        precision=args.precision,
    )


if __name__ == "__main__":
    main()
