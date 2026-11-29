"""WP09.6 read-only evidence audit and synthesis; no inference, fitting or selection."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from statistics import mean

from llm_scratch.data.datasets import file_sha256
from llm_scratch.reasoning.calibration import agreement_reliability
from llm_scratch.reasoning.confidence import prefix_signals
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.reasoning.voting import majority
from llm_scratch.research import confidence_baselines as baseline
from llm_scratch.research.bank_schema import digest, integer
from llm_scratch.research.confidence_diagnostics import read_references
from llm_scratch.research.confidence_pilot import load_inputs, read_rows, write_rows
from llm_scratch.research.sample_bank import SampleBank, emit
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.utils.config import LoadedConfig, config_digest
from llm_scratch.utils.io import write_json
from llm_scratch.utils.logging import Run

PHASES = {"WP09.1", "WP09.2", "WP09.3", "WP09.4A", "WP09.4B", "WP09.5"}
ILLUSTRATIVE = [
    "greedy",
    "fixed-k16",
    "unanimous-min2",
    "raw_threshold-min2-t90",
    "cges_lns-min2-t90",
]


def within(root, name):
    p = (root / name).resolve()
    if not p.is_relative_to(root) or p.suffix in {".pt", ".pth", ".ckpt", ".safetensors"}:
        raise ValueError("Evidence path must remain inside project and exclude weights")
    return p


def same(actual, expected):
    """Numerical comparisons permit libm rounding, not changed counts or claims."""
    if type(expected) is dict:
        if type(actual) is not dict or not set(expected) <= set(actual):
            raise ValueError("Evidence schema mismatch")
        for k, v in expected.items():
            same(actual[k], v)
    elif type(expected) is list:
        if type(actual) is not list or len(actual) != len(expected):
            raise ValueError("Evidence list mismatch")
        for a, b in zip(actual, expected, strict=True):
            same(a, b)
    elif type(expected) is float:
        if (
            type(actual) not in (float, int)
            or not math.isfinite(actual)
            or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
        ):
            raise ValueError("Evidence numeric mismatch")
    elif actual != expected or type(actual) is not type(expected):
        raise ValueError("Evidence value mismatch")


def audit_catalog(root, specs, extra_files, configs):
    catalog, receipts, historical_config_hashes = {}, {}, {}
    for s in specs:
        path = within(root, s["path"])
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["work_package"] != s["phase"] or config_digest(d) != s["fingerprint"]:
            raise ValueError("Pinned receipt fingerprint/phase mismatch")
        receipts[s["phase"]] = d
        catalog[s["path"]] = file_sha256(path)
        for name, sha in d.get("files", {}).items():
            if name.startswith("configs/"):
                historical_config_hashes[name] = sha
            else:
                if name in catalog and catalog[name] != sha:
                    raise ValueError("Conflicting evidence file hashes")
                catalog[name] = sha
    for name, sha in extra_files.items():
        if name in catalog and catalog[name] != sha:
            raise ValueError("Extra evidence conflicts with receipt")
        catalog[name] = sha
    for name, sha in catalog.items():
        if not digest(sha) or file_sha256(within(root, name)) != sha:
            raise ValueError(f"Evidence checksum mismatch: {name}")
    for name, fp in configs.items():
        if config_digest(json.loads(within(root, name).read_text(encoding="utf-8"))) != fp:
            raise ValueError("Canonical source config fingerprint mismatch")
    return (
        receipts,
        catalog,
        {
            "canonical_configs_checked": len(configs),
            "historical_byte_config_hashes_retained_not_rechecked": historical_config_hashes,
        },
    )


def manifest(path, *, bank_fingerprint=None, implementation=None):
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["fingerprint"] != config_digest({k: v for k, v in d.items() if k != "fingerprint"}):
        raise ValueError("Historical manifest fingerprint mismatch")
    if (
        bank_fingerprint is not None
        and d.get("bank_fingerprint", d.get("source_fingerprint")) != bank_fingerprint
    ):
        raise ValueError("Historical manifest bank mismatch")
    if implementation is not None and d["implementation"]["sha256"] != implementation:
        raise ValueError("Recorded historical implementation mismatch")
    return d


def reconstruct_rows(groups, decisions, refs, prompt_sizes, kinds):
    """Score already-committed choices; do not run a stopping policy again."""
    index = {(g.checkpoint_id, g.question_id, g.trial_seed): g for g in groups}
    seen, rows = set(), []
    for d in decisions:
        key = d["checkpoint_id"], d["question_id"], d["trial_seed"]
        identity = (*key, d["policy_id"])
        if key not in index or identity in seen or d["policy_id"] not in kinds:
            raise ValueError("Invalid/duplicate committed decision identity")
        seen.add(identity)
        g, n = index[key], d["draws"]
        if not integer(n, 1, len(g.candidates)) or len(d["history"]) != n:
            raise ValueError("Invalid committed decision prefix/history")
        if any(h["draws"] != i or h["stop"] is not (i == n) for i, h in enumerate(d["history"], 1)):
            raise ValueError("Committed stopping history inconsistent")
        if d["answer"] is not None:
            j = d["representative_index"]
            if (
                not integer(j, 0, n - 1)
                or not g.candidates[j].answer_valid
                or g.candidates[j].extracted_answer != d["answer"]
            ):
                raise ValueError("Committed answer was not observed in its prefix")
        if d["history"][-1]["answer"] != d["answer"]:
            raise ValueError("Committed final answer/history mismatch")
        correct = d["answer"] is not None and d["answer"] == refs[g.question_id]
        full_correct = majority(g).answer == refs[g.question_id]
        early = kinds[d["policy_id"]] != "fixed" and n < len(g.candidates) and not correct
        charge = baseline.costs(g, n, prompt_sizes[g.question_id])
        if charge["prefix_tokens"] != d["observed_generated_tokens"]:
            raise ValueError("Committed token count mismatch")
        rows.append(
            {k: v for k, v in d.items() if k != "history"}
            | charge
            | {
                "difficulty": g.difficulty,
                "reference": refs[g.question_id],
                "correct": correct,
                "wrong_early_stop": early,
                "avoidable_wrong_early_stop": early and full_correct,
                "full_budget_correct": full_correct,
                "wrong_with_later_correct": not correct
                and any(
                    c.answer_valid and c.extracted_answer == refs[g.question_id]
                    for c in g.candidates[n:]
                ),
            }
        )
    if len(seen) != len(groups) * len(kinds):
        raise ValueError("Incomplete committed policy grid")
    return rows


def summarize_rows(rows, reference, order):
    return [
        {
            "policy_id": p,
            **baseline.grouped_summary([r for r in rows if r["policy_id"] == p], reference)[1],
        }
        for p in order
    ]


def synthetic_gain_loss(rows):
    reference = {
        (r["question_id"], r["trial_seed"]): r["correct"]
        for r in rows
        if r["policy_id"] == "fixed-k16"
    }
    names = list(
        dict.fromkeys(
            r["policy_id"]
            for r in rows
            if r["policy_id"].startswith(("raw_threshold", "calibrated_threshold", "cges_lns"))
        )
    )
    result = []
    for name in names:
        selected = [r for r in rows if r["policy_id"] == name]
        if len(selected) != len(reference):
            raise ValueError("Synthetic gain/loss grid mismatch")
        result.append(
            {
                "policy_id": name,
                "observations": len(selected),
                "lost_correct": sum(
                    reference[r["question_id"], r["trial_seed"]] and not r["correct"]
                    for r in selected
                ),
                "rescued_wrong": sum(
                    not reference[r["question_id"], r["trial_seed"]] and r["correct"]
                    for r in selected
                ),
            }
        )
    return result


def scope_check(receipts):
    for phase in ("WP09.3", "WP09.4A", "WP09.4B", "WP09.5"):
        if any(v is not False for v in receipts[phase]["scope"].values()):
            raise ValueError(
                "Real fitting/evaluation scope differs from diagnostic review contract"
            )
    if (
        receipts["WP09.2"]["report"]["evaluation_scored"] is not False
        or receipts["WP09.2"]["report"]["threshold_partition_scored"] is not False
        or receipts["WP09.1"]["held_out_predictions_generated"] is not False
    ):
        raise ValueError("Historical held-out evaluation scope mismatch")


def synthesize(root, d, output):
    receipts, catalog, config_audit = audit_catalog(
        root, d["receipts"], d["extra_files"], d["source_configs"]
    )
    scope_check(receipts)
    bank = SampleBank(within(root, d["bank"]))
    if bank.fingerprint != d["bank_fingerprint"]:
        raise ValueError("Review bank fingerprint mismatch")
    plan, questions, codec = load_inputs(
        within(root, d["pilot_inputs"]), receipts["WP09.2"]["plan_fingerprint"]
    )
    if (
        plan["scope"] != "calibration_fit_pilot_only"
        or bank.manifest["question_ids"] != [q["question_id"] for q in questions]
        or len(bank.manifest["checkpoints"]) != 1
        or bank.manifest["checkpoints"][0]["sha256"] != plan["checkpoint_sha256"]
        or bank.manifest["tokenizer_fingerprint"] != plan["tokenizer_fingerprint"]
    ):
        raise ValueError("Review accepts the frozen calibration-fit pilot only")
    roots = {
        p: within(root, receipts[p]["source_run"]) / "artifacts"
        for p in ("WP09.3", "WP09.4A", "WP09.4B", "WP09.5")
    }
    refs = read_references(
        bank,
        roots["WP09.5"] / "real/confidence-replay",
        within(root, d["references"]),
        d["references_sha256"],
    )
    groups = bank.observations()
    for phase, art in roots.items():
        meta = json.loads((art.parent / "metadata.json").read_text())
        if (
            meta["git"]["commit"] != receipts[phase]["implementation_commit"]
            or meta["git"]["dirty"]
        ):
            raise ValueError("Historical source commit/clean state mismatch")
        if meta["package_source"]["sha256"] != receipts[phase]["source_package_fingerprint"]:
            raise ValueError("Historical package provenance mismatch")
    art = roots["WP09.5"]
    impl = receipts["WP09.5"]["source_package_fingerprint"]
    bm = manifest(
        art / "real/baseline-replay/sampled/manifest.json",
        bank_fingerprint=bank.fingerprint,
        implementation=impl,
    )
    cm = manifest(
        art / "real/confidence-replay/manifest.json",
        bank_fingerprint=bank.fingerprint,
        implementation=impl,
    )
    bc = manifest(art / "real/baseline-replay/commit.json", bank_fingerprint=bank.fingerprint)
    if bc["sampled_replay_fingerprint"] != bm["fingerprint"] or bc[
        "greedy_decisions_sha256"
    ] != file_sha256(art / "real/baseline-replay/greedy.decisions.jsonl"):
        raise ValueError("Baseline commit binding mismatch")
    for m, path in (
        (bm, art / "real/baseline-replay/sampled/decisions.jsonl"),
        (cm, art / "real/confidence-replay/decisions.jsonl"),
    ):
        if m["decisions_sha256"] != file_sha256(path):
            raise ValueError("Historical decisions checksum mismatch")
    kinds = {p["id"]: p["kind"] for p in [*bm["policies"], *cm["policies"]]}
    decisions = read_rows(art / "real/baseline-replay/sampled/decisions.jsonl") + read_rows(
        art / "real/confidence-replay/decisions.jsonl"
    )
    prompts = {g.question_id: len(encode_reasoning_prompt(codec, g.question)) for g in groups}
    rows = reconstruct_rows(groups, decisions, refs, prompts, kinds)
    raw = read_rows(within(root, d["greedy_source"]))
    generation = manifest(within(root, d["generation_commit"]), bank_fingerprint=bank.fingerprint)
    if generation["bank_fingerprint"] != bank.fingerprint or generation[
        "greedy_sha256"
    ] != file_sha256(within(root, d["greedy_source"])):
        raise ValueError("Dedicated greedy source binding mismatch")
    greedy = baseline.greedy_decisions(raw, bank, codec)
    if greedy != read_rows(art / "real/baseline-replay/greedy.decisions.jsonl"):
        raise ValueError("Greedy decisions differ from frozen source")
    rows += [
        r
        | {
            "reference": refs[r["question_id"]],
            "correct": r["answer"] is not None and r["answer"] == refs[r["question_id"]],
        }
        for r in greedy
    ]
    reference = {
        q: {
            k: mean(baseline.costs(g, 16, prompts[q])[k] for g in groups if g.question_id == q)
            for k in baseline.COST_KEYS
        }
        for q in refs
    }
    order = [r["policy_id"] for r in receipts["WP09.5"]["real_metrics"]]
    metrics = summarize_rows(rows, reference, order)
    for a, b in zip(metrics, receipts["WP09.5"]["real_metrics"], strict=True):
        same(a, b)
    for prior in receipts["WP09.3"]["metrics"]:
        same(
            next(m for m in metrics if m["policy_id"] == prior["policy_id"]),
            {k: v for k, v in prior.items() if k != "strata"},
        )
    tm = manifest(
        roots["WP09.4A"] / "trace/manifest.json",
        bank_fingerprint=bank.fingerprint,
        implementation=receipts["WP09.4A"]["source_package_fingerprint"],
    )
    if tm["signals_sha256"] != file_sha256(roots["WP09.4A"] / "trace/signals.jsonl"):
        raise ValueError("Historical signal trace checksum mismatch")
    signals = read_rows(roots["WP09.4A"] / "trace/signals.jsonl")
    index = {(g.checkpoint_id, g.question_id, g.trial_seed): g for g in groups}
    for s in signals:
        g = index[s["checkpoint_id"], s["question_id"], s["trial_seed"]]
        same(s, prefix_signals(g.prefix(s["draws"])))
    if (
        len({(s["checkpoint_id"], s["question_id"], s["trial_seed"], s["draws"]) for s in signals})
        != len(groups) * 16
    ):
        raise ValueError("Incomplete/duplicate historical prefix signals")
    scored_signals = [
        s | {"correct": s["answer"] is not None and s["answer"] == refs[s["question_id"]]}
        for s in signals
    ]
    reliability = []
    for n in range(1, 17):
        m = agreement_reliability(
            [s for s in scored_signals if s["draws"] == n], [i / 10 for i in range(11)]
        )
        old = next(x for x in receipts["WP09.4A"]["metrics"] if x["draws"] == n)
        same(
            m,
            {
                k: old[k]
                for k in (
                    "accuracy",
                    "mean_agreement",
                    "raw_agreement_ece",
                    "raw_agreement_brier",
                    "correctness_classes",
                    "roc_auc",
                )
            },
        )
        reliability.append({"draws": n, **m})
    examples = []
    for difficulty, limit in (("boundary-100", 3), ("cross-medium", 2)):
        seen = set()
        for r in rows:
            if (
                r["policy_id"] == "cges_lns-min2-t90"
                and r["difficulty"] == difficulty
                and not r["correct"]
                and r["question_id"] not in seen
            ):
                g = index[r["checkpoint_id"], r["question_id"], r["trial_seed"]]
                s = prefix_signals(g.prefix(r["draws"]))
                decision = next(
                    x
                    for x in decisions
                    if x["policy_id"] == r["policy_id"]
                    and x["question_id"] == r["question_id"]
                    and x["trial_seed"] == r["trial_seed"]
                )
                examples.append(
                    {
                        "question": g.question,
                        **{
                            k: r[k]
                            for k in (
                                "question_id",
                                "difficulty",
                                "trial_seed",
                                "draws",
                                "answer",
                                "reference",
                                "full_budget_correct",
                                "wrong_with_later_correct",
                                "prefix_tokens",
                                "batch_tokens",
                            )
                        },
                        "policy_id": r["policy_id"],
                        "raw_agreement": s["agreement"],
                        "answer_entropy_normalized": s["answer_entropy_normalized"],
                        "stopping_pseudo_posterior": decision["history"][-1]["confidence"],
                    }
                )
                seen.add(r["question_id"])
                if len(seen) == limit:
                    break
    if len(examples) != 5:
        raise ValueError("Review requires five distinct predeclared-stratum error cases")
    synthetic = read_rows(art / "synthetic/evaluation-analysis/scored.jsonl")
    gains = synthetic_gain_loss(synthetic)
    frozen = manifest(art / "synthetic/frozen_selection.json")
    if (
        frozen["scope"] != "synthetic_only"
        or frozen["fingerprint"] != receipts["WP09.5"]["synthetic"]["selection"]["fingerprint"]
    ):
        raise ValueError("Synthetic selection scope/lineage mismatch")
    source_model = json.loads((art / "synthetic/synthetic-calibrator.json").read_text())
    if source_model["context"]["domain"] != "synthetic":
        raise ValueError("Synthetic evidence context mismatch")
    fit_ids = set(source_model["training"]["group_ids"])
    threshold_ids = {
        r["question_id"] for r in read_rows(art / "synthetic/threshold-replay/decisions.jsonl")
    }
    eval_ids = {r["question_id"] for r in synthetic}
    if fit_ids & threshold_ids or fit_ids & eval_ids or threshold_ids & eval_ids:
        raise ValueError("Synthetic fit/threshold/evaluation group overlap")
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "real.decisions.audited.jsonl", rows)
    write_json(output / "real_metrics.json", metrics)
    write_json(output / "reliability.json", reliability)
    write_json(output / "error_cases.json", examples)
    write_json(output / "synthetic_gain_loss.json", gains)
    pilot = {
        "questions": len(refs),
        "question_seed_trials": len(groups),
        "candidates": sum(len(g.candidates) for g in groups),
        "correct_candidates": sum(
            c.answer_valid and c.extracted_answer == refs[g.question_id]
            for g in groups
            for c in g.candidates
        ),
        "oracle_covered_trials": sum(
            any(c.answer_valid and c.extracted_answer == refs[g.question_id] for c in g.candidates)
            for g in groups
        ),
        "eos_candidates": sum(c.finish_reason == "eos" for g in groups for c in g.candidates),
        "valid_numeric_candidates": sum(c.answer_valid for g in groups for c in g.candidates),
        "format_valid_candidates": sum(c.format_valid for g in groups for c in g.candidates),
    }
    same(
        pilot,
        {
            "questions": 20,
            "question_seed_trials": 60,
            "candidates": 960,
            "correct_candidates": 0,
            "oracle_covered_trials": 0,
        },
    )
    report = {
        "work_package": "WP09.6",
        "status": "engineering_and_diagnostic_review_complete_scientific_acceptance_partial",
        "bank_fingerprint": bank.fingerprint,
        "pilot": pilot,
        "real_methods": len(metrics),
        "real_decisions": len(rows),
        "real_metrics": metrics,
        "reliability": reliability,
        "synthetic_gain_loss": gains,
        "error_case_count": len(examples),
        "skipped_real_calibrated_policies": 10,
        "acceptance": {
            "engineering": "verified",
            "diagnostic_outputs": "verified",
            "real_calibration": "not_fitted_insufficient_outcome_diversity",
            "real_threshold_selection": "not_run",
            "held_out_real_evaluation": "not_run",
            "scientific_efficacy": "not_demonstrated",
        },
        "activities": {
            "new_model_inference": False,
            "model_training": False,
            "calibrator_fit": False,
            "threshold_selection": False,
            "reserved_real_threshold_scoring": False,
            "reserved_real_evaluation_scoring": False,
        },
        "reserved_partitions": {
            "calibration_threshold": receipts["WP09.1"]["partition_counts"][
                "calibration_threshold"
            ],
            "evaluation": receipts["WP09.1"]["partition_counts"]["evaluation"],
        },
        "source_receipts": d["receipts"],
        "audited_files": catalog,
        "config_audit": config_audit,
        "interpretation": (
            "Bounded calibration_fit pilot only; agreement and LNS can be confident and wrong. "
            "Oracle=0 bounds existing-candidate selectors to zero accuracy on this bank. "
            "Synthetic verification is engineering evidence, not real-model efficacy. "
            "Replay costs are proxies, not measured online latency or VRAM."
        ),
    }
    write_json(output / "report.json", report)
    baseline.export_table(
        metrics,
        output,
        title="WP09.6 audited REAL pilot: all accuracy=0; costs are offline proxies",
    )
    for ext in ("png", "svg"):
        shutil.copyfile(
            roots["WP09.4A"] / f"analysis/reliability_diagnostic.{ext}",
            output / f"raw_reliability.{ext}",
        )
    export_summary(report, examples, output)
    bank.assert_unchanged()
    for name, sha in catalog.items():
        if file_sha256(within(root, name)) != sha:
            raise ValueError("Evidence changed while reviewing")
    return report


def export_summary(report, examples, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = [next(m for m in report["real_metrics"] if m["policy_id"] == p) for p in ILLUSTRATIVE]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    try:
        y = list(range(len(chosen)))
        for j, (key, label) in enumerate(
            (("prefix_tokens", "Consumed prefix"), ("batch_tokens", "Whole launched batches"))
        ):
            axes[0].barh(
                [i + (j - 0.5) * 0.34 for i in y],
                [m["mean_costs"][key] for m in chosen],
                height=0.32,
                label=label,
            )
        labels = [
            "Greedy",
            "Fixed-K16",
            "Unanimous min2",
            "Raw threshold min2/t90",
            "CGES-style min2/t90",
        ]
        axes[0].set_yticks(y, labels)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Mean generated tokens / question (seeds averaged)")
        axes[0].legend(loc="lower right")
        axes[1].scatter(
            [m["mean_costs"]["prefix_tokens"] for m in chosen], [m["accuracy"] for m in chosen]
        )
        for i, (m, label) in enumerate(zip(chosen, labels, strict=True)):
            axes[1].annotate(
                label,
                (m["mean_costs"]["prefix_tokens"], 0),
                xytext=(0, 12 + 15 * (i % 3)),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        axes[1].set(
            xlabel="Consumed-prefix tokens / question",
            ylabel="Pilot exact-match accuracy",
            ylim=(-0.025, 0.16),
            xlim=(0, 460),
        )
        axes[1].text(
            0.02,
            0.92,
            "All 29 methods: 0% accuracy\n20 questions; 60 sampled trials, 20 greedy",
            transform=axes[1].transAxes,
            va="top",
            fontsize=9,
        )
        for ax in axes:
            ax.grid(alpha=0.2)
            ax.set_axisbelow(True)
        fig.suptitle("WP09.6 REAL calibration-fit diagnostic; no online latency/efficacy claim")
        for ext in ("png", "svg"):
            fig.savefig(output / f"real_summary.{ext}", dpi=160)
    finally:
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    try:
        gains = report["synthetic_gain_loss"]
        names = [r["policy_id"].split("-min")[0] for r in gains]
        for j, (key, label) in enumerate(
            (("lost_correct", "Lost correct vs K16"), ("rescued_wrong", "Rescued wrong vs K16"))
        ):
            ax.bar(
                [i + (j - 0.5) * 0.34 for i in range(len(gains))],
                [r[key] for r in gains],
                width=0.32,
                label=label,
            )
        ax.set_xticks(range(len(gains)), names)
        ax.set_ylabel("Question-seed observations (correlated within question)")
        ax.legend()
        ax.set_title("SYNTHETIC ONLY: unchanged net accuracy can hide offsetting errors")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        for ext in ("png", "svg"):
            fig.savefig(output / f"synthetic_gain_loss.{ext}", dpi=160)
    finally:
        plt.close(fig)
    text = (
        "# WP09.6 — audited evidence summary\n\nEngineering and diagnostic review complete; "
        "real scientific acceptance partial.\n\n"
    )
    text += (
        "Real pilot:20 questions,3 seeds,K16;0/960 candidates correct, oracle coverage0/60. "
        "All29 methods have0% accuracy.\n\n"
    )
    text += (
        "![Real summary](real_summary.png)\n\n![Raw agreement reliability](raw_reliability.png)\n\n"
    )
    text += (
        "Synthetic calibration/policy results verify implementation only. No real calibrator/"
        "threshold fitted; reserved threshold40/evaluation100 not scored. "
        "No new inference, fitting or selection in this review.\n\n"
    )
    text += (
        "| Method | Mean draws | Prefix savings | Native batch savings | Wrong early stops |\n"
        "|---|---:|---:|---:|---:|\n"
    )
    for m in chosen:
        text += (
            f"| {m['policy_id']} | {m['mean_draws']:.2f} | {m['prefix_savings']:.2%} | "
            f"{m['batch_savings']:.2%} | {m['wrong_early_stops']} |\n"
        )
    text += "\n## Five distinct diagnostic errors\n\n"
    for i, e in enumerate(examples, 1):
        text += (
            f"{i}. **{e['difficulty']}** — {e['question']}\n\n   Observed answer `{e['answer']}`, "
            f"reference `{e['reference']}`; stop n={e['draws']}, "
            f"raw agreement={e['raw_agreement']:.3f}, "
            f"CGES pseudo-posterior={e['stopping_pseudo_posterior']:.6f}. "
            "No correct answer later in this bank.\n\n"
        )
    text += (
        "![Synthetic gain/loss](synthetic_gain_loss.png)\n\nReal calibration/held-out efficacy "
        "remain unaccepted. Full results and provenance: report.json, real_metrics.json, "
        "accuracy_token_table.csv and error_cases.json.\n"
    )
    atomic_text(output / "report.md", text)


def load_config(path):
    path = Path(path).resolve()
    d = json.loads(path.read_text(encoding="utf-8"))
    keys = {
        "schema_version",
        "experiment",
        "reproducibility",
        "artifacts",
        "project_root",
        "bank",
        "bank_fingerprint",
        "pilot_inputs",
        "references",
        "references_sha256",
        "generation_commit",
        "greedy_source",
        "receipts",
        "extra_files",
        "source_configs",
    }
    if (
        set(d) != keys
        or d["schema_version"] != 1
        or set(d["experiment"]) != {"name"}
        or set(d["reproducibility"]) != {"seed"}
        or not integer(d["reproducibility"]["seed"], 0, 2**32 - 1)
        or set(d["artifacts"]) != {"root"}
        or not digest(d["bank_fingerprint"])
        or not digest(d["references_sha256"])
        or len(d["receipts"]) != 6
        or {s["phase"] for s in d["receipts"]} != PHASES
        or any(
            set(s) != {"phase", "path", "fingerprint"} or not digest(s["fingerprint"])
            for s in d["receipts"]
        )
    ):
        raise ValueError("Invalid frozen WP09.6 review config")
    d["project_root"] = str((path.parent / d["project_root"]).resolve())
    d["artifacts"]["root"] = str((path.parent / d["artifacts"]["root"]).resolve())
    return LoadedConfig(d, {}, path)


def run(config, output_root=None):
    loaded = load_config(config)
    d = loaded.data
    root = Path(d["project_root"])
    if output_root is not None:
        d["artifacts"]["root"] = str(Path(output_root).resolve())
    target = Path(d["artifacts"]["root"])
    protected = [within(root, d["bank"]), within(root, d["pilot_inputs"])]
    for s in d["receipts"]:
        receipt = json.loads(within(root, s["path"]).read_text(encoding="utf-8"))
        prior = receipt.get("source_run", receipt.get("run_directory"))
        if prior:
            protected.append(within(root, prior))
    if any(target.is_relative_to(p) for p in protected):
        raise ValueError("Review outputs must stay outside frozen evidence roots")
    with Run(loaded) as active:
        emit("confidence_review_started", run_directory=str(active.path))
        report = synthesize(root, d, active.path / "artifacts/review")
        active.log(
            "confidence_review_completed",
            audited_files=len(report["audited_files"]),
            real_methods=report["real_methods"],
        )
        emit(
            "confidence_review_finished",
            run_directory=str(active.path),
            real_methods=report["real_methods"],
            real_decisions=report["real_decisions"],
        )
    return active.path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/evaluation/wp09_review.json"))
    p.add_argument("--output-root", type=Path)
    a = p.parse_args()
    run(a.config, a.output_root)


if __name__ == "__main__":
    main()
