"""WP10.2 finite-bank diagnostics and controlled-factor ablation audit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.evaluation import benchmarks
from llm_scratch.research.bank_schema import digest, identifier, integer
from llm_scratch.research.confidence_pilot import write_rows
from llm_scratch.research.confidence_review import within
from llm_scratch.research.modal_analysis import PROTOCOL, analyze_groups, factor_ablations
from llm_scratch.research.sample_bank import SampleBank, emit
from llm_scratch.utils.config import LoadedConfig, config_digest
from llm_scratch.utils.io import write_json
from llm_scratch.utils.logging import Run


def validate_plan(plan, cohorts, ks):
    """Check the prospective arithmetic; this function cannot collect samples."""
    checkpoints, temperatures, seeds = (
        plan["checkpoints"],
        plan["temperatures"],
        plan["trial_seeds"],
    )
    if (
        plan["schema_version"] != 1
        or plan["status"] != "planned_not_collected"
        or plan["partition"] != "calibration_fit"
        or not checkpoints
        or any(
            set(c) != {"id", "sha256"} or not identifier(c["id"]) or not digest(c["sha256"])
            for c in checkpoints
        )
        or len({c["sha256"] for c in checkpoints}) != len(checkpoints)
        or not temperatures
        or temperatures != sorted(set(temperatures))
        or any(type(t) not in (float, int) or not math.isfinite(t) or t <= 0 for t in temperatures)
        or not seeds
        or len(set(seeds)) != len(seeds)
        or any(not integer(s, 0, 2**32 - 1) for s in seeds)
        or plan["candidates_per_question"] != max(ks)
        or not integer(plan["question_count"], 1)
        or not digest(plan["tokenizer_fingerprint"])
        or not any(
            c["cohort_id"] == plan["cohort_id"]
            and c["cohort_fingerprint"] == plan["cohort_fingerprint"]
            and c["partition"] == plan["partition"]
            and c["question_count"] == plan["question_count"]
            for c in cohorts
        )
    ):
        raise ValueError("Ablation plan must match a frozen diagnostic cohort and factor grid")
    g = plan["controls"]["generation"]
    if (
        set(g) != {"do_sample", "eos_token_id", "max_new_tokens", "pad_token_id", "top_k", "top_p"}
        or g["do_sample"] is not True
        or not integer(g["max_new_tokens"], 1)
    ):
        raise ValueError("Invalid prospective generation controls")
    reuse = plan["reuse"]
    if (
        len({r["bank_fingerprint"] for r in reuse}) != len(reuse)
        or len({(r["checkpoint_sha256"], r["temperature"]) for r in reuse}) != len(reuse)
        or any(
            not digest(r["bank_fingerprint"])
            or r["checkpoint_sha256"] not in {c["sha256"] for c in checkpoints}
            or r["temperature"] not in temperatures
            for r in reuse
        )
    ):
        raise ValueError("Invalid prospective reuse entries")
    per_collection = plan["question_count"] * len(seeds) * max(ks)
    total = len(checkpoints) * len(temperatures) * per_collection
    reused = len(reuse) * per_collection
    budget = {
        "total_collections": len(checkpoints) * len(temperatures),
        "total_candidates": total,
        "reused_candidates": reused,
        "new_candidates": total - reused,
        "total_max_generated_tokens": total * g["max_new_tokens"],
        "new_max_generated_tokens": (total - reused) * g["max_new_tokens"],
    }
    if reused > total or budget != plan["budget"]:
        raise ValueError("Prospective budget arithmetic mismatch")
    return {
        "status": "planned_not_executed",
        "conditional_budget": budget,
        "reuse_status": "conditional_on_matching_future_collection_controls",
        "fallback_new_candidates_without_reuse": total,
        "fallback_max_generated_tokens_without_reuse": total * g["max_new_tokens"],
    }


def load_config(path, output_root=None):
    path = Path(path).resolve()
    d = json.loads(path.read_text(encoding="utf-8"))
    if (
        set(d)
        != {
            "schema_version",
            "experiment",
            "reproducibility",
            "artifacts",
            "project_root",
            "benchmark_config",
            "benchmark_config_sha256",
            "analysis_protocol",
            "analysis_protocol_fingerprint",
            "ablation_plan",
            "ablation_plan_fingerprint",
        }
        or d["schema_version"] != 1
        or set(d["experiment"]) != {"name"}
        or not identifier(d["experiment"]["name"])
        or set(d["reproducibility"]) != {"seed"}
        or not integer(d["reproducibility"]["seed"], 0, 2**32 - 1)
        or set(d["artifacts"]) != {"root"}
    ):
        raise ValueError("Invalid WP10.2 config")
    root = (path.parent / d["project_root"]).resolve()
    target = (
        Path(output_root).resolve()
        if output_root is not None
        else (path.parent / d["artifacts"]["root"]).resolve()
    )
    d["project_root"], d["artifacts"]["root"] = str(root), str(target)
    registry_path = within(root, d["benchmark_config"])
    if file_sha256(registry_path) != d["benchmark_config_sha256"]:
        raise ValueError("Pinned benchmark registry checksum mismatch")
    registry, bank_root, base_protocol = benchmarks.prepare(registry_path, target)
    if root != bank_root:
        raise ValueError("Analysis and registry project roots differ")
    protocol_path, plan_path = (
        within(root, d["analysis_protocol"]),
        within(root, d["ablation_plan"]),
    )
    protocol = benchmarks.verify_document(protocol_path, d["analysis_protocol_fingerprint"])
    plan = benchmarks.verify_document(plan_path, d["ablation_plan_fingerprint"])
    if (
        set(protocol)
        != {
            "schema_version",
            "id",
            "ks",
            "allowed_partitions",
            "mode",
            "definitions",
            "fingerprint",
        }
        or protocol["schema_version"] != 1
        or protocol["id"] != PROTOCOL
        or protocol["mode"] != "offline_diagnostic"
        or protocol["allowed_partitions"] != ["calibration_fit"]
        or protocol["ks"] != base_protocol["ks"]
        or not set(base_protocol["allowed_partitions"]) <= set(protocol["allowed_partitions"])
    ):
        raise ValueError("Unsupported frozen WP10.2 protocol")
    for p in (path, registry_path, protocol_path, plan_path):
        if p.parent != root and target.is_relative_to(p.parent):
            raise ValueError("Analysis output must stay outside frozen config/protocol roots")
    return LoadedConfig(d, {}, path), root, registry, base_protocol, protocol, plan


def descriptor(snapshot, manifest, checkpoint, reference_sha):
    return {
        "collection_id": snapshot["collection_id"],
        "checkpoint_id": checkpoint["id"],
        "checkpoint_sha256": checkpoint["sha256"],
        "temperature": snapshot["temperature"],
        "controls": {
            "cohort_fingerprint": snapshot["cohort_fingerprint"],
            "questions_fingerprint": snapshot["questions_fingerprint"],
            "domain": snapshot["domain"],
            "partition": snapshot["partition"],
            "reference_sha256": reference_sha,
            "tokenizer_fingerprint": manifest["tokenizer_fingerprint"],
            "model_config": checkpoint["model_config"],
            "generation_except_temperature": {
                k: v for k, v in manifest["generation"].items() if k != "temperature"
            },
            "precision": manifest["precision"],
            "batch_size": manifest["batch_size"],
            "source_runtime": manifest["runtime"],
            "implementation_fingerprint": config_digest(manifest["implementation"]),
            "batching_protocol": manifest["batching_protocol"],
            "logprob_protocol": manifest["logprob_protocol"],
            "trial_seeds": manifest["trial_seeds"],
            "available_k": manifest["candidates_per_question"],
        },
    }


def plot_diagnostics(cells, pairs, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for collection, cp in sorted({(r["collection_id"], r["checkpoint_id"]) for r in cells}):
        rows = [
            r
            for r in cells
            if r["collection_id"] == collection
            and r["checkpoint_id"] == cp
            and r["scope"] == "overall"
        ]
        pair_rows = [
            r
            for r in pairs
            if r["collection_id"] == collection
            and r["checkpoint_id"] == cp
            and r["scope"] == "overall"
            and r["axis"] == "candidate_position"
        ]
        folder = output / "figures" / collection / cp
        folder.mkdir(parents=True, exist_ok=False)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
        try:
            ks = [r["k"] for r in rows]
            for key, label in [
                ("modal_share", "Modal vote share"),
                ("winner_stable_through_observed_max", "Stable to observed max"),
                ("stable_wrong", "Stable and wrong"),
            ]:
                axes[0].plot(ks, [r[key] for r in rows], marker="o", label=label)
            axes[0].set(ylabel="Question-weighted fraction", ylim=(-0.04, 1.04))
            axes[0].legend(fontsize=8)
            axes[1].plot(
                ks,
                [r["unique_valid_answers"] for r in rows],
                marker="o",
                label="Unique valid answers",
            )
            axes[1].set(
                ylabel="Mean distinct answer classes",
                ylim=(0, max(2, max(r["unique_valid_answers"] for r in rows) * 1.1)),
            )
            axes[1].legend(fontsize=8)
            for ax in axes[:2]:
                ax.set_xscale("log", base=2)
                ax.set_xticks(ks, [str(k) for k in ks])
                ax.set_xlabel("Ordered prefix K")
                ax.grid(alpha=0.2)
            defined = [r["error_phi"] for r in pair_rows if r["error_phi"] is not None]
            if defined:
                axes[2].hist(defined, bins=[-1 + i / 10 for i in range(21)])
                axes[2].set(xlabel="Descriptive error phi", ylabel="Slot pairs")
            else:
                axes[2].text(
                    0.5,
                    0.6,
                    "Error phi: undefined\nconstant error indicators",
                    ha="center",
                    va="center",
                    transform=axes[2].transAxes,
                )
                axes[2].set_xticks([])
                axes[2].set_yticks([])
            same = (
                sum(r["same_wrong_answer_rate"] for r in pair_rows) / len(pair_rows)
                if pair_rows
                else None
            )
            axes[2].set_title(
                f"Same wrong answer / all slot pairs: {same:.3f}"
                if same is not None
                else "No slot pairs"
            )
            domain = (
                "MODEL PILOT" if rows[0]["domain"] == "model_validation" else "AUTHORED FIXTURE"
            )
            fig.suptitle(
                f"WP10.2 OFFLINE {domain}: {cp}, T={rows[0]['temperature']}\n"
                f"{rows[0]['partition']}; retrospective stability through observed K={max(ks)} only"
            )
            for ext in ("png", "svg"):
                path = folder / f"modal_errors.{ext}"
                fig.savefig(path, dpi=160)
                paths.append(path.relative_to(output).as_posix())
        finally:
            plt.close(fig)
    return paths


def run(config, output_root=None):
    loaded, root, registry, base_protocol, protocol, plan = load_config(config, output_root)
    d, rd, ks = loaded.data, registry.data, protocol["ks"]
    checks = {
        d["benchmark_config"]: d["benchmark_config_sha256"],
        rd["protocol"]: file_sha256(within(root, rd["protocol"])),
    }
    for key in ("analysis_protocol", "ablation_plan"):
        checks[d[key]] = file_sha256(within(root, d[key]))
    with Run(loaded) as active:
        emit(
            "offline_analysis_started",
            run_directory=str(active.path),
            protocol=protocol["fingerprint"],
        )
        tables = {key: [] for key in ("modal_cells", "modal_trials", "error_pairs", "k_ablations")}
        snapshots, entries = [], []
        for spec in rd["collections"]:
            _, _, snapshot, sources = benchmarks.benchmark_collection(
                root, spec, ks, base_protocol["allowed_partitions"]
            )
            bank = SampleBank(within(root, spec["bank"]))
            refs = benchmarks.load_references(
                within(root, spec["references"]),
                spec["references_sha256"],
                bank.manifest["question_ids"],
            )
            result = analyze_groups(bank.observations(), refs, ks)
            cp = {c["id"]: c for c in snapshot["checkpoints"]}
            common = {
                k: snapshot[k]
                for k in (
                    "collection_id",
                    "cohort_id",
                    "cohort_fingerprint",
                    "domain",
                    "partition",
                    "bank_fingerprint",
                    "temperature",
                )
            }
            for key in tables:
                tables[key].extend(
                    common | {"checkpoint_sha256": cp[r["checkpoint_id"]]["sha256"]} | r
                    for r in result[key]
                )
            for checkpoint in cp.values():
                entries.append(
                    {
                        "descriptor": descriptor(
                            snapshot, bank.manifest, checkpoint, spec["references_sha256"]
                        ),
                        "trials": [
                            r
                            for r in result["benchmark_trials"]
                            if r["checkpoint_id"] == checkpoint["id"]
                        ],
                    }
                )
            bank.assert_unchanged()
            snapshots.append(snapshot)
            for name, sha in sources.items():
                if name in checks and checks[name] != sha:
                    raise ValueError("Conflicting analysis source checksums")
                checks[name] = sha
            active.log(
                "collection_analyzed",
                collection_id=spec["id"],
                trial_prefixes=len(result["modal_trials"]),
            )
            emit(
                "offline_analysis_collection_completed",
                collection_id=spec["id"],
                trial_prefixes=len(result["modal_trials"]),
                error_pairs=len(result["error_pairs"]),
            )
        budget = validate_plan(plan, snapshots, ks)
        audit, contrasts = factor_ablations(entries, ks)
        art = active.path / "artifacts/analysis"
        art.mkdir(parents=True, exist_ok=False)
        for key in ("modal_cells", "error_pairs", "k_ablations"):
            benchmarks.dump_csv(art / f"{key}.csv", tables[key])
        write_rows(art / "modal_trials.scored.jsonl", tables["modal_trials"])
        benchmarks.dump_csv(art / "factor_pair_audit.csv", audit)
        benchmarks.dump_csv(art / "factor_ablations.csv", contrasts)
        manifest = {
            "schema_version": 1,
            "work_package": "WP10.2",
            "collections": snapshots,
            "factor_descriptors": [e["descriptor"] for e in entries],
            "source_file_checksums": checks,
        }
        manifest["fingerprint"] = config_digest(manifest)
        write_json(art / "input_manifest.json", manifest)
        report = {
            "schema_version": 1,
            "work_package": "WP10.2",
            "status": "offline_diagnostics_verified",
            "protocol": protocol,
            "input_manifest_fingerprint": manifest["fingerprint"],
            "collections": snapshots,
            "modal_cells": tables["modal_cells"],
            "error_pairs": tables["error_pairs"],
            "k_ablations": tables["k_ablations"],
            "factor_pair_audit": audit,
            "factor_ablations": contrasts,
            "factor_status": {
                axis: "controlled_contrasts_available"
                if any(r["factor"] == field for r in contrasts)
                else "no_controlled_contrast_collected"
                for axis, field in (
                    ("checkpoint", "checkpoint_sha256"),
                    ("temperature", "temperature"),
                )
            },
            "prospective_collection": {"plan": plan, **budget},
            "activities": {
                "new_model_inference": False,
                "training": False,
                "calibration_fit": False,
                "threshold_selection": False,
                "policy_replay": False,
                "collection_plan_executed": False,
            },
            "online_latency_ms": None,
            "online_vram_bytes": None,
            "interpretation": (
                "Finite-bank retrospective diagnostics on calibration_fit only. "
                "Stable/wrong-answer agreement is distinct from binary-error correlation; "
                "phi is null for constant margins. Seeds/prefixes reuse questions. "
                "No infinite-K limit, causal dependence, effective sample size or held-out "
                "efficacy claim. Prospective factor collection is not executed."
            ),
        }
        report["figures"] = plot_diagnostics(tables["modal_cells"], tables["error_pairs"], art)
        write_json(art / "analysis_results.json", report)
        for name, sha in checks.items():
            if file_sha256(within(root, name)) != sha:
                raise ValueError("Analysis source changed while scoring")
        active.log(
            "offline_analysis_completed",
            modal_cells=len(tables["modal_cells"]),
            error_pairs=len(tables["error_pairs"]),
            k_ablations=len(tables["k_ablations"]),
        )
        emit(
            "offline_analysis_finished",
            run_directory=str(active.path),
            modal_cells=len(tables["modal_cells"]),
            error_pairs=len(tables["error_pairs"]),
            k_ablations=len(tables["k_ablations"]),
        )
    return active.path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/evaluation/wp10_analysis.json"))
    p.add_argument("--output-root", type=Path)
    a = p.parse_args()
    run(a.config, a.output_root)


if __name__ == "__main__":
    main()
