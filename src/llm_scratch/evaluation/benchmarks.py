"""WP10.1 offline benchmark registry, fixed cohorts and reproducible JSON/CSV exports."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.evaluation.metrics import PROTOCOL, evaluate_groups
from llm_scratch.reasoning.answer_extraction import normalize_answer
from llm_scratch.research.bank_schema import digest, identifier, integer
from llm_scratch.research.confidence_pilot import read_rows, write_rows
from llm_scratch.research.confidence_review import same, within
from llm_scratch.research.sample_bank import SampleBank, emit
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.utils.config import LoadedConfig, config_digest
from llm_scratch.utils.io import write_json
from llm_scratch.utils.logging import Run

PARTITIONS = {"calibration_fit", "calibration_threshold", "evaluation", "synthetic_assessment"}


def verify_document(path, expected):
    d = json.loads(path.read_text(encoding="utf-8"))
    if (
        d.get("fingerprint") != expected
        or config_digest({k: v for k, v in d.items() if k != "fingerprint"}) != expected
    ):
        raise ValueError("Pinned protocol/cohort fingerprint mismatch")
    return d


def cohort_for_bank(root, spec, bank, allowed):
    c = verify_document(within(root, spec["cohort_manifest"]), spec["cohort_fingerprint"])
    if (
        set(c)
        != {
            "schema_version",
            "id",
            "domain",
            "partition",
            "question_ids",
            "questions_fingerprint",
            "pilot_plan",
            "fingerprint",
        }
        or c["schema_version"] != 1
        or not identifier(c["id"])
        or c["domain"] not in {"model_validation", "authored_fixture"}
        or c["partition"] not in allowed
        or c["partition"] not in PARTITIONS
    ):
        raise ValueError("Cohort schema/partition is not authorized by this benchmark protocol")
    questions = read_rows(bank.root / "questions.jsonl")
    fp = config_digest(sorted(questions, key=lambda q: q["question_id"]))
    if (
        not digest(c["questions_fingerprint"])
        or c["questions_fingerprint"] != fp
        or c["question_ids"] != bank.manifest["question_ids"]
    ):
        raise ValueError("Bank questions do not match the frozen cohort")
    provenance = "declared_frozen_cohort"
    checks = {spec["cohort_manifest"]: file_sha256(within(root, spec["cohort_manifest"]))}
    if c["pilot_plan"] is not None:
        p = c["pilot_plan"]
        if set(p) != {"path", "fingerprint"}:
            raise ValueError("Invalid pilot cohort provenance")
        plan_path = within(root, p["path"])
        plan = verify_document(plan_path, p["fingerprint"])
        source_questions = plan_path.parent / "questions.jsonl"
        if (
            c["partition"] != "calibration_fit"
            or plan["scope"] != "calibration_fit_pilot_only"
            or plan["question_ids"] != c["question_ids"]
            or plan["files"]["questions.jsonl"] != file_sha256(source_questions)
            or config_digest(sorted(read_rows(source_questions), key=lambda q: q["question_id"]))
            != fp
        ):
            raise ValueError("Pilot plan/question/partition provenance mismatch")
        checks[p["path"]] = file_sha256(plan_path)
        checks[source_questions.relative_to(root).as_posix()] = file_sha256(source_questions)
        provenance = "verified_wp09_calibration_fit_plan"
    return c, provenance, checks


def load_references(path, expected, ids):
    if file_sha256(path) != expected:
        raise ValueError("Benchmark reference checksum mismatch")
    refs = {}
    for r in read_rows(path):
        if (
            set(r) != {"question_id", "split", "canonical_answer"}
            or r["question_id"] not in ids
            or r["question_id"] in refs
            or r["split"] != "validation"
            or not isinstance(r["canonical_answer"], str)
            or normalize_answer(r["canonical_answer"]) != r["canonical_answer"]
        ):
            raise ValueError("Invalid external benchmark reference")
        refs[r["question_id"]] = r["canonical_answer"]
    if set(refs) != set(ids) or file_sha256(path) != expected:
        raise ValueError("Benchmark references must exactly cover frozen questions")
    return refs


def import_policy_evidence(path, expected, bank, cells):
    r = json.loads(path.read_text(encoding="utf-8"))
    if (
        config_digest(r) != expected
        or r.get("work_package") != "WP09.6"
        or r["bank_fingerprint"] != bank.fingerprint
        or len(bank.manifest["checkpoints"]) != 1
    ):
        raise ValueError("Imported policy evidence provenance mismatch")
    rows = r["real_metrics"]
    for c in cells:
        if c["scope"] == "overall" and c["trial_seed"] is None:
            p = next(m for m in rows if m["policy_id"] == f"fixed-k{c['k']}")
            same(
                {
                    "accuracy": c["majority_accuracy_at_k"],
                    "tokens": c["mean_consumed_prefix_tokens"],
                },
                {"accuracy": p["accuracy"], "tokens": p["mean_costs"]["prefix_tokens"]},
            )
    if any(x["policy_id"].startswith("calibrated_threshold") for x in rows):
        raise ValueError("Diagnostic import must not invent real calibrated policy results")
    return [
        {
            "evidence_mode": "imported_wp09_audited_policy_diagnostic",
            "policy_id": m["policy_id"],
            "unique_questions": m["unique_questions"],
            "observations": m["observations"],
            "accuracy": m["accuracy"],
            "mean_draws": m["mean_draws"],
            "prefix_tokens": m["mean_costs"]["prefix_tokens"],
            "batch_tokens": m["mean_costs"]["batch_tokens"],
            "prefix_savings": m["prefix_savings"],
            "batch_savings": m["batch_savings"],
            "wrong_early_stops": m["wrong_early_stops"],
            "avoidable_wrong_early_stops": m["avoidable_wrong_early_stops"],
        }
        for m in rows
    ]


def benchmark_collection(root, spec, ks, allowed):
    bank = SampleBank(within(root, spec["bank"]))
    if bank.fingerprint != spec["bank_fingerprint"]:
        raise ValueError("Pinned benchmark bank fingerprint mismatch")
    c, provenance, checks = cohort_for_bank(root, spec, bank, allowed)
    refs_path = within(root, spec["references"])
    if refs_path.is_relative_to(bank.root):
        raise ValueError("Benchmark gold must stay outside bank")
    refs = load_references(refs_path, spec["references_sha256"], bank.manifest["question_ids"])
    result = evaluate_groups(bank.observations(), refs, ks)
    m = bank.manifest
    cp = {p["id"]: p for p in m["checkpoints"]}
    common = {
        "collection_id": spec["id"],
        "cohort_id": c["id"],
        "cohort_fingerprint": c["fingerprint"],
        "questions_fingerprint": c["questions_fingerprint"],
        "domain": c["domain"],
        "partition": c["partition"],
        "bank_fingerprint": bank.fingerprint,
        "temperature": m["generation"]["temperature"],
        "top_p": m["generation"]["top_p"],
        "top_k": m["generation"]["top_k"],
        "max_new_tokens": m["generation"]["max_new_tokens"],
        "precision": m["precision"],
        "batch_size": m["batch_size"],
    }
    for key in ("cells", "bins", "trials"):
        result[key] = [
            common | {"checkpoint_sha256": cp[r["checkpoint_id"]]["sha256"]} | r
            for r in result[key]
        ]
    policies = []
    if spec["policy_evidence"] is not None:
        p = spec["policy_evidence"]
        path = within(root, p["path"])
        if path.is_relative_to(bank.root):
            raise ValueError("Policy labels must stay outside bank")
        policies = [
            common
            | {
                "checkpoint_id": m["checkpoints"][0]["id"],
                "checkpoint_sha256": m["checkpoints"][0]["sha256"],
            }
            | r
            for r in import_policy_evidence(path, p["fingerprint"], bank, result["cells"])
        ]
        checks[p["path"]] = file_sha256(path)
    checks[spec["references"]] = spec["references_sha256"]
    checks[(bank.root / "manifest.json").relative_to(root).as_posix()] = file_sha256(
        bank.root / "manifest.json"
    )
    for name, entry in m["files"].items():
        checks[(bank.root / name).relative_to(root).as_posix()] = entry["sha256"]
    snapshot = {
        **common,
        "checkpoints": m["checkpoints"],
        "trial_seeds": m["trial_seeds"],
        "available_k": m["candidates_per_question"],
        "question_count": len(m["question_ids"]),
        "partition_provenance": provenance,
        "generation": m["generation"],
        "logprob_protocol": m["logprob_protocol"],
        "bank_runtime": m["runtime"],
        "imported_policy_count": len(policies),
    }
    bank.assert_unchanged()
    return result, policies, snapshot, checks


def dump_csv(path, rows):
    if not rows:
        atomic_text(path, "status\nnot_collected\n")
        return
    columns = list(rows[0])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def plot_cells(cells, output):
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
            and r["trial_seed"] is None
        ]
        folder = output / "figures" / collection / cp
        folder.mkdir(parents=True, exist_ok=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        try:
            for key, label, marker in [
                ("sampled_at_1_accuracy", "Sampled first answer", "o"),
                ("majority_accuracy_at_k", "Plurality winner", "s"),
                ("coverage_at_k", "Observed coverage@K", "^"),
                ("candidate_accuracy_at_k", "Candidate accuracy", "x"),
            ]:
                axes[0].plot(
                    [r["k"] for r in rows], [r[key] for r in rows], marker=marker, label=label
                )
            for key, label, marker in [
                ("mean_agreement", "Raw agreement", "o"),
                ("raw_agreement_ece", "Raw ECE", "x"),
                ("raw_agreement_brier", "Raw Brier", "s"),
            ]:
                axes[1].plot(
                    [r["k"] for r in rows], [r[key] for r in rows], marker=marker, label=label
                )
            for ax in axes:
                ax.set_xscale("log", base=2)
                ax.set_xticks([r["k"] for r in rows], [str(r["k"]) for r in rows])
                ax.set(xlabel="Ordered prefix K", ylim=(-0.04, 1.04))
                ax.grid(alpha=0.2)
                ax.legend(loc="best", fontsize=8)
            axes[0].set_ylabel("Question-weighted rate")
            axes[1].set_ylabel("Uncalibrated descriptive score/metric")
            domain = (
                "MODEL PILOT" if rows[0]["domain"] == "model_validation" else "AUTHORED FIXTURE"
            )
            fig.suptitle(
                f"WP10.1 OFFLINE {domain}: {cp}, T={rows[0]['temperature']}\n"
                f"Partition={rows[0]['partition']}; raw scores are uncalibrated"
            )
            for ext in ("png", "svg"):
                path = folder / f"benchmark_curves.{ext}"
                fig.savefig(path, dpi=160)
                paths.append(path.relative_to(output).as_posix())
        finally:
            plt.close(fig)
    return paths


def load_config(path):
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
            "protocol",
            "protocol_fingerprint",
            "collections",
        }
        or d["schema_version"] != 1
        or set(d["experiment"]) != {"name"}
        or not identifier(d["experiment"]["name"])
        or set(d["reproducibility"]) != {"seed"}
        or not integer(d["reproducibility"]["seed"], 0, 2**32 - 1)
        or set(d["artifacts"]) != {"root"}
        or not isinstance(d["collections"], list)
        or not d["collections"]
    ):
        raise ValueError("Invalid benchmark registry config")
    ids = set()
    keys = {
        "id",
        "bank",
        "bank_fingerprint",
        "cohort_manifest",
        "cohort_fingerprint",
        "references",
        "references_sha256",
        "policy_evidence",
    }
    for s in d["collections"]:
        if (
            set(s) != keys
            or not identifier(s["id"])
            or s["id"] in ids
            or any(
                not digest(s[k])
                for k in ("bank_fingerprint", "cohort_fingerprint", "references_sha256")
            )
            or (
                s["policy_evidence"] is not None
                and (
                    set(s["policy_evidence"]) != {"path", "fingerprint"}
                    or not digest(s["policy_evidence"]["fingerprint"])
                )
            )
        ):
            raise ValueError("Invalid or duplicate benchmark collection")
        ids.add(s["id"])
    if len({s["bank_fingerprint"] for s in d["collections"]}) != len(d["collections"]):
        raise ValueError("Do not duplicate a bank as independent benchmark collections")
    d["project_root"] = str((path.parent / d["project_root"]).resolve())
    d["artifacts"]["root"] = str((path.parent / d["artifacts"]["root"]).resolve())
    return LoadedConfig(d, {}, path)


def prepare(config, output_root=None):
    """Validate the frozen registry and protect sources before creating outputs."""
    loaded = load_config(config)
    d = loaded.data
    root = Path(d["project_root"])
    protocol_path = within(root, d["protocol"])
    protocol = verify_document(protocol_path, d["protocol_fingerprint"])
    if (
        set(protocol)
        != {
            "schema_version",
            "id",
            "metric_protocol",
            "ks",
            "reliability_bin_edges",
            "allowed_partitions",
            "mode",
            "definitions",
            "deferred",
            "fingerprint",
        }
        or protocol["schema_version"] != 1
        or protocol["metric_protocol"] != PROTOCOL
        or protocol["mode"] != "offline_bank"
        or protocol["reliability_bin_edges"] != [i / 10 for i in range(11)]
        or not protocol["ks"]
        or protocol["ks"] != sorted(set(protocol["ks"]))
        or any(not integer(k, 1, 16) for k in protocol["ks"])
        or not protocol["allowed_partitions"]
        or not set(protocol["allowed_partitions"]) <= PARTITIONS
    ):
        raise ValueError("Invalid frozen offline benchmark protocol")
    if output_root is not None:
        d["artifacts"]["root"] = str(Path(output_root).resolve())
    target = Path(d["artifacts"]["root"])
    protected = [protocol_path.parent] if protocol_path.parent != root else []
    for s in d["collections"]:
        protected.append(within(root, s["bank"]))
        cohort_path = within(root, s["cohort_manifest"])
        cohort = verify_document(cohort_path, s["cohort_fingerprint"])
        for folder in (cohort_path.parent, within(root, s["references"]).parent):
            if folder != root:
                protected.append(folder)
        if type(cohort.get("pilot_plan")) is dict:
            folder = within(root, cohort["pilot_plan"]["path"]).parent
            if folder != root:
                protected.append(folder)
        if s["policy_evidence"] is not None:
            protected.append(within(root, s["policy_evidence"]["path"]).parent)
    if any(target.is_relative_to(p) for p in protected):
        raise ValueError("Benchmark outputs must stay outside frozen bank/evidence roots")
    return loaded, root, protocol


def run(config, output_root=None):
    loaded, root, protocol = prepare(config, output_root)
    d = loaded.data
    protocol_path = within(root, d["protocol"])
    with Run(loaded) as active:
        emit("benchmark_started", run_directory=str(active.path), mode="offline_bank")
        cells, bins, trials, policies, snapshots = [], [], [], [], []
        checks = {d["protocol"]: file_sha256(protocol_path)}
        for s in d["collections"]:
            result, imported, snapshot, catalog = benchmark_collection(
                root, s, protocol["ks"], protocol["allowed_partitions"]
            )
            cells.extend(result["cells"])
            bins.extend(result["bins"])
            trials.extend(result["trials"])
            policies.extend(imported)
            snapshots.append(snapshot)
            for name, sha in catalog.items():
                if name in checks and checks[name] != sha:
                    raise ValueError("Conflicting registry source checksums")
                checks[name] = sha
            emit(
                "benchmark_collection_completed",
                collection_id=s["id"],
                metric_cells=len(result["cells"]),
                imported_policies=len(imported),
            )
        art = active.path / "artifacts/benchmark"
        art.mkdir(parents=True, exist_ok=False)
        write_rows(art / "trials.scored.jsonl", trials)
        dump_csv(art / "bank_metrics.csv", cells)
        dump_csv(art / "raw_reliability_bins.csv", bins)
        dump_csv(art / "policy_metrics.csv", policies)
        checkpoint_shas = sorted({cp["sha256"] for s in snapshots for cp in s["checkpoints"]})
        temperatures = sorted({s["temperature"] for s in snapshots})
        cohorts = sorted({s["cohort_fingerprint"] for s in snapshots})
        manifest = {
            "schema_version": 1,
            "work_package": "WP10.1",
            "mode": "offline_bank",
            "protocol_fingerprint": protocol["fingerprint"],
            "collections": snapshots,
            "source_file_checksums": checks,
        }
        manifest["fingerprint"] = config_digest(manifest)
        write_json(art / "input_manifest.json", manifest)
        report = {
            "schema_version": 1,
            "work_package": "WP10.1",
            "status": "offline_benchmark_harness_verified",
            "protocol": protocol,
            "input_manifest_fingerprint": manifest["fingerprint"],
            "collections": snapshots,
            "bank_metric_cells": cells,
            "imported_policy_metrics": policies,
            "factor_availability": {
                "checkpoint_shas": checkpoint_shas,
                "temperatures": temperatures,
                "cohort_fingerprints": cohorts,
                "ks": protocol["ks"],
                "checkpoint_comparison": "not_collected_single_checkpoint"
                if len(checkpoint_shas) == 1
                else "data_present_analysis_deferred_wp10_2",
                "temperature_comparison": "not_collected_single_temperature"
                if len(temperatures) == 1
                else "data_present_analysis_deferred_wp10_2",
                "cross_collection_pooling_performed": False,
            },
            "availability": {
                "modal_saturation": "deferred_wp10_2",
                "correlated_errors": "deferred_wp10_2",
                "ablation": "deferred_wp10_2",
                "online_latency_vram": "not_measured_deferred_wp10_3",
                "calibrated_model_metrics": "not_available_no_model_artifact",
            },
            "online_latency_ms": None,
            "online_vram_bytes": None,
            "activities": {
                "new_model_inference": False,
                "training": False,
                "calibration_fit": False,
                "threshold_selection": False,
                "policy_replay": False,
            },
            "interpretation": (
                "Ordered-bank metrics only. Coverage@K is empirical prefix coverage, "
                "not an unbiased pass@K estimator. Seeds reuse questions. "
                "Raw ECE/Brier are descriptive; no calibrated or held-out efficacy claim. "
                "Imported policies remain historical diagnostic evidence."
            ),
        }
        report["figures"] = plot_cells(cells, art)
        write_json(art / "benchmark_results.json", report)
        for name, sha in checks.items():
            if file_sha256(within(root, name)) != sha:
                raise ValueError("Benchmark source changed while scoring")
        active.log(
            "benchmark_completed",
            collections=len(snapshots),
            metric_cells=len(cells),
            trial_rows=len(trials),
        )
        emit(
            "benchmark_finished",
            run_directory=str(active.path),
            metric_cells=len(cells),
            trial_rows=len(trials),
            imported_policy_rows=len(policies),
        )
    return active.path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/evaluation/wp10_benchmark.json"))
    p.add_argument("--output-root", type=Path)
    a = p.parse_args()
    run(a.config, a.output_root)


if __name__ == "__main__":
    main()
