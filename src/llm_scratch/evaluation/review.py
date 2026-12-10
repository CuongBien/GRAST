"""WP10.4 reproducible evidence consolidation and bounded acceptance report."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.evaluation import benchmarks, offline_analysis, online_profiling
from llm_scratch.evaluation.benchmarks import dump_csv
from llm_scratch.evaluation.profile_audit import audit_profile
from llm_scratch.research.bank_schema import identifier, integer
from llm_scratch.research.confidence_pilot import read_rows, write_rows
from llm_scratch.research.confidence_review import same, within
from llm_scratch.research.error_analysis import select_failures
from llm_scratch.research.modal_analysis import analyze_groups
from llm_scratch.research.sample_bank import SampleBank, emit
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.utils.config import LoadedConfig, config_digest
from llm_scratch.utils.io import write_json
from llm_scratch.utils.logging import Run

ROLES = {"benchmark", "analysis", "online", "online_timings", "online_receipt", "ablation_plan"}


def pinned(root, spec):
    if set(spec) != {"path", "fingerprint"}:
        raise ValueError("Expected a pinned canonical JSON evidence document")
    path = within(root, spec["path"])
    d = json.loads(path.read_text(encoding="utf-8"))
    if config_digest(d) != spec["fingerprint"]:
        raise ValueError("Review evidence fingerprint mismatch")
    return d, path


def prepare(path, output_root=None):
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
            "registry",
            "evidence",
            "online_raw_requests",
        }
        or d["schema_version"] != 1
        or set(d["experiment"]) != {"name"}
        or not identifier(d["experiment"]["name"])
        or set(d["reproducibility"]) != {"seed"}
        or not integer(d["reproducibility"]["seed"], 0, 2**32 - 1)
        or set(d["artifacts"]) != {"root"}
        or set(d["evidence"]) != ROLES
        or set(d["online_raw_requests"]) != {"path", "sha256"}
    ):
        raise ValueError("Invalid WP10.4 review config")
    root = (path.parent / d["project_root"]).resolve()
    target = (
        Path(output_root).resolve()
        if output_root is not None
        else (path.parent / d["artifacts"]["root"]).resolve()
    )
    d["project_root"], d["artifacts"]["root"] = str(root), str(target)
    ppath = within(root, d["protocol"])
    protocol = benchmarks.verify_document(ppath, d["protocol_fingerprint"])
    if (
        protocol["schema_version"] != 1
        or protocol["id"] != "wp10-4-evidence-consolidation-v1"
        or protocol["allowed_partition"] != "calibration_fit"
        or not integer(protocol["minimum_error_cases"], 5)
        or not integer(protocol["case_k"], 1, 16)
        or protocol["case_seed"] != d["reproducibility"]["seed"]
    ):
        raise ValueError("Unsupported bounded WP10.4 review protocol")
    _, registry_path = pinned(root, d["registry"])
    registry, registry_root, base_protocol = benchmarks.prepare(registry_path, target)
    if (
        registry_root != root
        or len(registry.data["collections"]) != 1
        or base_protocol["allowed_partitions"] != [protocol["allowed_partition"]]
    ):
        raise ValueError("Review admits one frozen calibration_fit collection only")
    evidence, paths = {}, [path, ppath, registry_path]
    checks = {
        d["registry"]["path"]: file_sha256(registry_path),
        d["protocol"]: file_sha256(ppath),
        registry.data["protocol"]: file_sha256(within(root, registry.data["protocol"])),
    }
    for role, spec in d["evidence"].items():
        evidence[role], file = pinned(root, spec)
        checks[spec["path"]] = file_sha256(file)
        paths.append(file)
    raw_path = within(root, d["online_raw_requests"]["path"])
    paths.append(raw_path)
    for file in paths:
        if file.parent != root and target.is_relative_to(file.parent):
            raise ValueError("Review outputs must stay outside frozen evidence roots")
    return LoadedConfig(d, {}, path), root, registry, base_protocol, protocol, evidence, checks


def acceptance(snapshot, cells, profile, failures, factor_status):
    overall = [r for r in cells if r["scope"] == "overall" and r["trial_seed"] is None]
    one_class = all(r["correctness_classes"] == 1 for r in overall)
    return [
        {
            "requirement": "automated_benchmark_and_reproducible_tables_figures",
            "status": "passed",
            "evidence": "Frozen bank metrics and online measurements audited; model-free export.",
        },
        {
            "requirement": "accuracy_coverage_majority_raw_calibration",
            "status": "passed_descriptive_only",
            "evidence": f"{snapshot['question_count']} calibration_fit questions; raw scores only.",
        },
        {
            "requirement": "difficulty_K_seed_analysis",
            "status": "passed_within_pilot",
            "evidence": "Question-weighted strata/prefix metrics; repeated seeds reuse questions.",
        },
        {
            "requirement": "checkpoint_temperature_comparison",
            "status": "not_collected",
            "evidence": str(factor_status),
        },
        {
            "requirement": "modal_saturation_and_error_correlation",
            "status": "finite_bank_only_phi_undefined" if one_class else "descriptive_only",
            "evidence": "Finite-K stability; constant error margins make phi undefined.",
        },
        {
            "requirement": "online_latency_VRAM",
            "status": "passed_local_measured"
            if profile["protocol"]["device"] == "cuda"
            else "authored_CPU_fixture_only",
            "evidence": "Online clocks separate from offline proxies; no A100/serving claim.",
        },
        {
            "requirement": "ablation",
            "status": "partial_K_only",
            "evidence": "Paired K contrasts complete; checkpoint/temperature plan unexecuted.",
        },
        {
            "requirement": "at_least_five_failure_cases",
            "status": "passed",
            "evidence": f"{len(failures)} distinct questions; literal checks are not causal.",
        },
        {
            "requirement": "real_calibrated_and_heldout_efficacy",
            "status": "not_established",
            "evidence": "No real calibrator/locked threshold, held-out scoring or efficacy claim.",
        },
    ]


def reliability_plot(bins, output, domain, k):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [
        b for b in bins if b["scope"] == "overall" and b["trial_seed"] is None and b["k"] == k
    ]
    nonempty = [b for b in selected if b["observations"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    try:
        axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Reference diagonal")
        axes[0].scatter(
            [b["mean_agreement"] for b in nonempty],
            [b["accuracy"] for b in nonempty],
            s=[40 + 500 * b["question_weight_mass"] for b in nonempty],
            label="Nonempty raw-agreement bins",
        )
        axes[0].set(
            xlabel="Mean raw agreement",
            ylabel="Observed plurality accuracy",
            xlim=(-0.04, 1.04),
            ylim=(-0.04, 1.04),
        )
        axes[0].legend(fontsize=8)
        axes[1].bar(
            [(b["lower"] + b["upper"]) / 2 for b in selected],
            [b["question_weight_mass"] for b in selected],
            width=0.085,
        )
        axes[1].set(
            xlabel="Raw agreement bin", ylabel="Question-weight mass", xlim=(0, 1), ylim=(0, 1.04)
        )
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.suptitle(
            f"WP10.4 {domain}: K={k}, calibration_fit\n"
            "Uncalibrated descriptive reliability; empty bins are omitted"
        )
        for ext in ("png", "svg"):
            fig.savefig(output / f"raw_reliability.{ext}", dpi=160)
    finally:
        plt.close(fig)


def render(report, output):
    output.mkdir(parents=True, exist_ok=False)
    domain = "MODEL PILOT" if report["domain"] == "model_validation" else "AUTHORED FIXTURE"
    for name in ("benchmark", "analysis", "online"):
        (output / name).mkdir()
    benchmarks.plot_cells(report["bank_metric_cells"], output / "benchmark")
    offline_analysis.plot_diagnostics(
        report["modal_cells"], report["error_pairs"], output / "analysis"
    )
    online_profiling.plots(
        report["system_records"], report["online_policy_summaries"], output / "online", domain
    )
    reliability_plot(report["reliability_bins"], output, domain, report["case_k"])


def markdown(report):
    lines = [
        "# WP10 evaluation review",
        "",
        f"Domain: {report['domain']}; partition: calibration_fit.",
        "",
        "Engineering/diagnostic review complete; scientific acceptance remains partial.",
        "",
        "## Acceptance",
        "",
        "| Requirement | Status | Evidence |",
        "| --- | --- | --- |",
    ]
    lines.extend(
        f"| {r['requirement']} | {r['status']} | {r['evidence']} |" for r in report["acceptance"]
    )
    lines += [
        "",
        "## Offline accuracy-token trade-off",
        "",
        "Same full pilot; historical audited policies, not new replay or online latency.",
        "",
        "| Policy | Accuracy | Mean draws | Prefix tokens | Charged batch tokens |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {r['policy_id']} | {r['accuracy']:.4f} | {r['mean_draws']:.2f} | "
        f"{r['prefix_tokens']:.2f} | {r['batch_tokens']:.2f} |"
        for r in report["offline_policy_metrics"]
    )
    lines += [
        "",
        "## Online performance — separate profiling subset",
        "",
        "These measured timing summaries are not joined to full-pilot accuracy.",
        "",
        "| Policy | Requests | Decision p50 / p95 ms | Mean prefix / physical tokens |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {r['policy_id']} | {r['measured_requests']} | "
        f"{r['decision_latency_ms']['p50']:.2f} / {r['decision_latency_ms']['p95']:.2f} | "
        f"{r['mean_consumed_prefix_tokens']:.2f} / {r['mean_physical_generated_tokens']:.2f} |"
        for r in report["online_policy_summaries"]
    )
    lines += [
        "",
        "## Illustrative failure cases",
        "",
        "Post-hoc fixed-rule examples; not independent causal failure categories.",
    ]
    for i, c in enumerate(report["failure_cases"], 1):
        text = c["representative_text"]
        fence = "`" * max(3, max((len(s) for s in re.findall(r"`+", text)), default=0) + 1)
        lines += [
            "",
            f"### Case {i}: {c['question_id']}",
            "",
            f"Question: {c['question']}",
            "",
            f"Gold: {c['reference']}; plurality: {c['prediction']}; "
            f"agreement: {c['vote_share']:.4f}; "
            f"correct candidates: {c['correct_candidates_in_prefix']}/{c['k']}.",
            "",
            f"Seed {c['trial_seed']}, candidate {c['representative_candidate_index']}; "
            f"format valid: {c['representative_format_valid']}.",
            "",
            fence + "text",
            text,
            fence,
            "",
            f"Literal trace audit: {c['trace_audit']['status']}.",
        ]
        lines.extend(
            f"- {s['literal']} -> exact result {s['computed_exact']}; correct={s['correct']}"
            for s in c["trace_audit"]["parsed_steps"]
        )
        lines += ["", c["interpretation"]]
    lines += ["", "## Limits", "", report["interpretation"], ""]
    return "\n".join(lines)


def run(config, output_root=None):
    loaded, root, registry, base_protocol, protocol, evidence, checks = prepare(config, output_root)
    with Run(loaded) as active:
        emit("evaluation_review_started", run_directory=str(active.path))
        spec = registry.data["collections"][0]
        fresh, policies, snapshot, catalog = benchmarks.benchmark_collection(
            root, spec, base_protocol["ks"], [protocol["allowed_partition"]]
        )
        bank = SampleBank(within(root, spec["bank"]))
        if len(bank.manifest["checkpoints"]) != 1:
            raise ValueError("Review requires one declared source checkpoint")
        r1, r2, r3 = evidence["benchmark"], evidence["analysis"], evidence["online"]
        for r, phase in ((r1, "WP10.1"), (r2, "WP10.2"), (r3, "WP10.3")):
            if r["work_package"] != phase:
                raise ValueError("Evidence work-package mismatch")
        if protocol["case_k"] != max(base_protocol["ks"]):
            raise ValueError("Failure-case K must equal the frozen observed maximum")
        same(r1["protocol"], base_protocol)
        same(fresh["cells"], r1["bank_metric_cells"])
        same(policies, r1["imported_policy_metrics"])
        same([snapshot], r1["collections"])
        same([snapshot], r2["collections"])
        same(
            r2["factor_status"],
            {
                "checkpoint": "no_controlled_contrast_collected",
                "temperature": "no_controlled_contrast_collected",
            },
        )
        if r2["factor_ablations"] or r2["factor_pair_audit"]:
            raise ValueError("Single-collection review cannot invent controlled factor results")
        refs = benchmarks.load_references(
            within(root, spec["references"]),
            spec["references_sha256"],
            bank.manifest["question_ids"],
        )
        groups = bank.observations()
        analysis = analyze_groups(groups, refs, base_protocol["ks"])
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
        for key in ("modal_cells", "error_pairs", "k_ablations"):
            enriched = [
                common | {"checkpoint_sha256": bank.manifest["checkpoints"][0]["sha256"]} | r
                for r in analysis[key]
            ]
            same(enriched, r2[key])
        emit(
            "offline_evidence_recomputed",
            metric_cells=len(fresh["cells"]),
            modal_cells=len(analysis["modal_cells"]),
            error_pairs=len(analysis["error_pairs"]),
        )
        same(r3["checkpoint"], bank.manifest["checkpoints"][0])
        same(r3["generation"], bank.manifest["generation"])
        if (
            r3["status"] != "online_measured"
            or r3["accuracy"] is not None
            or r3["protocol"]["mode"] != "online_measured_no_gold"
            or r3["calibrated_online_policies"] != "skipped_no_real_calibrator_or_locked_threshold"
        ):
            raise ValueError("Online evidence must retain its measured-only diagnostic scope")
        context = r3["context_override"]
        if (
            context["source_context"]
            != bank.manifest["checkpoints"][0]["model_config"]["context_length"]
            or context["policy_context"] != context["source_context"]
            or context["system_context"] != r3["protocol"]["system_matrix"]["context_length"]
            or context["weights_equal_before_device_transfer"] is not True
            or context["trained_long_context_claim"] is not False
        ):
            raise ValueError("Online context-copy provenance mismatch")
        if r3["domain"] != snapshot["domain"] or r3["partition"] != snapshot["partition"]:
            raise ValueError("Online evidence domain/partition mismatch")
        qids = r3["protocol"]["policy_workload"]["question_ids"]
        lookup = {q["question_id"]: q for q in read_rows(bank.root / "questions.jsonl")}
        if (
            not set(qids) <= set(lookup)
            or config_digest([lookup[q] for q in qids])
            != r3["protocol"]["policy_workload"]["questions_fingerprint"]
        ):
            raise ValueError("Online profiling cohort content mismatch")
        receipt = evidence["online_receipt"]
        raw_spec = loaded.data["online_raw_requests"]
        raw_path = within(root, raw_spec["path"])
        if (
            receipt["work_package"] != "WP10.3"
            or receipt["report_fingerprint"] != config_digest(r3)
            or receipt["files"][raw_spec["path"]] != raw_spec["sha256"]
            or file_sha256(raw_path) != raw_spec["sha256"]
        ):
            raise ValueError("Online raw timing lineage/checksum mismatch")
        if (
            file_sha256(within(root, loaded.data["evidence"]["online"]["path"]))
            != evidence["online_timings"]["report_sha256"]
        ):
            raise ValueError("Published timing/report binding mismatch")
        checks[raw_spec["path"]] = raw_spec["sha256"]
        if "source_run" in receipt:
            archived = {}
            for name in ("run.json", "metadata.json"):
                relative = receipt["source_run"] + "/" + name
                file = within(root, relative)
                if file_sha256(file) != receipt["files"][relative]:
                    raise ValueError("Original online run metadata checksum mismatch")
                checks[relative] = receipt["files"][relative]
                archived[name] = json.loads(file.read_text(encoding="utf-8"))
            if archived["run.json"]["status"] != "completed":
                raise ValueError("Online measurements came from an incomplete run")
            if snapshot["domain"] == "model_validation" and (
                archived["metadata.json"]["git"]["dirty"]
                or archived["metadata.json"]["git"]["commit"] != receipt["implementation_commit"]
            ):
                raise ValueError("Online model-run Git provenance mismatch")
        elif snapshot["domain"] == "model_validation":
            raise ValueError("Real online evidence requires its original run metadata")
        raw = read_rows(raw_path)
        codec = ByteBPETokenizer.load(bank.root / "tokenizer")
        profile = audit_profile(r3, evidence["online_timings"], raw, bank, codec)
        budget = offline_analysis.validate_plan(
            evidence["ablation_plan"], [snapshot], base_protocol["ks"]
        )
        cases = select_failures(
            groups,
            refs,
            k=protocol["case_k"],
            minimum=protocol["minimum_error_cases"],
            seed=protocol["case_seed"],
        )
        emit(
            "profile_and_failure_audit_completed",
            policy_requests=profile["policy_requests"],
            distinct_failure_cases=len(cases),
        )
        for name, sha in catalog.items():
            if name in checks and checks[name] != sha:
                raise ValueError("Conflicting review source checksum")
            checks[name] = sha
        art = active.path / "artifacts/review"
        art.mkdir(parents=True, exist_ok=False)
        criteria = acceptance(snapshot, fresh["cells"], r3, cases, r2["factor_status"])
        manifest = {
            "schema_version": 1,
            "work_package": "WP10.4",
            "source_file_checksums": checks,
            "evidence_fingerprints": {
                k: v["fingerprint"] for k, v in loaded.data["evidence"].items()
            },
            "registry_fingerprint": loaded.data["registry"]["fingerprint"],
            "bank_fingerprint": bank.fingerprint,
            "checkpoint": bank.manifest["checkpoints"][0],
            "cohort_fingerprint": snapshot["cohort_fingerprint"],
        }
        manifest["fingerprint"] = config_digest(manifest)
        report = {
            "schema_version": 1,
            "work_package": "WP10.4",
            "status": "diagnostic_evidence_review_complete",
            "engineering_acceptance": "passed_bounded_scope",
            "scientific_acceptance": "partial_not_heldout_efficacy",
            "domain": snapshot["domain"],
            "partition": snapshot["partition"],
            "protocol": protocol,
            "case_k": protocol["case_k"],
            "input_manifest_fingerprint": manifest["fingerprint"],
            "collection": snapshot,
            "bank_metric_cells": fresh["cells"],
            "reliability_bins": fresh["bins"],
            "offline_policy_metrics": policies,
            "modal_cells": r2["modal_cells"],
            "error_pairs": r2["error_pairs"],
            "k_ablations": r2["k_ablations"],
            "factor_status": r2["factor_status"],
            "prospective_collection": budget,
            "system_records": r3["system_records"],
            "online_policy_summaries": r3["policy_summaries"],
            "online_audit": profile,
            "failure_cases": cases,
            "acceptance": criteria,
            "scopes": {
                "offline_questions": snapshot["question_count"],
                "offline_seeds": snapshot["trial_seeds"],
                "online_questions": len(qids),
                "online_trial_seeds": r3["protocol"]["policy_workload"]["trial_seeds"],
                "online_repeats": r3["protocol"]["policy_workload"]["repeats"],
                "accuracy_latency_cohorts_pooled": False,
            },
            "activities": {
                "new_model_inference": False,
                "training": False,
                "calibration_fit": False,
                "threshold_selection": False,
                "new_policy_replay": False,
                "heldout_scoring": False,
                "prior_decisions_and_timings_audited": True,
            },
            "interpretation": (
                "Engineering/diagnostic evidence is complete within the frozen calibration_fit "
                "pilot. No calibrated or held-out efficacy, infinite-K limit, nondegenerate "
                "error-correlation estimate, controlled checkpoint/temperature result, A100 "
                "performance or concurrent-memory claim. Error cases are illustrative post-hoc "
                "observations; literal-step checks do not establish causal model failures. "
                "Full20 offline accuracy/token metrics remain separate from subset online "
                "clocks. Missing measurements remain explicit; no new collection or training "
                "is launched."
            ),
        }
        write_json(art / "input_manifest.json", manifest)
        write_json(art / "report.json", report)
        write_json(art / "failure_cases.json", cases)
        dump_csv(art / "acceptance.csv", criteria)
        dump_csv(art / "accuracy_token_tradeoff.csv", policies)
        dump_csv(art / "bank_metrics.csv", fresh["cells"])
        dump_csv(art / "reliability_bins.csv", fresh["bins"])
        dump_csv(art / "k_ablations.csv", r2["k_ablations"])
        write_rows(
            art / "online_timing_audit.jsonl",
            [
                {k: v for k, v in r.items() if k not in {"generated_ids", "prediction", "history"}}
                for r in raw
            ],
        )
        atomic_text(art / "report.md", markdown(report))
        render(report, art / "figures")
        bank.assert_unchanged()
        for name, sha in checks.items():
            if file_sha256(within(root, name)) != sha:
                raise ValueError("Review source changed during audit")
        active.log(
            "evaluation_review_completed", failure_cases=len(cases), source_files=len(checks)
        )
        emit(
            "evaluation_review_finished",
            run_directory=str(active.path),
            failure_cases=len(cases),
            scientific_acceptance=report["scientific_acceptance"],
        )
    return active.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, default=Path("configs/evaluation/wp10_review.json"))
    source.add_argument("--report", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.report:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if report.get("work_package") != "WP10.4" or args.output_root is None:
            parser.error("--report requires WP10.4 data and a fresh --output-root")
        render(report, args.output_root)
    else:
        run(args.config, args.output_root)


if __name__ == "__main__":
    main()
