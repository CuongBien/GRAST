"""WP10.3 real online system and policy timings; no reference-answer reads."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.evaluation.benchmarks import cohort_for_bank, dump_csv, verify_document
from llm_scratch.inference.config import GenerationConfig
from llm_scratch.inference.online_policy_profile import (
    measure_policy_request,
    summarize_policy_samples,
    verify_shared_outputs,
)
from llm_scratch.inference.profile_config import ProfileConfig
from llm_scratch.inference.profiling import _telemetry, copy_for_inference_context, profile_matrix
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.research.bank_schema import identifier, integer
from llm_scratch.research.confidence_pilot import read_rows, write_rows
from llm_scratch.research.confidence_review import within
from llm_scratch.research.policy_replay import parse_policies
from llm_scratch.research.sample_bank import SampleBank, _load, _runtime, emit
from llm_scratch.utils.config import LoadedConfig, config_digest
from llm_scratch.utils.environment import inspect_environment
from llm_scratch.utils.io import write_json
from llm_scratch.utils.logging import Run
from llm_scratch.utils.seed import seed_everything

PROTOCOL = "wp10-3-synchronized-online-profiling-v1"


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
            "bank",
            "bank_fingerprint",
            "cohort_manifest",
            "cohort_fingerprint",
            "checkpoint",
        }
        or d["schema_version"] != 1
        or set(d["experiment"]) != {"name"}
        or not identifier(d["experiment"]["name"])
        or set(d["reproducibility"]) != {"seed"}
        or not integer(d["reproducibility"]["seed"], 0, 2**32 - 1)
        or set(d["artifacts"]) != {"root"}
    ):
        raise ValueError("Invalid online profiling config; reference/gold fields are forbidden")
    root = (path.parent / d["project_root"]).resolve()
    d["project_root"] = str(root)
    target = (
        Path(output_root).resolve()
        if output_root is not None
        else (path.parent / d["artifacts"]["root"]).resolve()
    )
    d["artifacts"]["root"] = str(target)
    protocol_path = within(root, d["protocol"])
    p = verify_document(protocol_path, d["protocol_fingerprint"])
    if (
        set(p)
        != {
            "schema_version",
            "id",
            "mode",
            "device",
            "precision",
            "seed",
            "deterministic",
            "num_threads",
            "system_matrix",
            "policy_workload",
            "definitions",
            "fingerprint",
        }
        or p["schema_version"] != 1
        or p["id"] != PROTOCOL
        or p["mode"] != "online_measured_no_gold"
        or p["precision"] != "float32"
        or p["seed"] != d["reproducibility"]["seed"]
        or p["deterministic"] is not True
        or not integer(p["num_threads"], 1)
    ):
        raise ValueError("Unsupported frozen online protocol")
    matrix = ProfileConfig(**p["system_matrix"], precision=p["precision"], device=p["device"])
    bank = SampleBank(within(root, d["bank"]))
    if bank.fingerprint != d["bank_fingerprint"] or bank.manifest["precision"] != p["precision"]:
        raise ValueError("Online bank fingerprint/precision mismatch")
    cohort, provenance, checks = cohort_for_bank(root, d, bank, ["calibration_fit"])
    w = p["policy_workload"]
    if (
        set(w)
        != {
            "question_ids",
            "questions_fingerprint",
            "selection_rule",
            "trial_seeds",
            "batch_size",
            "max_draws",
            "warmup",
            "repeats",
            "policies",
            "dedicated_greedy",
        }
        or not w["question_ids"]
        or len(set(w["question_ids"])) != len(w["question_ids"])
        or not set(w["question_ids"]) <= set(bank.manifest["question_ids"])
        or not w["trial_seeds"]
        or len(set(w["trial_seeds"])) != len(w["trial_seeds"])
        or not set(w["trial_seeds"]) <= set(bank.manifest["trial_seeds"])
        or any(not integer(w[k], 1) for k in ("warmup", "repeats", "batch_size", "max_draws"))
        or w["max_draws"] != bank.manifest["candidates_per_question"]
        or w["batch_size"] != bank.manifest["batch_size"]
        or w["max_draws"] % w["batch_size"]
        or w["dedicated_greedy"] is not True
    ):
        raise ValueError("Online policy workload differs from fixed source batch/seed layout")
    policies = parse_policies(w["policies"], w["max_draws"])
    if "greedy" in {x.id for x in policies}:
        raise ValueError("Greedy must be a dedicated request")
    lookup = {q["question_id"]: q for q in read_rows(bank.root / "questions.jsonl")}
    questions = [lookup[q] for q in w["question_ids"]]
    if config_digest(questions) != w["questions_fingerprint"]:
        raise ValueError("Frozen online question content mismatch")
    cp = d["checkpoint"]
    if set(cp) != {"id", "kind", "path", "sha256"} or not any(
        all(c[k] == cp[k] for k in ("id", "kind", "sha256")) for c in bank.manifest["checkpoints"]
    ):
        raise ValueError("Online checkpoint must match the pinned bank descriptor")
    checkpoint = (root / cp["path"]).resolve()
    if not checkpoint.is_relative_to(root):
        raise ValueError("Checkpoint escaped project root")
    protected = [bank.root, checkpoint.parent]
    for file in (path, protocol_path, within(root, d["cohort_manifest"])):
        if file.parent != root:
            protected.append(file.parent)
    cplan = verify_document(within(root, d["cohort_manifest"]), d["cohort_fingerprint"])[
        "pilot_plan"
    ]
    if cplan is not None:
        protected.append(within(root, cplan["path"]).parent)
    if any(target.is_relative_to(folder) for folder in protected):
        raise ValueError("Online outputs must stay outside frozen inputs/checkpoint roots")
    for name, entry in bank.manifest["files"].items():
        checks[(bank.root / name).relative_to(root).as_posix()] = entry["sha256"]
    checks[(bank.root / "manifest.json").relative_to(root).as_posix()] = file_sha256(
        bank.root / "manifest.json"
    )
    checks[d["protocol"]] = file_sha256(protocol_path)
    checks[cp["path"]] = cp["sha256"]
    return (
        LoadedConfig(d, {}, path),
        root,
        p,
        matrix,
        bank,
        cohort,
        provenance,
        questions,
        policies,
        checks,
    )


def policy_workload(model, codec, bank, questions, protocol, policies, log):
    w = protocol["policy_workload"]
    generation = GenerationConfig(**bank.manifest["generation"])
    device = model.token_embedding.weight.device
    cp = next(c for c in bank.manifest["checkpoints"] if c["id"] == protocol["checkpoint_id"])
    source = {
        (g.question_id, g.trial_seed): g for g in bank.observations() if g.checkpoint_id == cp["id"]
    }
    methods = [("greedy", None), *[(p.id, p) for p in policies]]
    rows, telemetry = [], []
    case = 0
    for q in questions:
        prompt = encode_reasoning_prompt(codec, q["question"])
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        for seed in w["trial_seeds"]:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            before = _telemetry(device)
            expected, signatures = {}, {}
            for repeat in range(-w["warmup"], w["repeats"]):
                rotation = (case + repeat) % len(methods)
                for policy_id, policy in methods[rotation:] + methods[:rotation]:
                    log(
                        "online_request_started",
                        question_id=q["question_id"],
                        trial_seed=seed,
                        policy_id=policy_id,
                        repeat=repeat,
                        warmup=repeat < 0,
                    )
                    sample = measure_policy_request(
                        model,
                        codec,
                        q,
                        ids,
                        mask,
                        generation,
                        checkpoint_sha256=cp["sha256"],
                        trial_seed=seed,
                        batch_size=w["batch_size"],
                        max_draws=w["max_draws"],
                        policy=policy,
                    )
                    if repeat >= 0:
                        if (
                            policy_id in signatures
                            and signatures[policy_id] != sample["output_fingerprint"]
                        ):
                            raise AssertionError("Repeated online request changed outputs/decision")
                        signatures[policy_id] = sample["output_fingerprint"]
                        if policy is not None:
                            verify_shared_outputs(sample, expected)
                            stored = source[(q["question_id"], seed)].candidates
                            match = all(
                                list(stored[i].generated_ids) == tokens
                                for i, tokens in enumerate(sample["generated_ids"])
                            )
                        else:
                            match = None
                        row = {
                            "question_id": q["question_id"],
                            "difficulty": q["difficulty"],
                            "prompt_tokens": len(prompt),
                            "prompt_ids_sha256": config_digest(prompt),
                            "trial_seed": seed,
                            "repeat": repeat,
                            "policy_id": policy_id,
                            "case_order": case,
                            "method_order": (methods.index((policy_id, policy)) - rotation)
                            % len(methods),
                            "stored_bank_tokens_match": match,
                            **sample,
                        }
                        rows.append(row)
                    log(
                        "online_request_completed",
                        question_id=q["question_id"],
                        trial_seed=seed,
                        policy_id=policy_id,
                        repeat=repeat,
                        decision_latency_ms=sample["decision_latency_ms"],
                        logical_draws=sample["logical_draws"],
                        launched_candidates=sample["launched_candidates"],
                    )
            telemetry.append(
                {
                    "question_id": q["question_id"],
                    "trial_seed": seed,
                    "before": before,
                    "after": _telemetry(device),
                }
            )
            case += 1
    return rows, telemetry


def plots(system_records, policies, output, domain):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    try:
        for mode in ("cached", "uncached"):
            rows = sorted(
                [r for r in system_records if r["mode"] == mode], key=lambda r: r["prompt_length"]
            )
            for ax, key, label in zip(
                axes.flat,
                ("ttft_ms", "next_token_latency_ms", "decode_tokens_per_second", "vram_bytes"),
                (
                    "TTFT p50 (ms)",
                    "Next-token p50 (ms)",
                    "Decode tokens/s p50",
                    "Peak allocated (MiB)",
                ),
                strict=True,
            ):
                values = [
                    (
                        r["summary"][key]["peak_allocated"]["max"] / 2**20
                        if r["summary"][key] is not None
                        else None
                    )
                    if key == "vram_bytes"
                    else r["summary"][key]["p50"]
                    for r in rows
                ]
                if all(v is not None for v in values):
                    ax.plot([r["prompt_length"] for r in rows], values, marker="o", label=mode)
                elif mode == "cached":
                    ax.text(0.5, 0.5, "CPU: VRAM not measured", ha="center", transform=ax.transAxes)
                ax.set(xlabel="Synthetic prompt tokens", ylabel=label)
                ax.set_xscale("log", base=2)
                ax.set_xticks(
                    [r["prompt_length"] for r in rows], [str(r["prompt_length"]) for r in rows]
                )
                ax.grid(alpha=0.2)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=8)
        fig.suptitle(
            f"WP10.3 ONLINE {domain}: fixed-budget system workload\n"
            "Real weights; context extension is not a quality claim"
        )
        for ext in ("png", "svg"):
            path = output / f"system_profile.{ext}"
            fig.savefig(path, dpi=160)
            paths.append(path.name)
    finally:
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    try:
        labels = [r["policy_id"] for r in policies]
        x = list(range(len(labels)))
        axes[0].bar(x, [r["decision_latency_ms"]["p50"] for r in policies], label="p50")
        axes[0].plot(x, [r["decision_latency_ms"]["p95"] for r in policies], "kx", label="p95")
        axes[0].set_ylabel("Measured decision latency (ms)")
        axes[0].legend()
        axes[1].bar(
            [i - 0.2 for i in x],
            [r["mean_consumed_prefix_tokens"] for r in policies],
            width=0.4,
            label="Consumed prefix",
        )
        axes[1].bar(
            [i + 0.2 for i in x],
            [r["mean_physical_generated_tokens"] for r in policies],
            width=0.4,
            label="All launched rows",
        )
        axes[1].set_ylabel("Mean generated tokens")
        axes[1].legend(fontsize=8)
        if all(r["vram_bytes"] is not None for r in policies):
            axes[2].bar(x, [r["vram_bytes"]["peak_allocated"]["max"] / 2**20 for r in policies])
        else:
            axes[2].text(
                0.5, 0.5, "CPU: VRAM not measured", ha="center", transform=axes[2].transAxes
            )
        axes[2].set_ylabel("Max peak allocated (MiB)")
        for ax in axes:
            ax.set_xticks(x, labels, rotation=25, ha="right")
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle(
            f"WP10.3 ONLINE {domain}: batch-aware policy workload\n"
            "Greedy B1; sampled batch layout fixed to source bank; unused suffix is charged"
        )
        for ext in ("png", "svg"):
            path = output / f"policy_profile.{ext}"
            fig.savefig(path, dpi=160)
            paths.append(path.name)
    finally:
        plt.close(fig)
    return paths


def run(config, output_root=None):
    loaded, root, p, matrix, bank, cohort, provenance, questions, policies, checks = prepare(
        config, output_root
    )
    with Run(loaded) as active:
        seed_everything(p["seed"], deterministic=p["deterministic"], num_threads=p["num_threads"])
        environment = inspect_environment(p["device"])
        if not environment["validation"]["ok"]:
            raise RuntimeError(environment["validation"]["errors"])
        write_json(active.path / "artifacts/environment.json", environment)
        emit(
            "online_profiling_started",
            run_directory=str(active.path),
            device=p["device"],
            question_count=len(questions),
        )
        cp_spec = loaded.data["checkpoint"] | {
            "path": str((root / loaded.data["checkpoint"]["path"]).resolve())
        }
        codec = ByteBPETokenizer.load(bank.root / "tokenizer")
        source, checkpoint = _load(cp_spec, codec)
        if checkpoint != next(
            c for c in bank.manifest["checkpoints"] if c["id"] == checkpoint["id"]
        ):
            raise ValueError("Loaded model descriptor differs from frozen bank")
        original_context = source.config.context_length
        extended = copy_for_inference_context(source, matrix.context_length)
        if not all(
            torch.equal(a, b)
            for a, b in zip(source.parameters(), extended.parameters(), strict=True)
        ):
            raise AssertionError("Inference context copy changed weights")
        extended.to(p["device"]).eval()
        art = active.path / "artifacts/online"
        art.mkdir(parents=True, exist_ok=False)

        def save(record):
            write_json(art / f"L{record['prompt_length']}_{record['mode']}.json", record)
            active.log(
                "system_condition_completed",
                length=record["prompt_length"],
                mode=record["mode"],
                summary=record["summary"],
            )
            emit(
                "system_condition_completed",
                length=record["prompt_length"],
                mode=record["mode"],
                ttft_p50_ms=record["summary"]["ttft_ms"]["p50"],
            )

        system = profile_matrix(extended, matrix, seed=p["seed"], on_condition=save)
        del extended
        gc.collect()
        if p["device"] == "cuda":
            torch.cuda.empty_cache()
        source.to(p["device"]).eval()

        def log(event, **fields):
            active.log(event, **fields)
            emit(event, **fields)

        samples, telemetry = policy_workload(
            source, codec, bank, questions, p | {"checkpoint_id": checkpoint["id"]}, policies, log
        )
        summaries = summarize_policy_samples(samples)
        write_rows(art / "policy_requests.jsonl", samples)
        csv_rows = [
            {
                "policy_id": r["policy_id"],
                "requests": r["measured_requests"],
                "ttft_p50_ms": r["ttft_ms"]["p50"],
                "decision_p50_ms": r["decision_latency_ms"]["p50"],
                "decision_p95_ms": r["decision_latency_ms"]["p95"],
                "physical_tokens_s_p50": r["physical_tokens_per_second"]["p50"],
                "mean_draws": r["mean_logical_draws"],
                "mean_launched": r["mean_launched_candidates"],
                "mean_prefix_tokens": r["mean_consumed_prefix_tokens"],
                "mean_physical_tokens": r["mean_physical_generated_tokens"],
                "peak_allocated_bytes": r["vram_bytes"]["peak_allocated"]["max"]
                if r["vram_bytes"]
                else None,
                "peak_reserved_bytes": r["vram_bytes"]["peak_reserved"]["max"]
                if r["vram_bytes"]
                else None,
                "stored_bank_match_status": r["stored_bank_match_status"],
            }
            for r in summaries
        ]
        dump_csv(art / "policy_summary.csv", csv_rows)
        dump_csv(
            art / "system_summary.csv",
            [
                {
                    "length": r["prompt_length"],
                    "mode": r["mode"],
                    "ttft_p50_ms": r["summary"]["ttft_ms"]["p50"],
                    "next_token_p50_ms": r["summary"]["next_token_latency_ms"]["p50"],
                    "decode_tokens_s_p50": r["summary"]["decode_tokens_per_second"]["p50"],
                    "peak_allocated_bytes": r["summary"]["vram_bytes"]["peak_allocated"]["max"]
                    if r["summary"]["vram_bytes"]
                    else None,
                }
                for r in system
            ],
        )
        manifest = {
            "schema_version": 1,
            "work_package": "WP10.3",
            "source_file_checksums": checks,
            "bank_fingerprint": bank.fingerprint,
            "cohort": cohort,
            "partition_provenance": provenance,
            "checkpoint": checkpoint,
            "question_ids": p["policy_workload"]["question_ids"],
            "questions_fingerprint": p["policy_workload"]["questions_fingerprint"],
            "source_bank_runtime": bank.manifest["runtime"],
            "execution_runtime": _runtime(source.token_embedding.weight.device),
        }
        manifest["fingerprint"] = config_digest(manifest)
        write_json(art / "input_manifest.json", manifest)
        report = {
            "schema_version": 1,
            "work_package": "WP10.3",
            "status": "online_measured",
            "domain": cohort["domain"],
            "partition": cohort["partition"],
            "protocol": p,
            "input_manifest_fingerprint": manifest["fingerprint"],
            "checkpoint": checkpoint,
            "context_override": {
                "source_context": original_context,
                "system_context": matrix.context_length,
                "policy_context": source.config.context_length,
                "weights_equal_before_device_transfer": True,
                "trained_long_context_claim": False,
            },
            "generation": bank.manifest["generation"],
            "execution_runtime": manifest["execution_runtime"],
            "system_records": system,
            "policy_summaries": summaries,
            "policy_request_count": len(samples),
            "telemetry": telemetry,
            "activities": {
                "online_model_inference": True,
                "training": False,
                "calibration_fit": False,
                "threshold_selection": False,
                "reference_reads": False,
                "offline_replay_timed_as_inference": False,
            },
            "calibrated_online_policies": "skipped_no_real_calibrator_or_locked_threshold",
            "accuracy": None,
            "interpretation": (
                "Warm synchronized host-observed wall clock on this runtime only; "
                "includes observer overhead. Policy physical batches/unused suffix charged. "
                "No gold/accuracy scoring or claim that offline prefix-token savings equal "
                "online latency savings. Fixed-budget synthetic and EOS policy workloads "
                "have different timing scopes; no direct throughput pooling. "
                "Timing noise retained, not bitwise reproducible."
            ),
        }
        report["figures"] = plots(
            system,
            summaries,
            art,
            "MODEL PILOT" if cohort["domain"] == "model_validation" else "AUTHORED FIXTURE",
        )
        write_json(art / "online_results.json", report)
        bank.assert_unchanged()
        for name, sha in checks.items():
            if file_sha256((root / name).resolve()) != sha:
                raise ValueError("Online profiling source/checkpoint changed during run")
        active.log(
            "online_profiling_completed",
            system_conditions=len(system),
            policy_requests=len(samples),
        )
        emit(
            "online_profiling_finished",
            run_directory=str(active.path),
            system_conditions=len(system),
            policy_requests=len(samples),
        )
    return active.path


def render_report(report_path, output):
    """Recreate figures from stored measurements, without loading any model."""
    report_path, output = Path(report_path).resolve(), Path(output).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("work_package") != "WP10.3" or report.get("domain") not in {
        "model_validation",
        "authored_fixture",
    }:
        raise ValueError("Expected a WP10.3 measured report")
    output.mkdir(parents=True, exist_ok=False)
    paths = plots(
        report["system_records"],
        report["policy_summaries"],
        output,
        "MODEL PILOT" if report["domain"] == "model_validation" else "AUTHORED FIXTURE",
    )
    write_json(
        output / "plot_source.json",
        {
            "report_sha256": file_sha256(report_path),
            "mode": "render_existing_measurements_no_inference",
            "figures": paths,
        },
    )
    emit(
        "online_profile_figures_rendered",
        output=str(output),
        report_sha256=file_sha256(report_path),
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, default=Path("configs/evaluation/wp10_online.json"))
    source.add_argument("--report", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.report:
        if args.output_root is None:
            parser.error("--report requires a new --output-root directory")
        render_report(args.report, args.output_root)
    else:
        run(args.config, args.output_root)


if __name__ == "__main__":
    main()
