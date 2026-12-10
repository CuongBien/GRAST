"""Offline verification of archived online measurements; no model calls or gold."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

from llm_scratch.evaluation.latency_vram import summarize_samples
from llm_scratch.evaluation.pilot_metrics import extract_generated_final
from llm_scratch.inference.online_policy_profile import summarize_policy_samples
from llm_scratch.reasoning.stopping import evaluate_prefix
from llm_scratch.research.confidence_review import same
from llm_scratch.research.policy_replay import parse_policies
from llm_scratch.utils.config import config_digest


def audit_memory(memory, cuda):
    if not cuda:
        if memory is not None:
            raise ValueError("CPU profiling cannot claim CUDA VRAM")
        return
    if memory is None or any(type(v) is not int or v < 0 for v in memory.values()):
        raise ValueError("Invalid CUDA allocator measurement")
    if (
        memory["peak_allocated"] < max(memory["baseline_allocated"], memory["end_allocated"])
        or memory["peak_reserved"]
        < max(memory["peak_allocated"], memory["baseline_reserved"], memory["end_reserved"])
        or memory["peak_allocated_above_baseline"]
        != memory["peak_allocated"] - memory["baseline_allocated"]
    ):
        raise ValueError("Inconsistent CUDA allocator peaks")


def audit_ticks(sample):
    ticks = sample["token_ready_offsets_ns"]
    if (
        not ticks
        or type(sample["request_elapsed_ns"]) is not int
        or any(type(t) is not int for t in ticks)
        or not 0 < ticks[0]
        or any(a >= b for a, b in zip(ticks, ticks[1:], strict=False))
        or ticks[-1] > sample["request_elapsed_ns"]
    ):
        raise ValueError("Nonmonotonic or out-of-request token timestamps")
    same(sample["ttft_ms"], ticks[0] / 1e6)
    same(
        sample["next_token_latencies_ms"],
        [(b - a) / 1e6 for a, b in zip(ticks, ticks[1:], strict=False)],
    )


def audit_profile(report, sanitized, raw, bank, codec):
    """Check complete grids, actual clocks/costs, repeat IDs and archived decisions."""
    p = report["protocol"]
    matrix, workload = p["system_matrix"], p["policy_workload"]
    cuda = p["device"] == "cuda"
    records = report["system_records"]
    expected = set(product(matrix["prompt_lengths"], ("cached", "uncached")))
    if (
        len(records) != len(expected)
        or {(r["prompt_length"], r["mode"]) for r in records} != expected
    ):
        raise ValueError("Incomplete/duplicate system profiling grid")
    outputs, prompts = {}, {}
    for record in records:
        length = record["prompt_length"]
        if (
            record["batch_size"] != matrix["batch_size"]
            or record["new_tokens"] != matrix["new_tokens"]
            or len(record["samples"]) != matrix["repeats"]
        ):
            raise ValueError("System timing budget/repeats mismatch")
        for sample in record["samples"]:
            audit_ticks(sample)
            audit_memory(sample["vram_bytes"], cuda)
            same(sample["total_ms"], sample["request_elapsed_ns"] / 1e6)
            if (
                len(sample["token_ready_offsets_ns"]) != matrix["new_tokens"]
                or len(sample["generated_ids"]) != matrix["batch_size"]
                or any(len(row) != matrix["new_tokens"] for row in sample["generated_ids"])
            ):
                raise ValueError("System profiling token budget mismatch")
            value = config_digest(sample["generated_ids"])
            if length in outputs and outputs[length] != value:
                raise ValueError("System repeated/cached token equivalence mismatch")
            outputs[length] = value
        if length in prompts and prompts[length] != record["prompt_ids_sha256"]:
            raise ValueError("Cached/uncached prompt mismatch")
        prompts[length] = record["prompt_ids_sha256"]
        same(
            summarize_samples(record["samples"], matrix["batch_size"], matrix["new_tokens"]),
            record["summary"],
        )
    if sanitized["omitted_fields"] != ["generated_ids", "prediction", "history"]:
        raise ValueError("Unexpected sanitized timing schema")
    stripped = [{k: v for k, v in r.items() if k not in sanitized["omitted_fields"]} for r in raw]
    same(stripped, sanitized["policy_requests"])
    policies = {p.id: p for p in parse_policies(workload["policies"], workload["max_draws"])}
    expected = set(
        product(
            workload["question_ids"],
            workload["trial_seeds"],
            range(workload["repeats"]),
            ["greedy", *policies],
        )
    )
    if (
        len(raw) != len(expected)
        or {(r["question_id"], r["trial_seed"], r["repeat"], r["policy_id"]) for r in raw}
        != expected
    ):
        raise ValueError("Incomplete/duplicate online policy timing grid")
    if report["policy_request_count"] != len(raw):
        raise ValueError("Online measured-request count mismatch")
    cp = report["checkpoint"]["id"]
    source = {
        (g.question_id, g.trial_seed): g for g in bank.observations() if g.checkpoint_id == cp
    }
    repeat_ids = {}
    for row in raw:
        case = row["question_id"], row["trial_seed"]
        group = source[case]
        greedy = row["policy_id"] == "greedy"
        if greedy:
            if len(row["generated_ids"]) != 1 or row["logical_draws"] != 1 or row["history"]:
                raise ValueError("Dedicated greedy identity mismatch")
            ids = row["generated_ids"][0]
            reason = "eos" if ids[-1] == codec.eos_token_id else "max_new_tokens"
            prediction = extract_generated_final(ids, codec, reason)["predicted_answer"]
            same(row["prediction"], prediction)
            same(row["stop_reason"], "dedicated_greedy")
        else:
            policy = policies[row["policy_id"]]
            draws = row["logical_draws"]
            launched = ((draws + workload["batch_size"] - 1) // workload["batch_size"]) * workload[
                "batch_size"
            ]
            if (
                row["generated_ids"] != [list(c.generated_ids) for c in group.candidates[:launched]]
                or row["stored_bank_tokens_match"] is not True
            ):
                raise ValueError("Measured sampled tokens differ from frozen source bank")
            history = [evaluate_prefix(group.prefix(n), policy) for n in range(1, draws + 1)]
            if any(s["stop"] for s in history[:-1]) or not history[-1]["stop"]:
                raise ValueError("Archived decision missed its first legal stop")
            same(row["history"], history)
            same(
                {"prediction": row["prediction"], "reason": row["stop_reason"]},
                {"prediction": history[-1]["answer"], "reason": history[-1]["reason"]},
            )
        signature = config_digest(
            {
                "generated_ids": row["generated_ids"],
                "draws": row["logical_draws"],
                "answer": row["prediction"],
                "reason": row["stop_reason"],
            }
        )
        if signature != row["output_fingerprint"]:
            raise ValueError("Archived output signature mismatch")
        key = (*case, row["policy_id"])
        if key in repeat_ids and repeat_ids[key] != signature:
            raise ValueError("Repeated online decision/token mismatch")
        repeat_ids[key] = signature
        audit_memory(row["vram_bytes"], cuda)
        same(row["decision_latency_ms"], row["request_elapsed_ns"] / 1e6)
        same(row["launched_candidates"], len(row["generated_ids"]))
        physical = sum(map(len, row["generated_ids"]))
        same(row["physical_generated_tokens"], physical)
        same(
            row["consumed_prefix_tokens"],
            sum(map(len, row["generated_ids"][: row["logical_draws"]])),
        )
        same(row["unused_candidates"], row["launched_candidates"] - row["logical_draws"])
        same(row["physical_tokens_per_second"], physical * 1e9 / row["request_elapsed_ns"])
        last = 0
        for batch in row["batches"]:
            ticks = batch["token_ready_offsets_ns"]
            counts = batch["active_token_counts"]
            audit_ticks(
                batch | {"request_elapsed_ns": row["request_elapsed_ns"], "ttft_ms": ticks[0] / 1e6}
            )
            if (
                ticks[0] <= last
                or len(counts) != len(ticks)
                or any(type(n) is not int or not 1 <= n <= batch["batch_size"] for n in counts)
                or any(a < b for a, b in zip(counts, counts[1:], strict=False))
            ):
                raise ValueError("Inconsistent batch token-readiness trace")
            last = ticks[-1]
            same(batch["padded_generation_slots"], batch["batch_size"] * len(ticks))
        same(sum(sum(b["active_token_counts"]) for b in row["batches"]), physical)
        same(
            row["padded_generation_slots"],
            sum(b["padded_generation_slots"] for b in row["batches"]),
        )
        same(row["ttft_ms"], row["batches"][0]["token_ready_offsets_ns"][0] / 1e6)
        if not row["ttft_ms"] <= row["first_candidate_ready_ms"] <= row["decision_latency_ms"]:
            raise ValueError("Candidate readiness lies outside request clock")
    same(summarize_policy_samples(raw), report["policy_summaries"])
    return {
        "system_conditions": len(records),
        "policy_requests": len(raw),
        "sampled_bank_matches": sum(r["policy_id"] != "greedy" for r in raw),
        "model_inference": False,
        "gold_reads_in_timing_audit": False,
        "archived_policy_specs": [asdict(p) for p in policies.values()],
    }
