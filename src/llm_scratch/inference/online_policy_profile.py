"""Measured batch-aware policy requests. Gold and offline timings are not inputs."""

from __future__ import annotations

import time
from dataclasses import replace
from statistics import mean

import torch

from llm_scratch.evaluation.latency_vram import distribution
from llm_scratch.inference.generate import generate
from llm_scratch.inference.profiling import _memory, _synchronize
from llm_scratch.reasoning.stopping import evaluate_prefix
from llm_scratch.research.bank_schema import (
    CandidateObservation,
    PolicyObservation,
    describe_output,
    generation_seed,
    integer,
)
from llm_scratch.utils.config import config_digest


def measure_policy_request(
    model,
    codec,
    question,
    ids,
    mask,
    generation,
    *,
    checkpoint_sha256,
    trial_seed,
    batch_size,
    max_draws,
    policy=None,
):
    """Completed physical batches are paid for, even if only a prefix is used.

    None means dedicated greedy B1. Sampled policies share fixed physical batches
    and per-batch RNG seeds. All D2H/extraction/voting is inside the request clock;
    model loading, tokenization/H2D and comparison to stored bank are outside it.
    """
    if (
        ids.ndim != 2
        or ids.shape[0] != 1
        or mask.shape != ids.shape
        or not integer(batch_size, 1, 16)
        or not integer(max_draws, 1, 16)
        or max_draws % batch_size
        or generation.max_new_tokens < 1
        or (policy is not None and policy.max_draws > max_draws)
        or generation.eos_token_id != codec.eos_token_id
        or generation.pad_token_id != codec.pad_token_id
    ):
        raise ValueError("Invalid online prompt, physical batching or policy budget")
    device = ids.device
    _synchronize(device)
    baseline = _memory(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    batches, candidates, history = [], [], []
    decision = None
    first_candidate = None
    start = time.perf_counter_ns()
    for offset in range(0, max_draws if policy is not None else 1, batch_size):
        count = batch_size if policy is not None else 1
        ticks = []

        def ready(step, token_ids, active, ticks=ticks):
            valid = int(active.sum().item())
            _synchronize(device)
            ticks.append((time.perf_counter_ns(), valid))

        settings = generation if policy is not None else replace(generation, do_sample=False)
        draw_seed = generation_seed(checkpoint_sha256, question["question_id"], trial_seed, offset)
        output = generate(
            model,
            ids.expand(count, -1),
            mask.expand(count, -1),
            config=settings,
            seed=draw_seed,
            use_cache=True,
            on_token=ready,
            return_logprobs=True,
        )
        for row in range(count):
            valid = output.generated_mask[row]
            tokens = output.generated_ids[row][valid].tolist()
            probs = output.generated_logprobs[row][valid].tolist()
            reason = output.finish_reasons[row]
            details = describe_output(tokens, probs, reason, codec)
            candidates.append(
                CandidateObservation(
                    candidate_index=offset + row,
                    generation_seed=draw_seed,
                    batch_start=offset,
                    batch_row=row,
                    batch_size=count,
                    generated_ids=tuple(tokens),
                    generated_logprobs=tuple(probs),
                    finish_reason=reason,
                    **details,
                )
            )
            if first_candidate is None:
                first_candidate = time.perf_counter_ns()
        batches.append(
            {
                "candidate_start": offset,
                "batch_size": count,
                "token_ready_offsets_ns": [t - start for t, _ in ticks],
                "active_token_counts": [n for _, n in ticks],
                "next_token_latencies_ms": [
                    (b[0] - a[0]) / 1e6 for a, b in zip(ticks, ticks[1:], strict=False)
                ],
                "padded_generation_slots": count * len(ticks),
            }
        )
        if policy is None:
            decision = {
                "draws": 1,
                "answer": candidates[0].extracted_answer,
                "stop": True,
                "reason": "dedicated_greedy",
            }
        else:
            consumed = len(history)
            for n in range(consumed + 1, min(len(candidates), policy.max_draws) + 1):
                prefix = PolicyObservation(
                    "online",
                    question["question_id"],
                    question["question"],
                    question["difficulty"],
                    trial_seed,
                    tuple(candidates[:n]),
                )
                step = evaluate_prefix(prefix, policy)
                history.append(step)
                if step["stop"]:
                    decision = step
                    break
        if decision is not None:
            break
    if decision is None:
        raise AssertionError("Bounded online policy failed to stop")
    logical_tokens = sum(c.token_count for c in candidates[: decision["draws"]])
    physical_tokens = sum(c.token_count for c in candidates)
    _synchronize(device)
    end = time.perf_counter_ns()
    memory = _memory(device)
    if memory is not None:
        memory = {
            "baseline_allocated": baseline["allocated"],
            "baseline_reserved": baseline["reserved"],
            "end_allocated": memory["allocated"],
            "end_reserved": memory["reserved"],
            "peak_allocated": torch.cuda.max_memory_allocated(device),
            "peak_reserved": torch.cuda.max_memory_reserved(device),
        }
        memory["peak_allocated_above_baseline"] = memory["peak_allocated"] - baseline["allocated"]
    if physical_tokens != sum(sum(b["active_token_counts"]) for b in batches):
        raise AssertionError("Online generated-token accounting differs from returned masks")
    signature = {
        "generated_ids": [list(c.generated_ids) for c in candidates],
        "draws": decision["draws"],
        "answer": decision["answer"],
        "reason": decision["reason"],
    }
    return {
        "request_elapsed_ns": end - start,
        "decision_latency_ms": (end - start) / 1e6,
        "ttft_ms": batches[0]["token_ready_offsets_ns"][0] / 1e6,
        "first_candidate_ready_ms": (first_candidate - start) / 1e6,
        "logical_draws": decision["draws"],
        "launched_candidates": len(candidates),
        "unused_candidates": len(candidates) - decision["draws"],
        "consumed_prefix_tokens": logical_tokens,
        "physical_generated_tokens": physical_tokens,
        "padded_generation_slots": sum(b["padded_generation_slots"] for b in batches),
        "physical_tokens_per_second": physical_tokens * 1e9 / (end - start),
        "prediction": decision["answer"],
        "stop_reason": decision["reason"],
        "batches": batches,
        "vram_bytes": memory,
        "history": history,
        "generated_ids": signature["generated_ids"],
        "output_fingerprint": config_digest(signature),
    }


def verify_shared_outputs(sample, expected):
    """After timing, check sampled shared prefixes/repeats, no timing assertion."""
    for i, ids in enumerate(sample["generated_ids"]):
        if i in expected and expected[i] != ids:
            raise AssertionError("Online policies/repeats changed a shared sampled candidate")
        expected[i] = ids


def summarize_policy_samples(rows):
    result = []
    for policy_id in sorted({r["policy_id"] for r in rows}):
        selected = [r for r in rows if r["policy_id"] == policy_id]
        summary = {
            "policy_id": policy_id,
            "measured_requests": len(selected),
            "unique_questions": len({r["question_id"] for r in selected}),
            "trial_seeds": sorted({r["trial_seed"] for r in selected}),
        }
        for key in (
            "ttft_ms",
            "first_candidate_ready_ms",
            "decision_latency_ms",
            "physical_tokens_per_second",
        ):
            summary[key] = distribution([r[key] for r in selected])
        intervals = [
            v for r in selected for b in r["batches"] for v in b["next_token_latencies_ms"]
        ]
        summary["next_token_latency_ms"] = distribution(intervals) if intervals else None
        for key in (
            "logical_draws",
            "launched_candidates",
            "unused_candidates",
            "consumed_prefix_tokens",
            "physical_generated_tokens",
            "padded_generation_slots",
        ):
            summary[f"mean_{key}"] = mean(r[key] for r in selected)
        memory = [r["vram_bytes"] for r in selected]
        if any(m is None for m in memory) and not all(m is None for m in memory):
            raise ValueError("Cannot pool CPU and CUDA online measurements")
        summary["vram_bytes"] = (
            {
                k: {"min": min(m[k] for m in memory), "max": max(m[k] for m in memory)}
                for k in memory[0]
            }
            if memory[0] is not None
            else None
        )
        summary["stored_bank_match_status"] = (
            "not_applicable_dedicated_greedy"
            if policy_id == "greedy"
            else (
                "exact_token_ids"
                if all(r["stored_bank_tokens_match"] for r in selected)
                else "different_online_tokens_no_offline_equivalence_claim"
            )
        )
        result.append(summary)
    return result
