"""Bounded, inference-only arithmetic diagnosis; never reads reserved WP09 partitions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261201
EQUATION = re.compile(r"R1\s*=\s*(-?\d+)\s*([+-])\s*(-?\d+)\s*=\s*(-?\d+)")
QUESTION = re.compile(r"R1 is the (sum|difference) of (\d+) and (\d+)\.")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def emit(event, **data):
    print(json.dumps({"event": event, **data}), flush=True)


def answer(a, b, op):
    return a + b if op == "+" else a - b


def row(a, b, op, cohort, prompt=None, source_id=None):
    value = answer(a, b, op)
    word = "sum" if op == "+" else "difference"
    return {
        "id": digest([cohort, source_id, a, b, op]),
        "cohort": cohort,
        "a": a,
        "b": b,
        "op": op,
        "reference": str(value),
        "reasoning": f"R1 = {a} {op} {b} = {value}.",
        "prompt": prompt
        or f"R1 is the {word} of {a} and {b}. What is R1? Give only the numeric answer.",
        "source_id": source_id,
    }


def band(a):
    return "small" if a <= 30 else "large" if a <= 99 else "three_digit"


def distribution(rows):
    return {
        "rows": len(rows),
        "origins": dict(Counter(r["origin"] for r in rows)),
        "operand_band_pairs": dict(
            Counter(f"{band(r['operands'][0])}/{band(r['operands'][1])}" for r in rows)
        ),
        "operators": dict(Counter(r["expression"]["operator"] for r in rows)),
        "negative_answers": sum(int(r["final_answer"]) < 0 for r in rows),
        "three_digit_answers": sum(abs(int(r["final_answer"])) >= 100 for r in rows),
    }


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "artifacts/easy-recovery-v1/data"
    manifest = read(data / "manifest.json")
    parts = {}
    inputs = {}
    for split in ("train", "selection", "gate"):
        path = data / f"{split}.jsonl"
        if sha(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Recovery input checksum mismatch: {split}")
        parts[split] = jsonl(path)
        inputs[str(path.relative_to(ROOT))] = sha(path)
    occupied = {tuple(sorted(r["operands"])) for records in parts.values() for r in records}
    rows = []
    for origin in ("wp03", "authored"):
        chosen = sorted(
            (r for r in parts["train"] if r["origin"] == origin),
            key=lambda r: digest([SEED, r["question_id"]]),
        )[:16]
        for r in chosen:
            rows.append(
                row(
                    *r["operands"],
                    r["expression"]["operator"],
                    f"train_{origin}",
                    r["prompt"],
                    r["question_id"],
                )
            )
    for r in parts["gate"]:
        rows.append(
            row(
                *r["operands"],
                r["expression"]["operator"],
                f"gate_{r['origin']}",
                r["prompt"],
                r["question_id"],
            )
        )
    # Only the twenty already-scored fit-pilot questions, never the main benchmark directory.
    pilot = ROOT / "artifacts/wp09-2/pilot-inputs-v1/questions.jsonl"
    inputs[str(pilot.relative_to(ROOT))] = sha(pilot)
    pilot_rows = jsonl(pilot)
    if len(pilot_rows) != 20:
        raise ValueError("Expected exactly the already-opened twenty-question fit pilot")
    for r in pilot_rows:
        match = QUESTION.search(r["question"])
        if not match:
            raise ValueError("Pilot question is outside the single-step parser")
        word, a, b = match.groups()
        rows.append(
            row(
                int(a),
                int(b),
                "+" if word == "sum" else "-",
                f"pilot_{r['difficulty']}",
                r["question"],
                r["question_id"],
            )
        )
    strata = [
        ("small_add", range(1, 31), range(1, 31), "+"),
        ("large_add", range(31, 100), range(31, 100), "+"),
        ("cross_add", range(31, 100), range(1, 31), "+"),
        ("small_sub", range(1, 31), range(1, 31), "-"),
        ("large_sub", range(31, 100), range(31, 100), "-"),
        ("cross_sub_positive", range(31, 100), range(1, 31), "-"),
        ("cross_sub_negative", range(1, 31), range(31, 100), "-"),
        ("three_digit_sub", range(100, 121), range(1, 31), "-"),
    ]
    for cohort, aa, bb, op in strata:
        pool = sorted(
            ((a, b) for a in aa for b in bb if tuple(sorted((a, b))) not in occupied),
            key=lambda ab: digest([SEED, cohort, *ab]),
        )
        chosen, seen = [], set()
        for a, b in pool:
            group = tuple(sorted((a, b)))
            if group not in seen:
                chosen.append(row(a, b, op, "authored_" + cohort))
                seen.add(group)
            if len(chosen) == 8:
                break
        if len(chosen) != 8:
            raise ValueError(f"Insufficient distinct diagnostic pairs in {cohort}")
        rows.extend(chosen)
    plan = {
        "schema_version": 1,
        "date": "2026-12-01",
        "scope": "posthoc_development_diagnosis_not_heldout_benchmark",
        "seed": SEED,
        "precision": "float32",
        "batch_size": 8,
        "max_new_tokens": 64,
        "generation": "greedy",
        "inputs": inputs,
        "recovery_distribution": {k: distribution(rs) for k, rs in parts.items()},
        "interventions": ["free", "symbolic_prompt", "gold_operands", "gold_full_trace"],
        "assistance_is_oracle_diagnostic_not_model_accuracy": True,
        "reserved_threshold_evaluation_or_test_files_opened": False,
        "new_training": False,
        "rows": rows,
    }
    write(output / "plan.json", plan)
    emit("plan_frozen", path=str(output), rows=len(rows), fingerprint=digest(plan))


def classify(row, ids, codec, finish_reason):
    from llm_scratch.evaluation.pilot_metrics import extract_generated_final

    score = extract_generated_final(ids, codec, finish_reason)
    match = EQUATION.search(score["generated_text"])
    values = None if match is None else match.groups()
    preserved = bool(
        values and (int(values[0]), values[1], int(values[2])) == (row["a"], row["op"], row["b"])
    )
    arithmetic = bool(
        values and answer(int(values[0]), int(values[2]), values[1]) == int(values[3])
    )
    correct = score["predicted_answer"] == row["reference"]
    if not values:
        failure = "unparsed_trace"
    elif not preserved:
        failure = "operand_or_operator_changed"
    elif not arithmetic:
        failure = "arithmetic_wrong_with_correct_operands"
    elif not correct:
        failure = "final_wrong_after_correct_equation"
    else:
        failure = "correct"
    return score | {
        "correct": correct,
        "equation": None if values is None else list(values),
        "operands_preserved": preserved,
        "displayed_equation_arithmetic_correct": arithmetic,
        "first_failure": failure,
    }


def target_and_scopes(codec, r):
    from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example

    example = encode_sft_example(codec, r["prompt"], r["reasoning"], r["reference"])
    prefix = encode_reasoning_prompt(codec, r["prompt"])
    reasoning = codec.encode(r["reasoning"])
    spans = [(m.start(), m.end()) for m in re.finditer(r"-?\d+", r["reasoning"])]
    # Exclude the register index in R1. Remaining numeric spans are a, b, result.
    assert len(spans) == 4
    tags, offset = [], 0
    for token in reasoning:
        width = len(codec.token_bytes(token))
        indices = [i for i, (lo, hi) in enumerate(spans) if lo < offset + width and hi > offset]
        tags.append(
            "operand"
            if any(i in (1, 2) for i in indices)
            else "result"
            if 3 in indices
            else "syntax"
        )
        offset += width
    tags += ["control", "control"] + ["final"] * len(codec.encode(r["reference"]))
    tags += ["control", "control"]
    target = example["input_ids"][len(prefix) :]
    if len(target) != len(tags) or codec.decode(reasoning) != r["reasoning"]:
        raise ValueError("Teacher-forcing token scope alignment failed")
    return example["input_ids"], len(prefix), target, tags


def run(output, device):
    import torch
    from torch.nn import functional as F

    from llm_scratch.curriculum.evaluation import load_selected
    from llm_scratch.data.tokenizer import ByteBPETokenizer
    from llm_scratch.demo import load_assets
    from llm_scratch.evaluation.capability import left_pad
    from llm_scratch.inference.config import GenerationConfig
    from llm_scratch.inference.generate import generate
    from llm_scratch.reasoning.formatting import encode_reasoning_prompt
    from llm_scratch.utils.environment import git_metadata, inspect_environment, package_fingerprint
    from llm_scratch.utils.seed import seed_everything

    plan = read(output / "plan.json")
    for path, expected in plan["inputs"].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Diagnostic input drift: {path}")
    if (output / "results.json").exists():
        raise ValueError("Refusing to overwrite a completed diagnosis")
    seed_everything(plan["seed"], deterministic=True, num_threads=1)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; no silent fallback")
    assets, _ = load_assets(ROOT / "configs/demo/selected900.json")
    codec = ByteBPETokenizer.load(
        assets["tokenizer"]["path"], expected_fingerprint=assets["tokenizer"]["fingerprint"]
    )
    model, meta = load_selected(assets["checkpoint"]["path"], codec, assets["checkpoint"]["sha256"])
    model = model.to(device=device, dtype=torch.float32).eval()
    rows = plan["rows"]
    write(
        output / "metadata.json",
        {
            "git": git_metadata(ROOT),
            "environment": inspect_environment(device),
            "package": package_fingerprint(),
            "checkpoint": meta["sha256"],
            "tokenizer": codec.fingerprint,
            "plan_sha256": sha(output / "plan.json"),
            "script_sha256": sha(__file__),
            "started_utc": datetime.now(UTC).isoformat(),
        },
    )
    policy = GenerationConfig(
        max_new_tokens=64, eos_token_id=codec.eos_token_id, pad_token_id=codec.pad_token_id
    )
    records = []
    for mode in plan["interventions"]:
        eligible = (
            rows
            if mode == "free"
            else [
                r
                for r in rows
                if r["cohort"].startswith("authored_")
                or (mode != "symbolic_prompt" and r["cohort"].startswith("pilot_"))
            ]
        )
        for start in range(0, len(eligible), 8):
            batch = eligible[start : start + 8]
            prefixes, supplied = [], []
            for r in batch:
                question = (
                    f"What is {r['a']} {r['op']} {r['b']}?"
                    if mode == "symbolic_prompt"
                    else r["prompt"]
                )
                prefix = encode_reasoning_prompt(codec, question)
                extra = []
                if mode == "gold_operands":
                    extra = codec.encode(f"R1 = {r['a']} {r['op']} {r['b']} = ")
                if mode == "gold_full_trace":
                    extra = codec.encode(r["reasoning"]) + [
                        codec.special_id("</think>"),
                        codec.special_id("<final>"),
                    ]
                prefixes.append(prefix + extra)
                supplied.append(extra)
            ids, mask = left_pad(prefixes, codec.pad_token_id, device)
            out = generate(model, ids, mask, config=policy, seed=42, use_cache=True)
            for i, r in enumerate(batch):
                generated = out.generated_ids[i][out.generated_mask[i]].tolist()
                full = supplied[i] + generated
                records.append(
                    {
                        "id": r["id"],
                        "cohort": r["cohort"],
                        "mode": mode,
                        "generated_ids": generated,
                        "supplied_ids": supplied[i],
                        "finish_reason": out.finish_reasons[i],
                        **classify(r, full, codec, out.finish_reasons[i]),
                    }
                )
            emit("generation", mode=mode, completed=start + len(batch), total=len(eligible))
    teacher = []
    with torch.no_grad():
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            framed = [target_and_scopes(codec, r) for r in batch]
            width = max(len(x[0]) for x in framed)
            ids = torch.tensor(
                [x[0] + [codec.pad_token_id] * (width - len(x[0])) for x in framed], device=device
            )
            mask = torch.tensor(
                [[j < len(x[0]) for j in range(width)] for x in framed], device=device
            )
            logits = model(ids, mask).logits.float()
            for i, (r, (full, offset, target, tags)) in enumerate(zip(batch, framed, strict=True)):
                relevant = logits[i, offset - 1 : len(full) - 1]
                gold = torch.tensor(target, device=device)
                losses = F.cross_entropy(relevant, gold, reduction="none").tolist()
                top1 = relevant.argmax(-1).tolist()
                scopes = {}
                for tag in sorted(set(tags)):
                    ix = [j for j, t in enumerate(tags) if t == tag]
                    scopes[tag] = {
                        "tokens": len(ix),
                        "nll_sum": sum(losses[j] for j in ix),
                        "top1_correct": sum(top1[j] == target[j] for j in ix),
                    }
                free = next(x for x in records if x["id"] == r["id"] and x["mode"] == "free")
                first = next(
                    (
                        j
                        for j, (a, b) in enumerate(zip(free["generated_ids"], target, strict=False))
                        if a != b
                    ),
                    min(len(free["generated_ids"]), len(target)),
                )
                divergence = (
                    "none"
                    if free["generated_ids"] == target
                    else (tags[first] if first < len(tags) else "extra_token")
                )
                teacher.append(
                    {
                        "id": r["id"],
                        "cohort": r["cohort"],
                        "scopes": scopes,
                        "first_free_divergence_scope": divergence,
                    }
                )
            emit("teacher_forcing", completed=start + len(batch), total=len(rows))
    # Same rows, same physical shape: cached reference must reproduce the free IDs.
    probe = rows[:4]
    ids, mask = left_pad(
        [encode_reasoning_prompt(codec, r["prompt"]) for r in probe], codec.pad_token_id, device
    )
    cached = generate(model, ids, mask, config=policy, seed=42, use_cache=True)
    uncached = generate(model, ids, mask, config=policy, seed=42, use_cache=False)
    equivalent = torch.equal(cached.generated_ids, uncached.generated_ids)
    if not equivalent:
        raise ValueError("Diagnostic cached/uncached token mismatch")
    result = {
        "status": "completed",
        "plan_fingerprint": digest(plan),
        "records": records,
        "teacher_forcing": teacher,
        "cached_uncached_probe_exact": equivalent,
        "new_training": False,
        "new_threshold_selection": False,
        "reserved_partitions_opened": False,
    }
    write(output / "results.json", result)
    analyze(output)


def analyze(output):
    result = read(output / "results.json")
    grouped = defaultdict(list)
    for r in result["records"]:
        grouped[(r["cohort"], r["mode"])].append(r)
    metrics = []
    for (cohort, mode), records in sorted(grouped.items()):
        metrics.append(
            {
                "cohort": cohort,
                "mode": mode,
                "n": len(records),
                "correct": sum(r["correct"] for r in records),
                "operands_preserved": sum(r["operands_preserved"] for r in records),
                "equation_arithmetic_correct": sum(
                    r["displayed_equation_arithmetic_correct"] for r in records
                ),
                "first_failure": dict(Counter(r["first_failure"] for r in records)),
            }
        )
    scopes, divergences = {}, {}
    for cohort in sorted({r["cohort"] for r in result["teacher_forcing"]}):
        rs = [r for r in result["teacher_forcing"] if r["cohort"] == cohort]
        scopes[cohort] = {}
        for tag in ("syntax", "control", "operand", "result", "final"):
            items = [r["scopes"][tag] for r in rs]
            n = sum(x["tokens"] for x in items)
            scopes[cohort][tag] = {
                "tokens": n,
                "mean_nll": sum(x["nll_sum"] for x in items) / n,
                "top1_accuracy": sum(x["top1_correct"] for x in items) / n,
            }
        divergences[cohort] = dict(Counter(r["first_free_divergence_scope"] for r in rs))
    summary = {
        "status": result["status"],
        "metrics": metrics,
        "teacher_forced_scopes": scopes,
        "first_free_divergences": divergences,
        "cached_uncached_probe_exact": result["cached_uncached_probe_exact"],
        "assisted_results_are_not_unassisted_accuracy": True,
        "new_training": False,
        "reserved_partitions_opened": False,
    }
    write(output / "summary.json", summary)
    emit(
        "completed",
        predictions=len(result["records"]),
        teacher_forced_rows=len(result["teacher_forcing"]),
    )


def audit_data(output):
    from llm_scratch.data.tokenizer import ByteBPETokenizer
    from llm_scratch.demo import load_assets
    from llm_scratch.reasoning.formatting import encode_sft_example

    assets, _ = load_assets(ROOT / "configs/demo/selected900.json")
    codec = ByteBPETokenizer.load(assets["tokenizer"]["path"])
    data = ROOT / "artifacts/easy-recovery-v1/data"
    plan = read(output / "plan.json")
    for path, expected in plan["inputs"].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Diagnostic input drift: {path}")
    inconsistent, encoding_errors = [], []
    rows = jsonl(data / "train.jsonl")
    for r in rows:
        a, b = r["operands"]
        op = r["expression"]["operator"]
        expected = f"R1 = {a} {op} {b} = {answer(a, b, op)}."
        if r["final_answer"] != str(answer(a, b, op)) or r["reasoning"] != expected:
            inconsistent.append(r["question_id"])
        encoded = encode_sft_example(codec, r["prompt"], r["reasoning"], r["final_answer"])
        if any(encoded[k] != r[k] for k in ("input_ids", "labels", "attention_mask")):
            encoding_errors.append(r["question_id"])
    path = ROOT / "artifacts/wp07-6-2/curriculum_data/train.jsonl"
    manifest = read(path.parent / "manifest.json")
    if sha(path) != manifest["splits"]["train"]["sha256"]:
        raise ValueError("Curriculum training input checksum mismatch")
    old = jsonl(path)
    stats = {}
    for task in ("single", "multi", "copy"):
        rs = [r for r in old if r["task"] == task]
        stats[task] = {
            "rows": len(rs),
            "prompt_operand_min": min(min(r["operands"]) for r in rs),
            "prompt_operand_max": max(max(r["operands"]) for r in rs),
            "mixed_small_large_prompt_operands": sum(
                min(r["operands"]) <= 30 < max(r["operands"]) for r in rs
            ),
        }
    numerals = {str(n): codec.encode(str(n)) for n in range(-120, 241)}
    if not all(codec.decode(ids, errors="strict") == s for s, ids in numerals.items()):
        raise ValueError("Numeral tokenizer round-trip failure")
    result = {
        "recovery_train_rows_audited": len(rows),
        "recovery_train_label_inconsistencies": inconsistent,
        "recovery_train_framing_or_mask_inconsistencies": encoding_errors,
        "curriculum_train_path": path.relative_to(ROOT).as_posix(),
        "curriculum_train_sha256": sha(path),
        "curriculum_training_distribution": stats,
        "numeral_roundtrip_range": [-120, 240],
        "numeral_roundtrip_exact": True,
        "unknown_numeral_tokens": sum(codec.unk_token_id in ids for ids in numerals.values()),
        "reserved_partitions_opened": False,
        "scope_limit": (
            "Prompt operands only; intermediate results and language-pretraining exposure differ."
        ),
    }
    write(output / "data_audit.json", result)
    emit("data_audited", **result)


def verify(output, device):
    import torch

    from llm_scratch.curriculum.evaluation import load_selected
    from llm_scratch.data.tokenizer import ByteBPETokenizer
    from llm_scratch.demo import load_assets
    from llm_scratch.evaluation.capability import left_pad
    from llm_scratch.inference.config import GenerationConfig
    from llm_scratch.inference.generate import generate
    from llm_scratch.reasoning.formatting import encode_reasoning_prompt
    from llm_scratch.utils.seed import seed_everything

    seed_everything(SEED, deterministic=True, num_threads=1)
    plan, result = read(output / "plan.json"), read(output / "results.json")
    if digest(plan) != result["plan_fingerprint"]:
        raise ValueError("Diagnostic plan fingerprint mismatch")
    assets, _ = load_assets(ROOT / "configs/demo/selected900.json")
    codec = ByteBPETokenizer.load(assets["tokenizer"]["path"])
    model, _ = load_selected(assets["checkpoint"]["path"], codec, assets["checkpoint"]["sha256"])
    model = model.to(device=device, dtype=torch.float32).eval()
    cohorts = (
        "train_authored",
        "gate_authored",
        "pilot_boundary-100",
        "pilot_cross-medium",
        "authored_cross_add",
        "authored_three_digit_sub",
    )
    chosen = [r for c in cohorts for r in [r for r in plan["rows"] if r["cohort"] == c][:2]]
    policy = GenerationConfig(
        max_new_tokens=64, eos_token_id=codec.eos_token_id, pad_token_id=codec.pad_token_id
    )
    ids, mask = left_pad(
        [encode_reasoning_prompt(codec, r["prompt"]) for r in chosen], codec.pad_token_id, device
    )
    outputs = {}
    for cached in (True, False):
        out = generate(model, ids, mask, config=policy, use_cache=cached, seed=42)
        outputs[cached] = [
            out.generated_ids[i][out.generated_mask[i]].tolist() for i in range(len(chosen))
        ]
        emit("verification_batch", cached=cached, rows=len(chosen))
    exact_cache = outputs[True] == outputs[False]
    prior = {r["id"]: r["generated_ids"] for r in result["records"] if r["mode"] == "free"}
    exact_rebatch = all(prior[r["id"]] == ids for r, ids in zip(chosen, outputs[True], strict=True))
    singles = []
    for index in (0, 4, 6, 10):
        r = chosen[index]
        ids, mask = left_pad(
            [encode_reasoning_prompt(codec, r["prompt"])], codec.pad_token_id, device
        )
        out = generate(model, ids, mask, config=policy, use_cache=True, seed=42)
        singles.append(out.generated_ids[0][out.generated_mask[0]].tolist() == prior[r["id"]])
    rescored = []
    by_id = {r["id"]: r for r in plan["rows"]}
    for record in result["records"]:
        scores = classify(
            by_id[record["id"]],
            record["supplied_ids"] + record["generated_ids"],
            codec,
            record["finish_reason"],
        )
        if any(scores[k] != record[k] for k in scores):
            rescored.append(record["id"])
    checks = {
        "cached_uncached_exact_rows": len(chosen) if exact_cache else 0,
        "rebatch_matches_original_rows": len(chosen) if exact_rebatch else 0,
        "single_matches_batch_rows": sum(singles),
        "single_rows_checked": len(singles),
        "predictions_rescored": len(result["records"]),
        "rescoring_mismatches": rescored,
        "new_training": False,
        "reserved_partitions_opened": False,
    }
    write(output / "verification.json", checks)
    if not exact_cache or not exact_rebatch or not all(singles) or rescored:
        raise ValueError("Diagnostic reference verification failed; inspect verification.json")
    emit("verification_passed", **checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "analyze", "audit-data", "verify"))
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/model-failure-diagnosis/v1"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output.resolve())
    elif args.action == "run":
        run(args.output.resolve(), args.device)
    elif args.action == "audit-data":
        audit_data(args.output.resolve())
    elif args.action == "verify":
        verify(args.output.resolve(), args.device)
    else:
        analyze(args.output.resolve())
