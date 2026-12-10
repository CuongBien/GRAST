"""Frozen paired-offset and train-control diagnosis for repaired three-digit subtraction."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from llm_scratch.arithmetic_repair.data import Corpus
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.demo import load_assets
from llm_scratch.easy_recovery.data import pair
from llm_scratch.utils.config import config_digest

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261203
WEAK = ("medium-three-sub", "three-three-sub")
HELPER_PATH = ROOT / "scripts/diagnose_model_failure.py"
SPEC = importlib.util.spec_from_file_location("original_diagnosis", HELPER_PATH)
HELPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPER)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def emit(event, **data):
    print(json.dumps({"event": event, **data}), flush=True)


def borrow(a, b):
    high, low = max(a, b), min(a, b)
    while high or low:
        if high % 10 < low % 10:
            return True
        high, low = high // 10, low // 10
    return False


def views(a, b):
    return {"nn": (a, b), "hh": (a + 100, b + 100), "hn": (a + 100, b), "nh": (a, b + 100)}


def choose_bases(excluded, per_cell=8):
    chosen, used = [], set(excluded)
    for negative in (False, True):
        for needs_borrow in (False, True):
            pool = sorted(
                (
                    (a, b)
                    for a in range(31, 100)
                    for b in range(31, 100)
                    if a != b and (a < b) == negative and borrow(a, b) == needs_borrow
                ),
                key=lambda ab: config_digest([SEED, *ab]),
            )
            accepted = 0
            for a, b in pool:
                groups = {pair(x, y) for x, y in views(a, b).values()}
                if groups & used:
                    continue
                chosen.append((a, b))
                used |= groups
                accepted += 1
                if accepted == per_cell:
                    break
            if accepted != per_cell:
                raise ValueError("Insufficient paired diagnostic facts")
    return chosen


def result_roles(codec, value):
    """A merged numeric token is one observation with a combined place label."""
    text = str(value)
    tokens = codec.encode(text)
    roles, offset = [], 0
    for token in tokens:
        spelling = codec.token_bytes(token).decode("ascii")
        labels = []
        for j, char in enumerate(spelling):
            position = offset + j
            if char == "-":
                labels.append("sign")
            else:
                place = len(text) - position - 1
                labels.append(("units", "tens", "hundreds")[place])
        roles.append("+".join(labels))
        offset += len(spelling)
    if offset != len(text) or codec.decode(tokens) != text:
        raise ValueError("Numeric token-role alignment failed")
    return tokens, roles


def prepare(output):
    assets, _ = load_assets(ROOT / "configs/demo/arithmetic_repair_2000.json")
    codec = ByteBPETokenizer.load(assets["tokenizer"]["path"])
    data = ROOT / "artifacts/arithmetic-repair-v1/data-v2"
    parts = {name: Corpus(data, name, codec) for name in ("train", "selection", "gate")}
    excluded = set(parts["train"].meta["excluded_groups"])
    excluded |= {r["group"] for c in parts.values() for r in c.examples}
    rows = []
    for r in parts["train"].examples:
        if r["regime"] in WEAK and r["template"] == "r1":
            rows.append(
                HELPER.row(
                    *r["operands"], "-", "train_" + r["regime"], r["prompt"], r["question_id"]
                )
                | {"base_id": None, "view": None}
            )
    if len(rows) != 256:
        raise ValueError("Need all 256 familiar-R1 training controls from the two weak regimes")
    bases = choose_bases(excluded)
    for a, b in bases:
        base_id = config_digest([a, b])
        for name, (x, y) in views(a, b).items():
            rows.append(
                HELPER.row(x, y, "-", "paired_" + name)
                | {
                    "base_id": base_id,
                    "view": name,
                    "base_a": a,
                    "base_b": b,
                    "base_negative": a < b,
                    "base_borrow": borrow(a, b),
                }
            )
    gate = (
        ROOT
        / "artifacts/checkpoints/arithmetic-repair-2000-selected-2000"
        / "evidence/summary/artifacts/gate-selected.jsonl"
    )
    inputs = {
        p.relative_to(ROOT).as_posix(): file_sha256(p)
        for p in [
            data / "manifest.json",
            *[data / f"{x}.jsonl" for x in parts],
            gate,
            HELPER_PATH,
            ROOT / "configs/demo/arithmetic_repair_2000.json",
        ]
    }
    numeric_examples = {
        str(n): [codec.token_bytes(t).decode("ascii") for t in codec.encode(str(n))]
        for n in range(-199, 200)
    }
    combined = {s: ts for s, ts in numeric_examples.items() if any(len(t) > 1 for t in ts)}
    plan = {
        "date": "2026-12-01",
        "scope": "posthoc_development_diagnosis_not_heldout",
        "seed": SEED,
        "generation_seed": 42,
        "precision": "float32",
        "batch_size": 8,
        "max_new_tokens": 64,
        "checkpoint_sha256": assets["checkpoint"]["sha256"],
        "tokenizer_fingerprint": codec.fingerprint,
        "dataset_fingerprint": parts["train"].meta["fingerprint"],
        "inputs": inputs,
        "matched_base_pairs": len(bases),
        "train_controls": 256,
        "paired_questions": 128,
        "paired_views_exclude_all_prepared_splits_and_protected_groups": True,
        "older_warmstart_training_exposure_not_certified_absent": True,
        "modes": ["free", "gold_operands", "gold_result_token_prefix"],
        "oracle_modes_are_not_model_accuracy": True,
        "numeric_merged_spellings": combined,
        "digit_metrics_use_joint_labels_for_merged_tokens": True,
        "new_training": False,
        "old_reserved_confidence_payloads_opened": False,
        "rows": rows,
    }
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", plan)
    emit("subtraction_plan_frozen", questions=len(rows), fingerprint=config_digest(plan))


def run(output):
    import torch
    from torch.nn import functional as F

    from llm_scratch.curriculum.evaluation import load_selected
    from llm_scratch.evaluation.capability import left_pad
    from llm_scratch.inference.config import GenerationConfig
    from llm_scratch.inference.generate import generate
    from llm_scratch.reasoning.formatting import encode_reasoning_prompt
    from llm_scratch.utils.environment import inspect_environment, package_fingerprint
    from llm_scratch.utils.seed import seed_everything

    plan = read(output / "plan.json")
    if (output / "results.json").exists():
        raise ValueError("Do not overwrite a completed subtraction diagnosis")
    for path, expected in plan["inputs"].items():
        if file_sha256(ROOT / path) != expected:
            raise ValueError(f"Subtraction input drift: {path}")
    seed_everything(SEED, deterministic=True, num_threads=1)
    if not torch.cuda.is_available():
        raise ValueError("CUDA required for this bounded diagnostic protocol")
    assets, _ = load_assets(ROOT / "configs/demo/arithmetic_repair_2000.json")
    codec = ByteBPETokenizer.load(assets["tokenizer"]["path"])
    model, _ = load_selected(assets["checkpoint"]["path"], codec, plan["checkpoint_sha256"])
    model.to(device="cuda", dtype=torch.float32).eval()
    rows, records, teacher = plan["rows"], [], []
    policy = GenerationConfig(
        max_new_tokens=64, eos_token_id=codec.eos_token_id, pad_token_id=codec.pad_token_id
    )
    for mode in plan["modes"]:
        selected = rows if mode == "free" else [r for r in rows if r["base_id"] is not None]
        for start in range(0, len(selected), 8):
            batch = selected[start : start + 8]
            prefixes, supplied = [], []
            for r in batch:
                extra = []
                if mode != "free":
                    extra = codec.encode(f"R1 = {r['a']} - {r['b']} = ")
                if mode == "gold_result_token_prefix":
                    extra += codec.encode(r["reference"])[:-1]
                prefixes.append(encode_reasoning_prompt(codec, r["prompt"]) + extra)
                supplied.append(extra)
            ids, mask = left_pad(prefixes, codec.pad_token_id, "cuda")
            result = generate(model, ids, mask, config=policy, seed=42, use_cache=True)
            for i, r in enumerate(batch):
                generated = result.generated_ids[i][result.generated_mask[i]].tolist()
                target, _ = result_roles(codec, r["reference"])
                records.append(
                    {
                        "id": r["id"],
                        "cohort": r["cohort"],
                        "mode": mode,
                        "generated_ids": generated,
                        "supplied_ids": supplied[i],
                        "finish_reason": result.finish_reasons[i],
                        "supplied_result_tokens": max(0, len(target) - 1)
                        if mode == "gold_result_token_prefix"
                        else 0,
                        **HELPER.classify(
                            r, supplied[i] + generated, codec, result.finish_reasons[i]
                        ),
                    }
                )
            emit(
                "subtraction_generation",
                mode=mode,
                completed=start + len(batch),
                total=len(selected),
            )
        emit(
            "subtraction_mode_completed",
            mode=mode,
            cohorts={
                c: {
                    "n": sum(r["cohort"] == c for r in records if r["mode"] == mode),
                    "correct": sum(
                        r["correct"] for r in records if r["mode"] == mode and r["cohort"] == c
                    ),
                }
                for c in sorted({r["cohort"] for r in selected})
            },
        )
    with torch.no_grad():
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            frames = [HELPER.target_and_scopes(codec, r) for r in batch]
            width = max(len(f[0]) for f in frames)
            ids = torch.tensor(
                [f[0] + [codec.pad_token_id] * (width - len(f[0])) for f in frames], device="cuda"
            )
            masks = torch.tensor(
                [[j < len(f[0]) for j in range(width)] for f in frames], device="cuda"
            )
            logits = model(ids, masks).logits.float()
            for i, (r, (full, prefix_len, target, tags)) in enumerate(
                zip(batch, frames, strict=True)
            ):
                relevant = logits[i, prefix_len - 1 : len(full) - 1]
                loss = F.cross_entropy(
                    relevant, torch.tensor(target, device="cuda"), reduction="none"
                ).tolist()
                top1 = relevant.argmax(-1).tolist()
                numeric, roles = result_roles(codec, r["reference"])
                indices = [j for j, tag in enumerate(tags) if tag == "result"]
                if [target[j] for j in indices] != numeric:
                    raise ValueError("Equation result scope differs from canonical numeric tokens")
                teacher.append(
                    {
                        "id": r["id"],
                        "cohort": r["cohort"],
                        "positions": [
                            {
                                "role": role,
                                "nll": loss[j],
                                "top1_correct": top1[j] == target[j],
                                "gold": codec.token_bytes(target[j]).decode("ascii"),
                                "prediction": codec.decode([top1[j]]),
                            }
                            for j, role in zip(indices, roles, strict=True)
                        ],
                    }
                )
            emit("subtraction_teacher_forcing", completed=start + len(batch), total=len(rows))
    check_rows = rows[-8:]
    ids, mask = left_pad(
        [encode_reasoning_prompt(codec, r["prompt"]) for r in check_rows],
        codec.pad_token_id,
        "cuda",
    )
    cache = generate(model, ids, mask, config=policy, use_cache=True)
    no_cache = generate(model, ids, mask, config=policy, use_cache=False)
    assert torch.equal(cache.generated_ids, no_cache.generated_ids)
    data = {
        "status": "completed",
        "plan_fingerprint": config_digest(plan),
        "records": records,
        "teacher_forcing": teacher,
        "new_training": False,
        "cache_probe_exact_rows": 8,
        "environment": inspect_environment("cuda"),
        "implementation_package_fingerprint": package_fingerprint()["sha256"],
        "script_sha256": file_sha256(__file__),
    }
    write(output / "results.json", data)
    analyze(output)


def analyze(output):
    plan, results = read(output / "plan.json"), read(output / "results.json")
    if config_digest(plan) != results["plan_fingerprint"]:
        raise ValueError("Subtraction plan fingerprint mismatch")
    groups = defaultdict(list)
    for r in results["records"]:
        groups[(r["cohort"], r["mode"])].append(r)
    metrics = [
        {
            "cohort": c,
            "mode": mode,
            "n": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "operands_preserved": sum(r["operands_preserved"] for r in rs),
            "first_failure": dict(Counter(r["first_failure"] for r in rs)),
        }
        for (c, mode), rs in sorted(groups.items())
    ]
    positions = defaultdict(list)
    for r in results["teacher_forcing"]:
        for p in r["positions"]:
            positions[(r["cohort"], p["role"])].append(p)
    numeric = [
        {
            "cohort": c,
            "role": role,
            "tokens": len(ps),
            "top1_correct": sum(p["top1_correct"] for p in ps),
            "mean_nll": sum(p["nll"] for p in ps) / len(ps),
        }
        for (c, role), ps in sorted(positions.items())
    ]
    by_id = {r["id"]: r for r in plan["rows"]}
    paired = defaultdict(dict)
    digit_errors = defaultdict(Counter)
    for r in results["records"]:
        source = by_id[r["id"]]
        if source["base_id"] is not None and r["mode"] == "free":
            paired[source["base_id"]][source["view"]] = r
        if r["mode"] != "free" or r["correct"] or not r["operands_preserved"]:
            continue
        if r["predicted_answer"] is None or not re.fullmatch(r"-?\d+", r["predicted_answer"]):
            continue
        gold, pred = int(source["reference"]), int(r["predicted_answer"])
        bucket = digit_errors[r["cohort"]]
        bucket["wrong_with_correct_operands"] += 1
        bucket["sign_correct"] += (gold < 0) == (pred < 0)
        bucket["absolute_units_correct"] += abs(gold) % 10 == abs(pred) % 10
        bucket["difference_is_nonzero_multiple_of_10"] += (pred - gold) % 10 == 0
    pairs = {
        "base_pairs": len(paired),
        "nn_correct_hh_wrong": sum(
            p["nn"]["correct"] and not p["hh"]["correct"] for p in paired.values()
        ),
        "nn_correct": sum(p["nn"]["correct"] for p in paired.values()),
        "hh_correct": sum(p["hh"]["correct"] for p in paired.values()),
        "equal_answer_prediction_nn_hh": sum(
            p["nn"]["predicted_answer"] is not None
            and p["nn"]["predicted_answer"] == p["hh"]["predicted_answer"]
            for p in paired.values()
        ),
    }
    write(
        output / "summary.json",
        {
            "status": results["status"],
            "metrics": metrics,
            "result_token_positions": numeric,
            "paired_offset": pairs,
            "free_error_digits": dict(digit_errors),
            "cache_probe_exact_rows": 8,
            "assisted_results_are_not_unassisted_accuracy": True,
            "new_training": False,
            "old_reserved_confidence_payloads_opened": False,
        },
    )
    emit(
        "subtraction_diagnosis_completed",
        predictions=len(results["records"]),
        teacher_rows=len(results["teacher_forcing"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "analyze"))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/subtraction-diagnosis/v1")
    a = parser.parse_args()
    {"prepare": prepare, "run": run, "analyze": analyze}[a.action](a.output.resolve())
