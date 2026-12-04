"""Frozen prompt-only interventions on reused development expressions; no model training."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from llm_scratch.balanced_arithmetic.data import Corpus
from llm_scratch.balanced_arithmetic.data import prompt as existing_prompt
from llm_scratch.curriculum.evaluation import load_selected, questions_only
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.demo import load_assets
from llm_scratch.digit_subtraction.runner import score
from llm_scratch.evaluation.capability import QUESTION_KEYS, generate_questions
from llm_scratch.inference.config import GenerationConfig
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.environment import inspect_environment, package_fingerprint
from llm_scratch.utils.io import write_json
from llm_scratch.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]
HELPER_PATH = ROOT / "scripts/analyze_balanced_arithmetic_result.py"
SPEC = importlib.util.spec_from_file_location("binding_output_analysis", HELPER_PATH)
HELPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPER)
FACTORIAL = tuple(
    f"fields_{cue}_{position}_{order}"
    for cue in ("noun", "symbol", "word")
    for position in ("first", "last")
    for order in ("lr", "rl")
)
VARIANTS = ("r1", "symbolic", "first_second", "ordered_pair", *FACTORIAL)
CACHED_FORMS = {
    "r1": "r1",
    "first_second": "first_second",
    "ordered_pair": "heldout_pair",
    "fields_noun_last_lr": "heldout_operands",
}
SOURCE = ROOT / "artifacts/checkpoints/balanced-arithmetic-2000-selected-800/evidence/audit"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def write_rows(path, values):
    Path(path).write_text(
        "".join(canonical_json(r) + "\n" for r in values), encoding="utf-8", newline="\n"
    )


def emit(event, **fields):
    print(canonical_json({"event": event, **fields}), flush=True)


def render(a, b, op, variant):
    if op not in ("+", "-") or variant not in VARIANTS:
        raise ValueError("Unknown binding operator or variant")
    if variant in ("r1", "symbolic", "first_second"):
        return existing_prompt(a, b, op, variant)
    if variant == "ordered_pair":
        return existing_prompt(a, b, op, "heldout_pair")
    _, cue, position, order = variant.split("_")
    value = (
        op
        if cue == "symbol"
        else ("sum" if op == "+" else "difference")
        if cue == "word"
        else ("addition" if op == "+" else "subtraction")
    )
    fields = [f"Left operand: {a}", f"right operand: {b}"]
    if order == "rl":
        fields.reverse()
    operation = f"operation: {value}"
    fields = ([operation] + fields) if position == "first" else fields + [operation]
    return "; ".join(fields) + ". What is the result?"


def select_cases(references, seed):
    candidates = [r for r in references if r["template"] == "r1" and r["operator"] == "+"]
    chosen = []
    for regime in sorted({r["regime"] for r in candidates}):
        for ascending in (True, False):
            pool = [
                r
                for r in candidates
                if r["regime"] == regime and (r["operands"][0] < r["operands"][1]) == ascending
            ]
            pool.sort(key=lambda r: config_digest([seed, r["group"]]))
            if not pool:
                raise ValueError("Each operand-band combination needs both orders")
            chosen.append(pool[0])
    if len(chosen) != 12 or len({r["group"] for r in chosen}) != 12:
        raise ValueError("Need twelve distinct groups across six bands and two orders")
    by_expression = {
        (tuple(r["operands"]), r["operator"]): r for r in references if r["template"] == "r1"
    }
    return [by_expression[(tuple(r["operands"]), op)] for r in chosen for op in ("+", "-")]


def diagnostic_reference(base, variant):
    a, b = base["operands"]
    op = base["operator"]
    r = {k: v for k, v in base.items() if k not in ("input_ids", "labels", "attention_mask")}
    r.update(
        question_id="binding-" + config_digest([a, b, op, variant]),
        case_id=config_digest([a, b, op]),
        source_r1_id=base["question_id"],
        template=variant,
        prompt=render(a, b, op, variant),
    )
    return r


def cached_prediction(reference, prediction, codec):
    digest = config_digest(encode_reasoning_prompt(codec, reference["prompt"]))
    if prediction["question"] != reference["prompt"] or prediction["prompt_ids_sha256"] != digest:
        raise ValueError("Cached control does not have the exact same model input")
    return {
        "question_id": reference["question_id"],
        "source_question_id": prediction["question_id"],
        "generated_ids": prediction["generated_ids"],
        "finish_reason": prediction["finish_reason"],
        "prompt_ids_sha256": digest,
        "provenance": "archived_control",
    }


def prepare(output, seed=20261206):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    assets, _ = load_assets(ROOT / "configs/demo/balanced_arithmetic_800.json")
    codec = ByteBPETokenizer.load(assets["tokenizer"]["path"])
    audit = read(SOURCE / "audit.json")
    if (
        not audit["source_recipe_data_and_implementation_verified"]
        or audit["selected_model_sha256"] != assets["checkpoint"]["sha256"]
        or audit["implementation_package_fingerprint"] != package_fingerprint()["sha256"]
    ):
        raise ValueError(
            "Use the audited balanced selected-800 model and its pinned implementation"
        )
    corpus = Corpus(ROOT / "artifacts/balanced-arithmetic-v1/data-final", "gate", codec)
    source_predictions = rows(SOURCE / "summary/artifacts/gate-selected.jsonl")
    source_by_id = {r["question_id"]: r for r in source_predictions}
    source_refs = {(tuple(r["operands"]), r["operator"], r["template"]): r for r in corpus.examples}
    source_order = {r["question_id"]: i for i, r in enumerate(source_predictions)}
    cases = select_cases(corpus.examples, seed)
    refs = [diagnostic_reference(r, variant) for variant in VARIANTS for r in cases]
    questions = questions_only(refs)
    for q in questions:
        q["source"] = "prompt-binding-diagnosis"
        if set(q) != QUESTION_KEYS:
            raise ValueError("Inference must receive question-only inputs")
    cached = []
    for r in refs:
        if r["template"] not in CACHED_FORMS:
            continue
        original = source_refs[(tuple(r["operands"]), r["operator"], CACHED_FORMS[r["template"]])]
        cached.append(cached_prediction(r, source_by_id[original["question_id"]], codec))
    first_group = cases[0]["group"]
    replay = [
        r
        for r in cached
        if next(x for x in refs if x["question_id"] == r["question_id"])["group"] == first_group
    ]
    replay.sort(key=lambda r: source_order[r["source_question_id"]])
    if len(refs) != 384 or len(cached) != 96 or len(replay) != 8:
        raise ValueError("Diagnostic budget changed")
    for name, values in (
        ("references.jsonl", refs),
        ("questions.jsonl", questions),
        ("cached.jsonl", cached),
    ):
        write_rows(output / name, values)
    paths = [
        Path(__file__),
        HELPER_PATH,
        ROOT / "configs/demo/balanced_arithmetic_800.json",
        SOURCE / "audit.json",
        SOURCE / "summary/artifacts/gate-selected.jsonl",
        corpus.root / "manifest.json",
        corpus.root / "gate.jsonl",
    ]
    plan = {
        "schema_version": 1,
        "date": "2026-12-04",
        "timezone": "Asia/Bangkok",
        "scope": "posthoc_development_prompt_intervention_not_new_heldout",
        "seed": seed,
        "checkpoint_sha256": assets["checkpoint"]["sha256"],
        "tokenizer_fingerprint": codec.fingerprint,
        "implementation_package_fingerprint": package_fingerprint()["sha256"],
        "inputs": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in paths},
        "files": {
            name: file_sha256(output / name)
            for name in ("references.jsonl", "questions.jsonl", "cached.jsonl")
        },
        "groups": [r["group"] for r in cases if r["operator"] == "+"],
        "expressions": 24,
        "groups_count": 12,
        "variants": list(VARIANTS),
        "analyzed_predictions": 384,
        "cached_predictions": 96,
        "new_predictions": 288,
        "cached_replay_checks": 8,
        "maximum_new_completions": 296,
        "maximum_new_generated_tokens": 296 * 256,
        "replay_ids": [r["question_id"] for r in replay],
        "generation": {"batch_size": 8, "seed": 42, "precision": "float32", "max_new_tokens": 256},
        "selection_uses_model_correctness": False,
        "gold_answers_or_reasoning_supplied_to_model": False,
        "new_training": False,
        "threshold_fitting": False,
        "reserved_confidence_payloads_opened": False,
        "interpretation": (
            "Equivalent questions rendered from authored semantics; "
            "not an autonomous normalizer or improved heldout score."
        ),
    }
    plan["fingerprint"] = config_digest(plan)
    write_json(output / "plan.json", plan)
    emit(
        "binding_plan_frozen",
        output=str(output),
        fingerprint=plan["fingerprint"],
        new_completions=296,
    )
    return output


def summarize(scored, refs):
    annotated = HELPER.annotate(scored, refs)
    return {
        variant: {
            "overall": HELPER.stats([r for r in annotated if r["template"] == variant]),
            "by_operator": {
                op: HELPER.stats(
                    [r for r in annotated if r["template"] == variant and r["operator"] == op]
                )
                for op in ("+", "-")
            },
        }
        for variant in VARIANTS
    }


def run(output):
    import torch

    output = Path(output)
    plan = read(output / "plan.json")
    if (output / "results.json").exists():
        raise ValueError("Do not overwrite a completed prompt-binding diagnosis")
    if config_digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan["fingerprint"]:
        raise ValueError("Binding plan fingerprint mismatch")
    if package_fingerprint()["sha256"] != plan["implementation_package_fingerprint"]:
        raise ValueError("Diagnostic implementation drift")
    for path, digest in plan["inputs"].items():
        if file_sha256(ROOT / path) != digest:
            raise ValueError(f"Diagnostic input drift: {path}")
    for path, digest in plan["files"].items():
        if file_sha256(output / path) != digest:
            raise ValueError("Diagnostic payload drift")
    assets, _ = load_assets(ROOT / "configs/demo/balanced_arithmetic_800.json")
    codec = ByteBPETokenizer.load(
        assets["tokenizer"]["path"], expected_fingerprint=plan["tokenizer_fingerprint"]
    )
    seed_everything(42, deterministic=True, num_threads=1)
    if not torch.cuda.is_available():
        raise ValueError("CUDA required for this bounded diagnostic")
    model, _ = load_selected(assets["checkpoint"]["path"], codec, plan["checkpoint_sha256"])
    model.to(device="cuda", dtype=torch.float32).eval()
    questions = rows(output / "questions.jsonl")
    cached = rows(output / "cached.jsonl")
    by_id = {q["question_id"]: q for q in questions}
    cache = {r["question_id"]: r for r in cached}
    policy = GenerationConfig(
        max_new_tokens=256, eos_token_id=codec.eos_token_id, pad_token_id=codec.pad_token_id
    )
    settings = plan["generation"]

    def infer(qs):
        return generate_questions(
            model,
            codec,
            qs,
            policy,
            batch_size=settings["batch_size"],
            seed=settings["seed"],
            precision=settings["precision"],
            emit=emit,
        )

    replay = infer([by_id[q] for q in plan["replay_ids"]])
    matches = sum(
        r["generated_ids"] == cache[r["question_id"]]["generated_ids"]
        and r["finish_reason"] == cache[r["question_id"]]["finish_reason"]
        for r in replay
    )
    if matches != 8:
        raise ValueError(
            "Cached controls did not reproduce exactly; investigate before generating interventions"
        )
    write_rows(output / "replay.jsonl", replay)
    emit("binding_cached_replay_verified", exact_ids=matches)
    new = infer([q for q in questions if q["question_id"] not in cache])
    new = [r | {"provenance": "new_prompt_intervention"} for r in new]
    write_rows(output / "new-predictions.jsonl", new)
    all_predictions = {r["question_id"]: r for r in [*cached, *new]}
    if len(all_predictions) != 384 or len(new) != 288:
        raise ValueError("Incomplete diagnostic predictions")
    refs = rows(output / "references.jsonl")
    scored, overall = score([all_predictions[r["question_id"]] for r in refs], refs, codec)
    write_rows(output / "scored.jsonl", scored)
    result = {
        "status": "completed",
        "date": plan["date"],
        "scope": plan["scope"],
        "plan_fingerprint": plan["fingerprint"],
        "checkpoint_sha256": plan["checkpoint_sha256"],
        "analyzed_predictions": len(scored),
        "new_completions": len(new) + len(replay),
        "cached_predictions": len(cached),
        "cached_replay_exact": matches,
        "new_generated_tokens": sum(len(r["generated_ids"]) for r in [*new, *replay]),
        "overall": overall,
        "by_variant": summarize(scored, refs),
        "environment": inspect_environment("cuda"),
        "new_training": False,
        "gold_answers_or_reasoning_supplied_to_model": False,
        "threshold_fitting": False,
        "reserved_confidence_payloads_opened": False,
    }
    write_json(output / "results.json", result)
    emit(
        "binding_diagnosis_completed",
        new_completions=result["new_completions"],
        analyzed=len(scored),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "run"))
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    prepare(a.output) if a.action == "prepare" else run(a.output)
