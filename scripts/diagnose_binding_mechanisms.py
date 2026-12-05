"""Bounded posthoc probes: trained primitives, role-language factors and gold-prefix NLL."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

from llm_scratch.balanced_arithmetic.data import cell
from llm_scratch.curriculum.evaluation import load_selected
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.demo import load_assets
from llm_scratch.digit_subtraction.data import steps
from llm_scratch.evaluation.capability import QUESTION_KEYS, generate_questions
from llm_scratch.evaluation.pilot_metrics import extract_generated_final
from llm_scratch.inference.config import GenerationConfig
from llm_scratch.operator_binding.data import Corpus, prompt
from llm_scratch.operator_binding.runner import INTERPRETATION
from llm_scratch.reasoning.formatting import encode_reasoning_prompt, encode_sft_example
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.environment import inspect_environment, package_fingerprint
from llm_scratch.utils.io import write_json
from llm_scratch.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/checkpoints/operator-binding-2000-selected-1600/evidence/audit"
SPEC = importlib.util.spec_from_file_location(
    "question_case_selection", ROOT / "scripts/diagnose_prompt_binding.py"
)
HELPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPER)
VARIANTS = tuple(
    f"{family}_{label}_{order}"
    for family in ("sentence", "fields")
    for label in ("hand", "operand")
    for order in ("lr", "rl")
)
CONTROLS = ("trained_case_lr", "trained_case_rl")
EQUATION = re.compile(r"R1\s*=\s*(-?\d+)\s*([+-])\s*(-?\d+)\s*=\s*(-?\d+)")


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
    if op not in ("+", "-") or variant not in (*VARIANTS, *CONTROLS):
        raise ValueError("Unknown role probe")
    if variant in CONTROLS:
        return prompt(a, b, op, "fields_noun_first_" + variant[-2:])
    family, label, order = variant.split("_")
    labels = (
        ("left-hand value", "right-hand value")
        if label == "hand"
        else ("left operand", "right operand")
    )
    parts = list(zip(labels, (a, b), strict=True))
    if order == "rl":
        parts.reverse()
    noun = "addition" if op == "+" else "subtraction"
    if family == "sentence":
        return (
            f"For {noun}, "
            + " and ".join(f"the {key} is {v}" for key, v in parts)
            + ". Apply it to left then right."
        )
    return (
        f"operation: {noun}; "
        + "; ".join(f"{key}: {v}" for key, v in parts)
        + ". What is the result?"
    )


def question(ref):
    result = {
        "question_id": ref["question_id"],
        "question": ref["prompt"],
        "source": "binding-mechanism-diagnosis",
        "split": "validation",
        "difficulty": "posthoc-probe",
        "operation_count": 1,
        "reasoning_steps": 1,
        "prompt_length": "short",
        "prompt_word_count": len(ref["prompt"].split()),
    }
    assert set(result) == QUESTION_KEYS
    return result


def case_atoms(ref, codec):
    a, b = ref["operands"]
    if ref["operator"] == "+":
        carry = int(a % 10 + b % 10 >= 10)
        specs = ((a % 10, b % 10, 0), (a // 10 % 10, b // 10 % 10, carry))
    else:
        s = steps(a, b)
        specs = tuple((s[k]["left"], s[k]["right"], s[k]["incoming"]) for k in ("units", "tens"))
    return {
        name: [cell(*spec, ref["operator"], form, codec) for form in ("column", "numeric")]
        for name, spec in zip(("units", "tens"), specs, strict=True)
    }


def prepare(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    assets, _ = load_assets(ROOT / "configs/demo/operator_binding_1600.json")
    codec = ByteBPETokenizer.load(assets["tokenizer"]["path"])
    audit = read(SOURCE / "audit.json")
    if (
        not audit["source_recipe_data_and_implementation_verified"]
        or audit["selected_model_sha256"] != assets["checkpoint"]["sha256"]
        or audit["implementation_package_fingerprint"] != package_fingerprint()["sha256"]
    ):
        raise ValueError("Use the audited checkpoint and its pinned implementation")
    corpus = Corpus(ROOT / "artifacts/operator-binding-v1/data-paired-final", "gate", codec)
    atomic_path = corpus.root / "digit_cells.jsonl"
    if file_sha256(atomic_path) != corpus.meta["splits"]["digit_cells.jsonl"]["sha256"]:
        raise ValueError("Training primitive file changed")
    trained_atoms = {r["question_id"]: r for r in rows(atomic_path)}
    original = rows(SOURCE / "summary/artifacts/gate-selected.jsonl")
    old = {r["question_id"]: r for r in original}
    index = {(tuple(r["operands"]), r["operator"], r["template"]): r for r in corpus.examples}
    selected = HELPER.select_cases(corpus.examples, 20261207)
    refs, cached = [], []
    for variant in (*VARIANTS, *CONTROLS):
        for base in selected:
            a, b = base["operands"]
            op = base["operator"]
            ref = {
                k: v for k, v in base.items() if k not in ("input_ids", "labels", "attention_mask")
            }
            ref.update(
                question_id="mechanism-role-" + config_digest([a, b, op, variant]),
                prompt=render(a, b, op, variant),
                template=variant,
                domain="role",
            )
            refs.append(ref)
            source_form = (
                "heldout_roles_" + variant[-2:]
                if variant.startswith("sentence_hand_")
                else "fields_noun_first_" + variant[-2:]
                if variant in CONTROLS
                else None
            )
            if source_form:
                source = index[(tuple(base["operands"]), op, source_form)]
                p = old[source["question_id"]]
                assert p["question"] == ref["prompt"]
                cached.append(
                    p | {"question_id": ref["question_id"], "source_question_id": p["question_id"]}
                )
    analysis = read(ROOT / "experiments/operator_binding_analysis_20261205.json")
    failures = analysis["analyses"]["gate"]["selected"]["persistent_trained_expression_errors"]
    cases = []
    used = set()
    for f in failures:
        base = index[(tuple(f["operands"]), f["operator"], "r1")]
        candidates = [
            r
            for r in corpus.examples
            if r["template"] == "r1"
            and r["regime"] == base["regime"]
            and old[r["question_id"]]["correct"]
            and r["question_id"] not in used
        ]
        candidates.sort(
            key=lambda r: (
                (r["operands"][0] < r["operands"][1])
                != (base["operands"][0] < base["operands"][1]),
                config_digest([20261207, r["question_id"]]),
            )
        )
        if not candidates:
            raise ValueError("No correct same-regime development control")
        control = candidates[0]
        used.add(control["question_id"])
        for role, r in (("persistent_failure", base), ("correct_control", control)):
            atoms = case_atoms(r, codec)
            cases.append(
                {
                    "role": role,
                    "matched_failure_id": base["question_id"],
                    "reference": r,
                    "archived_prediction": old[r["question_id"]],
                    "atoms": {k: [a["question_id"] for a in v] for k, v in atoms.items()},
                }
            )
            for values in atoms.values():
                for atom in values:
                    if atom != trained_atoms.get(atom["question_id"]):
                        raise ValueError("Primitive probe was not an exact trained example")
                    if any(x["question_id"] == atom["question_id"] for x in refs):
                        continue
                    refs.append(atom | {"domain": "atomic"})
    replay_original = original[:8]
    replay_refs = corpus.examples[:8]
    for name, values in (
        ("references.jsonl", refs),
        ("questions.jsonl", [question(r) for r in refs]),
        ("cached.jsonl", cached),
        ("cases.jsonl", cases),
        ("replay-source.jsonl", replay_original),
        ("replay-questions.jsonl", [question(r) for r in replay_refs]),
    ):
        write_rows(output / name, values)
    inputs = [
        Path(__file__),
        ROOT / "scripts/diagnose_prompt_binding.py",
        ROOT / "scripts/analyze_balanced_arithmetic_result.py",
        ROOT / "configs/demo/operator_binding_1600.json",
        SOURCE / "audit.json",
        SOURCE / "summary/artifacts/gate-selected.jsonl",
        corpus.root / "manifest.json",
        corpus.root / "gate.jsonl",
        atomic_path,
        ROOT / "experiments/operator_binding_analysis_20261205.json",
    ]
    plan = {
        "schema_version": 1,
        "date": "2026-12-05",
        "timezone": "Asia/Bangkok",
        "scope": "posthoc_development_mechanism_probes_not_new_heldout",
        "checkpoint_sha256": assets["checkpoint"]["sha256"],
        "tokenizer_fingerprint": codec.fingerprint,
        "implementation_package_fingerprint": package_fingerprint()["sha256"],
        "inputs": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in inputs},
        "files": {p.name: file_sha256(p) for p in output.iterdir()},
        "role_expressions": 24,
        "role_fact_groups": 12,
        "role_variants": list((*VARIANTS, *CONTROLS)),
        "role_selection": "Hash by operand bands/order without correctness; reused observed gate",
        "arithmetic_cases": len(cases),
        "arithmetic_selection": (
            "Five observed persistent failures plus correct same-regime controls; "
            "outcome-conditioned"
        ),
        "atomic_probes": sum(r["domain"] == "atomic" for r in refs),
        "atomic_scope": "Exact trained primitive prompts; not unseen arithmetic evaluation",
        "analyzed_free_outputs": len(refs),
        "cached_outputs": len(cached),
        "new_completions": len(refs) - len(cached) + 8,
        "maximum_new_generated_tokens": (len(refs) - len(cached) + 8) * 256,
        "generation": {"batch_size": 8, "seed": 42, "precision": "float32", "max_new_tokens": 256},
        "free_generation_gold_prefill": False,
        "teacher_forced_scope": (
            "Separate oracle-conditioned reference-prefix field NLL/top1, "
            "not free-generation improvement"
        ),
        "teacher_forcing_supplies_gold_interpretation_and_previous_states": True,
        "new_training": False,
        "threshold_fitting": False,
        "reserved_confidence_payloads_opened": False,
    }
    assert len(refs) == 240 + plan["atomic_probes"] and len(cached) == 96 and len(cases) == 10
    plan["fingerprint"] = config_digest(plan)
    write_json(output / "plan.json", plan)
    emit(
        "mechanism_plan_ready",
        fingerprint=plan["fingerprint"],
        new_completions=plan["new_completions"],
    )
    return output


def field_spans(ref):
    text = ref["reasoning"]
    patterns = {
        "interpretation_op": r"Op = ([+-]);",
        "interpretation_A": r"A = (\d+);",
        "interpretation_B": r"B = (\d+)\.",
        "sign": r"S = ([+-]);",
        "H": r"H = (\d+);",
        "L": r"L = (\d+)\.",
    }
    if ref["operator"] == "+":
        patterns.update(
            units_state=r"C1 = (\d);",
            units_result=r"D1 = (\d)\.",
            tens_state=r"C2 = (\d);",
            tens_result=r"D2 = (\d)\.",
        )
    else:
        patterns.update(
            units_state=r"B1 = (\d);",
            units_result=r"U = \d+ - \d+ - 0 = (\d)\.",
            tens_state=r"B2 = (\d);",
            tens_result=r"T = \d+ - \d+ - [01] = (\d)\.",
        )
    result = {}
    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m is None:
            raise ValueError("Missing diagnostic field: " + key)
        result[key] = m.span(1)
    m = re.search(r"\nC = (\d+) [+-] (\d+) [+-] (\d+) = (\d+)\.", text)
    if m is None:
        raise ValueError("Missing hundreds field")
    for i, key in enumerate(
        ("hundreds_left", "hundreds_right", "hundreds_incoming", "hundreds_result"), 1
    ):
        result[key] = m.span(i)
    m = re.search(r"R1 = \d+ [+-] \d+ = (-?\d+)\.", text)
    result["R1_result"] = m.span(1)
    return result


def token_spans(codec, reasoning, span):
    start, end = span
    offset = 0
    positions = []
    exact = True
    for i, t in enumerate(codec.encode(reasoning)):
        width = len(codec.token_bytes(t))
        if offset < end and offset + width > start:
            positions.append(i)
            exact &= offset >= start and offset + width <= end
        offset += width
    if not positions:
        raise ValueError("Empty field token mapping")
    return positions, exact


def teacher_fields(model, codec, cases):
    import torch
    from torch.nn import functional as F

    result = []
    with torch.inference_mode():
        for c in cases:
            ref = c["reference"]
            frame = encode_sft_example(codec, ref["prompt"], ref["reasoning"], ref["final_answer"])
            prefix = len(encode_reasoning_prompt(codec, ref["prompt"]))
            ids = torch.tensor([frame["input_ids"]], device=model.token_embedding.weight.device)
            logits = model(ids, torch.ones_like(ids)).logits[0].float()
            fields = {}
            for key, span in field_spans(ref).items():
                positions, exact = token_spans(codec, ref["reasoning"], span)
                absolute = [prefix + i for i in positions]
                gold = ids[0, absolute]
                relevant = logits[[i - 1 for i in absolute]]
                pred = relevant.argmax(-1)
                fields[key] = {
                    "reference": ref["reasoning"][slice(*span)],
                    "tokens": len(positions),
                    "mean_nll": F.cross_entropy(relevant, gold).item(),
                    "all_tokens_top1_correct": bool(torch.equal(pred, gold)),
                    "top1_text": codec.decode(pred.tolist(), skip_special_tokens=False),
                    "token_boundaries_within_field": exact,
                }
            result.append(
                {
                    "question_id": ref["question_id"],
                    "role": c["role"],
                    "fields": fields,
                    "oracle_conditioned": True,
                }
            )
            emit("oracle_field_probe_finished", question_id=ref["question_id"], role=c["role"])
    return result


def score(predictions, refs, codec):
    by_id = {p["question_id"]: p for p in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {r["question_id"] for r in refs}:
        raise ValueError("Score every probe exactly once")
    scored = []
    for ref in refs:
        p = by_id[ref["question_id"]]
        assert p["prompt_ids_sha256"] == config_digest(
            encode_reasoning_prompt(codec, ref["prompt"])
        )
        if p["question"] != ref["prompt"]:
            raise ValueError("Question/prefix drift")
        parsed = extract_generated_final(p["generated_ids"], codec, p["finish_reason"])
        trace = parsed["generated_text"].split("</think>", 1)[0]
        row = (
            p
            | parsed
            | {
                "domain": ref["domain"],
                "reference": ref["final_answer"],
                "correct": parsed["format_valid"]
                and parsed["predicted_answer"] == ref["final_answer"],
            }
        )
        if ref["domain"] == "role":
            a, b = ref["operands"]
            op = ref["operator"]
            m = INTERPRETATION.match(trace)
            eq = EQUATION.search(trace)
            row.update(
                template=ref["template"],
                operator=op,
                interpretation_present=m is not None,
                interpretation_correct=m is not None and (m[1], int(m[2]), int(m[3])) == (op, a, b),
                R1_preserved=eq is not None and (int(eq[1]), eq[2], int(eq[3])) == (a, op, b),
            )
        else:
            m = re.match(r"\s*[CB] = ([01])\.", trace)
            expected = re.match(r"[CB] = ([01])\.", ref["reasoning"])
            row.update(
                template=ref["template"],
                operator=ref["operator"],
                state_correct=m is not None and m[1] == expected[1],
                canonical_verified=row["correct"] and trace.split() == ref["reasoning"].split(),
            )
        scored.append(row)
    return scored


def summarize(scored, cases):
    def stats(values, keys):
        return {"questions": len(values), **{k: sum(v[k] for v in values) for k in keys}}

    roles = [r for r in scored if r["domain"] == "role"]
    atomic = {r["question_id"]: r for r in scored if r["domain"] == "atomic"}
    return {
        "role_grid": {
            form: {
                op: stats(
                    [r for r in roles if r["template"] == form and r["operator"] == op],
                    ("correct", "interpretation_present", "interpretation_correct", "R1_preserved"),
                )
                for op in ("+", "-")
            }
            for form in (*VARIANTS, *CONTROLS)
        },
        "atomic": stats(list(atomic.values()), ("correct", "state_correct", "canonical_verified")),
        "arithmetic_cases": [
            {
                "question_id": c["reference"]["question_id"],
                "role": c["role"],
                "operands": c["reference"]["operands"],
                "operator": c["reference"]["operator"],
                "whole_final_correct": c["archived_prediction"]["correct"],
                "cells": {
                    k: [
                        {
                            field: atomic[q][field]
                            for field in (
                                "question_id",
                                "correct",
                                "state_correct",
                                "canonical_verified",
                            )
                        }
                        for q in v
                    ]
                    for k, v in c["atoms"].items()
                },
            }
            for c in cases
        ],
    }


def check_plan(output):
    plan = read(output / "plan.json")
    if config_digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan["fingerprint"]:
        raise ValueError("Plan fingerprint mismatch")
    if package_fingerprint()["sha256"] != plan["implementation_package_fingerprint"]:
        raise ValueError("Implementation changed")
    for path, digest in plan["inputs"].items():
        if file_sha256(ROOT / path) != digest:
            raise ValueError("Input changed: " + path)
    for name, digest in plan["files"].items():
        if file_sha256(output / name) != digest:
            raise ValueError("Probe payload changed")
    return plan


def run(output):
    import torch

    output = Path(output)
    plan = check_plan(output)
    if (output / "results.json").exists():
        raise ValueError("Do not overwrite completed diagnosis")
    assets, _ = load_assets(ROOT / "configs/demo/operator_binding_1600.json")
    codec = ByteBPETokenizer.load(
        assets["tokenizer"]["path"], expected_fingerprint=plan["tokenizer_fingerprint"]
    )
    seed_everything(42, deterministic=True, num_threads=1)
    model, _ = load_selected(assets["checkpoint"]["path"], codec, plan["checkpoint_sha256"])
    model.to(device="cuda", dtype=torch.float32).eval()
    policy = GenerationConfig(
        max_new_tokens=256, eos_token_id=codec.eos_token_id, pad_token_id=codec.pad_token_id
    )

    def infer(qs):
        return generate_questions(
            model, codec, qs, policy, batch_size=8, seed=42, precision="float32", emit=emit
        )

    replay = infer(rows(output / "replay-questions.jsonl"))
    source = rows(output / "replay-source.jsonl")
    assert [r["generated_ids"] for r in replay] == [r["generated_ids"] for r in source]
    assert [r["finish_reason"] for r in replay] == [r["finish_reason"] for r in source]
    write_rows(output / "replay.jsonl", replay)
    emit("cached_controls_replayed", exact=8)
    cached = rows(output / "cached.jsonl")
    cached_ids = {r["question_id"] for r in cached}
    new = infer([q for q in rows(output / "questions.jsonl") if q["question_id"] not in cached_ids])
    write_rows(output / "new-predictions.jsonl", new)
    refs = rows(output / "references.jsonl")
    cases = rows(output / "cases.jsonl")
    scored = score([*cached, *new], refs, codec)
    write_rows(output / "scored.jsonl", scored)
    teacher = teacher_fields(model, codec, cases)
    write_json(output / "oracle_fields.json", teacher)
    assert len(new) + len(replay) == plan["new_completions"]
    result = {
        "status": "completed",
        "date": plan["date"],
        "plan_fingerprint": plan["fingerprint"],
        "checkpoint_sha256": plan["checkpoint_sha256"],
        "summary": summarize(scored, cases),
        "new_completions": len(new) + 8,
        "cached_outputs": len(cached),
        "cached_replay_exact": 8,
        "new_generated_tokens": sum(len(r["generated_ids"]) for r in [*new, *replay]),
        "oracle_conditioned_field_rows": len(teacher),
        "oracle_fields_are_not_free_generation_metrics": True,
        "free_generation_gold_prefill": False,
        "environment": inspect_environment("cuda"),
        "new_training": False,
        "threshold_fitting": False,
        "reserved_confidence_payloads_opened": False,
    }
    assert result["new_generated_tokens"] <= plan["maximum_new_generated_tokens"]
    write_json(output / "results.json", result)
    emit("mechanism_diagnosis_completed", new_completions=len(new) + 8)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "run"))
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    prepare(a.output) if a.action == "prepare" else run(a.output)
