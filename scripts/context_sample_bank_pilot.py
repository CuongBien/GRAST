"""Freeze, generate and score a bounded development-only selected400 sampling pilot."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path

from llm_scratch.context_arithmetic.runner import score
from llm_scratch.curriculum.evaluation import load_selected
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.evaluation.capability import generate_questions
from llm_scratch.inference.config import GenerationConfig
from llm_scratch.reasoning.stopping import Policy
from llm_scratch.research.bank_schema import validate_questions
from llm_scratch.research.policy_replay import create_replay, load_replay
from llm_scratch.research.sample_bank import SampleBank, build_bank
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.environment import git_metadata, inspect_environment, package_fingerprint
from llm_scratch.utils.io import write_json
from llm_scratch.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs/experiments/context_sample_bank_pilot.json"
PANELS = ("metadata_core", "targeted_offset_regressions")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def write_rows(path, values):
    atomic_text(Path(path), "".join(canonical_json(r) + "\n" for r in values))


def choose_core(references, seed):
    """Only question metadata enters selection; no prediction/correctness fields read."""
    base = [r for r in references if r["operator"] == "+" and r["template"] == "r1"]
    bands = sorted({r["regime"].removesuffix("-add") for r in base})
    if len(bands) != 6:
        raise ValueError("Expected six operand-band combinations")
    forms = sorted({r["template"] for r in references}, key=lambda f: config_digest([seed, f]))
    if len(forms) != 12:
        raise ValueError("Expected twelve frozen gate forms")
    pairs = []
    for band in bands:
        for ascending in (False, True):
            pool = [
                r
                for r in base
                if r["regime"] == band + "-add"
                and (r["operands"][0] < r["operands"][1]) == ascending
                and r["operands"][0] != r["operands"][1]
            ]
            if not pool:
                raise ValueError("Missing band/direction stratum")
            pairs.append(min(pool, key=lambda r: config_digest([seed, band, r["operands"]])))
    index = {(tuple(r["operands"]), r["operator"], r["template"]): r for r in references}
    return [
        index[tuple(r["operands"]), op, forms[(i + shift) % 12]]
        for i, r in enumerate(pairs)
        for op, shift in (("+", 0), ("-", 6))
    ]


def choose_diagnostics(references, baseline, selected, seed, count=4):
    """Explicitly outcome-conditioned regression panel; never pooled with the core."""
    a = {r["question_id"]: r["correct"] for r in baseline}
    b = {r["question_id"]: r["correct"] for r in selected}
    eligible = sorted(
        [
            r
            for r in references
            if r["operator"] == "-" and a[r["question_id"]] and not b[r["question_id"]]
        ],
        key=lambda r: config_digest([seed, r["question_id"]]),
    )
    chosen, bases = [], set()
    for r in eligible:
        if r["probe_base_id"] not in bases:
            chosen.append(r)
            bases.add(r["probe_base_id"])
        if len(chosen) == count:
            break
    for r in eligible:
        if len(chosen) == count:
            break
        if r not in chosen:
            chosen.append(r)
    if len(chosen) != count:
        raise ValueError("Insufficient predeclared regression cases")
    return chosen


def public_question(ref):
    return {
        "question_id": "context-pilot-" + config_digest(ref["question_id"])[:32],
        "question": ref["prompt"],
        "source": "context-development-pilot",
        "split": "validation",
        "difficulty": ref["regime"],
        "operation_count": 1,
        "reasoning_steps": 1,
        "prompt_length": ref["prompt_length"],
        "prompt_word_count": len(ref["prompt"].split()),
    }


def settings(path):
    cfg = read(path)
    # This command implements one frozen bounded experiment, not an open-ended tuner.
    if (
        cfg["schema_version"] != 1
        or cfg["candidates_per_question"] != 16
        or cfg["batch_size"] != 8
        or cfg["trial_seeds"] != [42, 43]
        or cfg["fixed_k"] != [1, 2, 4, 8, 16]
        or cfg["max_completions"] != 956
        or cfg["core_questions"] != 24
        or cfg["diagnostic_questions"] != 4
        or cfg["precision"] != "float32"
        or cfg["generation"]
        != {
            "max_new_tokens": 384,
            "do_sample": True,
            "temperature": 0.8,
            "top_k": 40,
            "top_p": 0.95,
        }
    ):
        raise ValueError("Frozen pilot dimensions differ")
    assets_path = ROOT / cfg["assets"]
    assets = read(assets_path)
    codec = ByteBPETokenizer.load(assets_path.parent / assets["tokenizer"]["path"])
    if codec.fingerprint != assets["tokenizer"]["fingerprint"]:
        raise ValueError("Tokenizer differs")
    checkpoint = (assets_path.parent / assets["checkpoint"]["path"]).resolve()
    if file_sha256(checkpoint) != assets["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint differs")
    if package_fingerprint()["sha256"] != cfg["package_fingerprint"]:
        raise ValueError("Library implementation differs")
    cp = dict(
        id="context-selected400",
        kind="curriculum_selected",
        path=str(checkpoint),
        sha256=assets["checkpoint"]["sha256"],
    )
    return cfg, codec, cp


def prepare(config):
    cfg, codec, cp = settings(config)
    root = ROOT / cfg["output"]
    root.mkdir(parents=True, exist_ok=False)
    prepared, audit = ROOT / cfg["prepared"], ROOT / cfg["audit"]
    receipt = read(audit / "audit.json")
    if receipt["dataset_fingerprint"] != cfg["dataset_fingerprint"]:
        raise ValueError("Audited dataset identity differs")
    art = audit / "summary/artifacts"
    core = choose_core(rows(prepared / "gate.jsonl"), cfg["selection_seed"])
    diagnostics = choose_diagnostics(
        rows(prepared / "offset_gate.jsonl"),
        rows(art / "offset-baseline.jsonl"),
        rows(art / "offset-selected.jsonl"),
        cfg["selection_seed"],
    )
    refs, questions = [], []
    for panel, values in zip(PANELS, (core, diagnostics), strict=True):
        for ref in values:
            q = public_question(ref)
            questions.append(q)
            refs.append(
                ref
                | {
                    "original_question_id": ref["question_id"],
                    "question_id": q["question_id"],
                    "panel": panel,
                }
            )
    validate_questions(questions)
    if len(questions) != 28:
        raise ValueError("Wrong pilot size")
    write_rows(root / "questions.jsonl", questions)
    write_rows(root / "references.jsonl", refs)
    write_json(root / "config.json", cfg)
    inputs = [
        prepared / "gate.jsonl",
        prepared / "offset_gate.jsonl",
        art / "offset-baseline.jsonl",
        art / "offset-selected.jsonl",
        audit / "audit.json",
    ]
    frozen = {
        "name": cfg["name"],
        "scope": "reused_observed_development_not_heldout",
        "config_sha256": file_sha256(root / "config.json"),
        "questions_sha256": file_sha256(root / "questions.jsonl"),
        "references_sha256": file_sha256(root / "references.jsonl"),
        "script_sha256": file_sha256(__file__),
        "checkpoint_sha256": cp["sha256"],
        "tokenizer_fingerprint": codec.fingerprint,
        "dataset_fingerprint": cfg["dataset_fingerprint"],
        "inputs": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in inputs},
        "selection": [
            {
                k: r[k]
                for k in (
                    "question_id",
                    "original_question_id",
                    "panel",
                    "operator",
                    "operands",
                    "regime",
                    "template",
                    "group",
                )
            }
            for r in refs
        ],
        "budget": {
            "sampled": 896,
            "greedy": 28,
            "repeat_probes": 32,
            "max_completions": 956,
            "max_generated_tokens": 367104,
        },
    }
    frozen["fingerprint"] = config_digest(frozen)
    write_json(root / "frozen.json", frozen)
    return frozen


def check_frozen(root, cfg):
    frozen = read(root / "frozen.json")
    if (
        config_digest({k: v for k, v in frozen.items() if k != "fingerprint"})
        != frozen["fingerprint"]
    ):
        raise ValueError("Frozen manifest changed")
    for filename, key in (
        ("questions.jsonl", "questions_sha256"),
        ("references.jsonl", "references_sha256"),
        ("config.json", "config_sha256"),
    ):
        if file_sha256(root / filename) != frozen[key]:
            raise ValueError("Frozen payload changed")
    if read(root / "config.json") != cfg or file_sha256(__file__) != frozen["script_sha256"]:
        raise ValueError("Protocol/script changed after selection freeze")
    return frozen


def validate_bank(bank, questions, cfg, codec, cp, k):
    m = bank.manifest
    expected = GenerationConfig(
        **cfg["generation"], eos_token_id=codec.eos_token_id, pad_token_id=codec.pad_token_id
    ).to_dict()
    if (
        rows(bank.root / "questions.jsonl") != questions
        or m["generation"] != expected
        or m["trial_seeds"] != cfg["trial_seeds"]
        or m["candidates_per_question"] != k
        or m["batch_size"] != cfg["batch_size"]
        or m["precision"] != cfg["precision"]
        or len(m["checkpoints"]) != 1
        or m["checkpoints"][0]["sha256"] != cp["sha256"]
        or m["tokenizer_fingerprint"] != codec.fingerprint
        or m["implementation"] != package_fingerprint()["files"]
    ):
        raise ValueError("Committed bank differs from the frozen pilot")
    return bank


def logger(root):
    def log(event, **values):
        row = canonical_json({"event": event, **values})
        print(row, flush=True)
        with (root / "run.log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(row + "\n")

    return log


def repeat_proof(root, bank):
    a, b = SampleBank(root / "repeat-a"), SampleBank(root / "repeat-b")
    aa, bb = rows(a.root / "candidates.jsonl"), rows(b.root / "candidates.jsonl")
    if aa != bb:
        raise ValueError("Seed repeat changed stored tokens or log probabilities")
    lookup = {
        (r["question_id"], r["trial_seed"], r["candidate_index"]): r
        for r in rows(bank.root / "candidates.jsonl")
    }
    if not all(lookup[r["question_id"], r["trial_seed"], r["candidate_index"]] == r for r in aa):
        raise ValueError("Repeated batch differs from matching full-bank prefix")
    return {
        "repeated_candidates": len(aa),
        "tokens_and_logprobs_exact": True,
        "full_bank_matching_prefix_exact": True,
        "repeat_bank_fingerprints": [a.fingerprint, b.fingerprint],
    }


def run(config, device):
    cfg, codec, cp = settings(config)
    root = ROOT / cfg["output"]
    if not (root / "frozen.json").exists():
        prepare(config)
    frozen = check_frozen(root, cfg)
    # No reference payload read during generation/replay.
    questions = rows(root / "questions.jsonl")
    if (root / "generation_receipt.json").exists():
        return summarize(config)
    log = logger(root)
    seed_everything(42, deterministic=True, num_threads=1)
    environment = inspect_environment(device)
    if not environment["validation"]["ok"]:
        raise ValueError(environment["validation"]["errors"])
    write_json(
        root / "runtime.json",
        {
            "environment": environment,
            "git": git_metadata(ROOT),
            "package": package_fingerprint(),
            "frozen_fingerprint": frozen["fingerprint"],
        },
    )
    began = time.perf_counter()
    generation = GenerationConfig(
        **cfg["generation"], eos_token_id=codec.eos_token_id, pad_token_id=codec.pad_token_id
    )
    for name, qs, k in (
        ("repeat-a", questions[:1], 8),
        ("repeat-b", questions[:1], 8),
        ("bank", questions, 16),
    ):
        if (root / name / "manifest.json").exists():
            log("reuse_committed_bank", name=name)
            validate_bank(SampleBank(root / name), qs, cfg, codec, cp, k)
            continue
        build_bank(
            root / name,
            qs,
            codec,
            [cp],
            generation=generation,
            trial_seeds=cfg["trial_seeds"],
            candidates_per_question=k,
            batch_size=cfg["batch_size"],
            device=device,
            precision=cfg["precision"],
            log=log,
        )
    bank = SampleBank(root / "bank")
    validate_bank(bank, questions, cfg, codec, cp, 16)
    proof = repeat_proof(root, bank)
    policies = [Policy(f"fixed-k{k}", "fixed", k, k) for k in cfg["fixed_k"]]
    if not (root / "replay/manifest.json").exists():
        create_replay(bank, policies, root / "replay", log=log)
    load_replay(root / "replay", bank)  # Commit and verify decisions BEFORE scoring.
    if not (root / "greedy.jsonl").exists():
        model, _ = load_selected(cp["path"], codec, cp["sha256"])
        model.to(device).eval()
        greedy = generate_questions(
            model,
            codec,
            questions,
            GenerationConfig(
                max_new_tokens=cfg["generation"]["max_new_tokens"],
                eos_token_id=codec.eos_token_id,
                pad_token_id=codec.pad_token_id,
            ),
            batch_size=8,
            seed=42,
            precision=cfg["precision"],
            emit=log,
        )
        write_rows(root / "greedy.jsonl", greedy)
        del model
        gc.collect()
    proof.update(
        wall_seconds_this_invocation=time.perf_counter() - began,
        bank_fingerprint=bank.fingerprint,
        greedy_sha256=file_sha256(root / "greedy.jsonl"),
    )
    write_json(root / "generation_receipt.json", proof)
    log("generation_and_gold_free_replay_complete", **proof)
    return summarize(config)


def metric_counts(values):
    return {
        "n": len(values),
        **{
            k: sum(bool(r[k]) for r in values)
            for k in ("correct", "numeric_exact", "format_valid", "verified", "joint_verified")
        },
    }


def evaluate_prefix(scored, decision, reference):
    """Post-decision labels only; never called by replay or generation."""
    prefix = scored[: decision["draws"]]
    representative = decision["representative_index"]
    numeric = decision["answer"] == reference["final_answer"]
    primary = numeric and representative is not None and prefix[representative]["format_valid"]
    return {
        "numeric_majority_correct": numeric,
        "primary_representative_correct": primary,
        "primary_coverage": any(r["correct"] for r in prefix),
        "numeric_coverage": any(r["numeric_exact"] for r in prefix),
        "verified_coverage": any(r["joint_verified"] for r in prefix),
        "observed_generated_tokens": decision["observed_generated_tokens"],
        "wrong_high_agreement": not numeric
        and decision["answer"] is not None
        and decision["history"][-1]["top_votes"] * 5 >= len(prefix) * 4,
    }


def summarize(config):
    cfg, codec, cp = settings(config)
    root = ROOT / cfg["output"]
    frozen = check_frozen(root, cfg)
    questions = rows(root / "questions.jsonl")
    bank = validate_bank(SampleBank(root / "bank"), questions, cfg, codec, cp, 16)
    for name in ("repeat-a", "repeat-b"):
        validate_bank(SampleBank(root / name), questions[:1], cfg, codec, cp, 8)
    replay_meta, decisions = load_replay(root / "replay", bank)
    proof = repeat_proof(root, bank)
    generation = read(root / "generation_receipt.json")
    if file_sha256(root / "greedy.jsonl") != generation["greedy_sha256"]:
        raise ValueError("Greedy payload changed since generation commit")
    # Gold is opened only after both immutable bank and replay are verified above.
    refs = rows(root / "references.jsonl")
    refmap = {r["question_id"]: r for r in refs}
    candidates = rows(bank.root / "candidates.jsonl")
    adapted, scoring_refs = [], []
    for r in candidates:
        qid = f"{r['question_id']}-{r['trial_seed']}-{r['candidate_index']}"
        adapted.append(r | {"question_id": qid})
        scoring_refs.append(refmap[r["question_id"]] | {"question_id": qid})
    scored, _ = score(adapted, scoring_refs, codec)
    groups = {}
    for r, labelled in zip(candidates, scored, strict=True):
        groups.setdefault((r["question_id"], r["trial_seed"]), []).append(labelled)
    greedy, _ = score(rows(root / "greedy.jsonl"), refs, codec)
    greedy_map = {r["question_id"]: r for r in greedy}
    labelled_decisions = []
    for d in decisions:
        ref = refmap[d["question_id"]]
        metrics = evaluate_prefix(groups[d["question_id"], d["trial_seed"]], d, ref)
        labelled_decisions.append(
            {k: d[k] for k in ("question_id", "trial_seed", "policy_id")}
            | {"panel": ref["panel"]}
            | metrics
        )
    panels = {}
    for panel in PANELS:
        ids = {r["question_id"] for r in refs if r["panel"] == panel}
        ps = [s for r, s in zip(candidates, scored, strict=True) if r["question_id"] in ids]
        entries = []
        for seed in cfg["trial_seeds"]:
            for k in cfg["fixed_k"]:
                ds = [
                    d
                    for d in labelled_decisions
                    if d["panel"] == panel
                    and d["trial_seed"] == seed
                    and d["policy_id"] == f"fixed-k{k}"
                ]
                keys = set(ds[0]) - {"question_id", "trial_seed", "policy_id", "panel"}
                entries.append(
                    {
                        "seed": seed,
                        "k": k,
                        "questions": len(ds),
                        **{key: sum(d[key] for d in ds) for key in sorted(keys)},
                    }
                )
        panels[panel] = {
            "questions": len(ids),
            "greedy": metric_counts([greedy_map[q] for q in ids]),
            "sampled": metric_counts(ps),
            "fixed_k": entries,
            "sampled_by_operator": {
                op: metric_counts(
                    [
                        s
                        for r, s in zip(candidates, scored, strict=True)
                        if r["question_id"] in ids and refmap[r["question_id"]]["operator"] == op
                    ]
                )
                for op in ("+", "-")
            },
        }
    result = {
        "name": cfg["name"],
        "scope": "development_feasibility_only_no_calibration",
        "frozen_fingerprint": frozen["fingerprint"],
        "checkpoint_sha256": cp["sha256"],
        "bank_fingerprint": bank.fingerprint,
        "replay_fingerprint": replay_meta["fingerprint"],
        "records": len(candidates),
        "decisions": len(decisions),
        "panels": panels,
        "sampled_generated_tokens": sum(r["token_count"] for r in candidates),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in candidates)),
        "seed_repeat": proof,
        "generation_receipt": generation,
        "runtime_sha256": file_sha256(root / "runtime.json"),
        "scoring_protocol": "context-source-compatible-native-format-final-v1",
        "limitations": [
            "All numeric groups and forms are reused observed development; not heldout efficacy.",
            "24-question metadata core and 4 outcome-conditioned regressions reported separately.",
            "Two RNG trials on shared facts; not independent question replications.",
            "Fixed-K is numeric plurality, earliest tie; primary checks its first representative.",
            "Tokens are offline prefix costs; no online latency/VRAM or confidence calibration.",
            "Raw model log-probabilities are not probabilities of answer correctness.",
        ],
    }
    write_rows(root / "scored_candidates.jsonl", scored)
    write_rows(root / "scored_decisions.jsonl", labelled_decisions)
    write_rows(root / "scored_greedy.jsonl", greedy)
    bank.assert_unchanged()
    write_json(root / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    result = (
        prepare(args.config)
        if args.action == "prepare"
        else run(args.config, args.device)
        if args.action == "run"
        else summarize(args.config)
    )
    print(
        canonical_json(
            {"event": "pilot_" + args.action + "_passed", "fingerprint": config_digest(result)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
