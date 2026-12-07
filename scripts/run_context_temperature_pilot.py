"""Portable, sharded temperature pilot. Generation/replay receive question-only inputs."""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import shutil
import sys
import time
import uuid
import zipfile
from collections import Counter
from pathlib import Path

from llm_scratch.context_arithmetic.runner import score
from llm_scratch.curriculum.evaluation import load_selected
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.evaluation.capability import generate_questions
from llm_scratch.inference.config import GenerationConfig
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.reasoning.stopping import Policy
from llm_scratch.research.bank_schema import PAYLOAD_FILES, validate_questions
from llm_scratch.research.policy_replay import create_replay, load_replay
from llm_scratch.research.sample_bank import SampleBank, _runtime, build_bank
from llm_scratch.training.pretrain import atomic_text
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.environment import git_metadata, inspect_environment, package_fingerprint
from llm_scratch.utils.io import write_json
from llm_scratch.utils.seed import seed_everything

PANELS = ("metadata_core", "targeted_offset_regressions")
CHECKPOINT_SHA = "0bbddc083d908581b1dde6034000d518c133f4a4933d4f80f008b71d877b3e29"
KIT_FILES = {
    "worker.py",
    "protocol.json",
    "frozen.json",
    "questions.jsonl",
    "references.jsonl",
    "source_model.pt",
    "grast-0.1.0-py3-none-any.whl",
    *[
        "tokenizer/" + f
        for f in ("vocab.json", "merges.json", "tokenizer_config.json", "tokenizer_manifest.json")
    ],
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def write_rows(path, values):
    atomic_text(Path(path), "".join(canonical_json(r) + "\n" for r in values))


def verify_kit(kit):
    kit = Path(kit).resolve()
    m = read(kit / "bundle_manifest.json")
    if (
        set(m) != {"schema_version", "scope", "files", "fingerprint"}
        or m["schema_version"] != 1
        or m["scope"] != "development_temperature_inference_only"
        or set(m["files"]) != KIT_FILES
        or config_digest({k: v for k, v in m.items() if k != "fingerprint"}) != m["fingerprint"]
    ):
        raise ValueError("Invalid kit manifest")
    actual = {p.relative_to(kit).as_posix() for p in kit.rglob("*") if p.is_file()}
    if actual != KIT_FILES | {"bundle_manifest.json"}:
        raise ValueError("Unexpected kit files")
    for name, sha in m["files"].items():
        p = kit / name
        if p.is_symlink() or file_sha256(p) != sha:
            raise ValueError("Kit payload checksum mismatch: " + name)
    if any(p.is_symlink() for p in kit.rglob("*")):
        raise ValueError("Kit symlinks forbidden")
    cfg, frozen = read(kit / "protocol.json"), read(kit / "frozen.json")
    if (
        frozen["protocol_sha256"] != m["files"]["protocol.json"]
        or frozen["questions_sha256"] != m["files"]["questions.jsonl"]
        or frozen["references_sha256"] != m["files"]["references.jsonl"]
        or frozen["worker_sha256"] != m["files"]["worker.py"]
        or m["files"]["source_model.pt"] != CHECKPOINT_SHA
    ):
        raise ValueError("Freeze/checkpoint differs")
    if package_fingerprint()["sha256"] != cfg["package_fingerprint"]:
        raise ValueError("Installed library differs from frozen implementation")
    codec = ByteBPETokenizer.load(kit / "tokenizer")
    if codec.fingerprint != frozen["tokenizer_fingerprint"]:
        raise ValueError("Tokenizer differs")
    qs = rows(kit / "questions.jsonl")
    validate_questions(qs)
    if len(qs) != 52 or frozen["question_ids"] != [q["question_id"] for q in qs]:
        raise ValueError("Wrong frozen question grid")
    return cfg, frozen, codec, m


def validate_bank(bank, questions, cp, codec, generation, seeds, layout, precision):
    m = bank.manifest
    if (
        rows(bank.root / "questions.jsonl") != questions
        or m["generation"] != generation.to_dict()
        or m["trial_seeds"] != seeds
        or m["batch_size"] != layout["batch_size"]
        or m["candidates_per_question"] != layout["candidates"]
        or m["precision"] != precision
        or m["tokenizer_fingerprint"] != codec.fingerprint
        or len(m["checkpoints"]) != 1
        or m["checkpoints"][0]["sha256"] != cp["sha256"]
        or m["checkpoints"][0]["id"] != cp["id"]
        or m["implementation"] != package_fingerprint()["files"]
    ):
        raise ValueError("Committed bank differs from experiment contract")
    return bank


def retain_incomplete(path, root, log):
    """Retain interrupted writes; only complete checksum-verified commits are reusable."""
    path, root = Path(path).resolve(), Path(root).resolve()
    if path.exists() and not (path / "manifest.json").exists():
        target = root / "incomplete" / (path.name + "-" + uuid.uuid4().hex[:12])
        if not path.is_relative_to(root) or not target.resolve().is_relative_to(root):
            raise ValueError("Interrupted directory is outside the explicit output root")
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
        log("incomplete_write_retained", original=str(path), retained=str(target))


def merge_banks(banks, output):
    """Merge complete homogeneous question shards, without references or selection labels."""
    banks = list(banks)
    if not banks:
        raise ValueError("No complete shards")
    first = banks[0].manifest
    same = set(first) - {"question_ids", "records", "files", "fingerprint"}
    questions, ids = [], set()
    for bank in banks:
        bank.assert_unchanged()
        m = bank.manifest
        if any(m[k] != first[k] for k in same):
            raise ValueError("Shard runtime/checkpoint/generation contracts differ")
        qs = rows(bank.root / "questions.jsonl")
        if ids & {q["question_id"] for q in qs}:
            raise ValueError("Duplicate question shard")
        ids.update(q["question_id"] for q in qs)
        questions.extend(qs)
    validate_questions(questions)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(banks[0].root / "tokenizer", output / "tokenizer")
    write_rows(output / "questions.jsonl", questions)
    with (output / "candidates.jsonl").open("xb") as stream:
        for bank in banks:
            with (bank.root / "candidates.jsonl").open("rb") as source:
                shutil.copyfileobj(source, stream)
    manifest = copy.deepcopy(first)
    manifest.update(
        question_ids=[q["question_id"] for q in questions],
        records=sum(b.manifest["records"] for b in banks),
    )
    manifest["files"] = {
        n: {"sha256": file_sha256(output / n), "size_bytes": (output / n).stat().st_size}
        for n in sorted(PAYLOAD_FILES)
    }
    manifest.pop("fingerprint")
    manifest["fingerprint"] = config_digest(manifest)
    write_json(output / "manifest.json", manifest)
    return SampleBank(output)


def ensure_bank(path, qs, cp, codec, generation, seeds, layout, precision, root, device, log):
    retain_incomplete(path, root, log)
    if (path / "manifest.json").exists():
        log("reuse_committed_bank", directory=str(path))
        bank = SampleBank(path)
    else:
        bank = build_bank(
            path,
            qs,
            codec,
            [cp],
            generation=generation,
            trial_seeds=seeds,
            candidates_per_question=layout["candidates"],
            batch_size=layout["batch_size"],
            precision=precision,
            device=device,
            log=log,
        )
    validate_bank(bank, qs, cp, codec, generation, seeds, layout, precision)
    if bank.manifest["runtime"] != _runtime(device):
        raise ValueError("Committed shard runtime differs from current run")
    return bank


def prove_repeat(a, b, full):
    aa, bb = rows(a.root / "candidates.jsonl"), rows(b.root / "candidates.jsonl")
    lookup = {
        (r["question_id"], r["trial_seed"], r["candidate_index"]): r
        for r in rows(full.root / "candidates.jsonl")
    }
    if aa != bb or not all(
        lookup[r["question_id"], r["trial_seed"], r["candidate_index"]] == r for r in aa
    ):
        raise ValueError("Repeated tokens/logprobs or matching full-bank prefix differ")
    return {
        "records_per_probe": len(aa),
        "tokens_and_logprobs_exact": True,
        "matching_full_bank_prefix_exact": True,
    }


def contract_for(manifest, mode, questions, layout, device):
    return {
        "kit_fingerprint": manifest["fingerprint"],
        "mode": mode,
        "layout": layout,
        "question_ids": [q["question_id"] for q in questions],
        "runtime": _runtime(device),
        "python": list(sys.version_info[:2]),
    }


def logger(root):
    def log(event, **values):
        row = canonical_json({"event": event, **values})
        print(row, flush=True)
        with (root / "run.log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(row + "\n")

    return log


def run(kit, output, mode, device):
    kit, root = Path(kit).resolve(), Path(output).resolve()
    cfg, frozen, codec, manifest = verify_kit(kit)
    seed_everything(42, deterministic=True, num_threads=1)
    environment = inspect_environment(device)
    if not environment["validation"]["ok"]:
        raise ValueError(environment["validation"]["errors"])
    questions = rows(kit / "questions.jsonl")
    if mode == "smoke":
        chosen = set(frozen["smoke_question_ids"])
        questions = [q for q in questions if q["question_id"] in chosen]
    layout = cfg[mode]
    contract = contract_for(manifest, mode, questions, layout, device)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "contract.json").exists():
        if read(root / "contract.json") != contract:
            raise ValueError(
                "Resume requires identical kit/mode/runtime/layout; use a new output root"
            )
    else:
        if any(root.iterdir()):
            raise ValueError("Output root has files but no experiment contract")
        write_json(root / "contract.json", contract)
        write_json(
            root / "runtime.json",
            {"environment": environment, "source_git": git_metadata(Path(__file__).parent)},
        )
    log = logger(root)
    began = time.perf_counter()
    cp = dict(
        id="context-selected400",
        kind="curriculum_selected",
        path=str(kit / "source_model.pt"),
        sha256=CHECKPOINT_SHA,
    )
    snapshots = root / "inputs"
    snapshots.mkdir(exist_ok=True)
    for name in (
        "protocol.json",
        "frozen.json",
        "questions.jsonl",
        "references.jsonl",
        "bundle_manifest.json",
        "worker.py",
    ):
        # References are copied/hashed, never parsed by generation or replay.
        shutil.copyfile(kit / name, snapshots / name)
    arms = []
    for temp in cfg["temperatures"]:
        arm = root / f"t{temp:.1f}"
        arm.mkdir(exist_ok=True)
        generation = GenerationConfig(
            **cfg["generation"],
            temperature=temp,
            eos_token_id=codec.eos_token_id,
            pad_token_id=codec.pad_token_id,
        )
        probes = []
        for label in ("repeat-a", "repeat-b"):
            probes.append(
                ensure_bank(
                    arm / label,
                    questions[:1],
                    cp,
                    codec,
                    generation,
                    cfg["trial_seeds"],
                    layout | {"candidates": layout["batch_size"]},
                    cfg["precision"],
                    root,
                    device,
                    log,
                )
            )
        shards = []
        for start in range(0, len(questions), layout["shard_questions"]):
            shards.append(
                ensure_bank(
                    arm / "shards" / f"q{start:03}",
                    questions[start : start + layout["shard_questions"]],
                    cp,
                    codec,
                    generation,
                    cfg["trial_seeds"],
                    layout,
                    cfg["precision"],
                    root,
                    device,
                    log,
                )
            )
        retain_incomplete(arm / "bank", root, log)
        if not (arm / "bank/manifest.json").exists():
            merge_banks(shards, arm / "bank")
        bank = validate_bank(
            SampleBank(arm / "bank"),
            questions,
            cp,
            codec,
            generation,
            cfg["trial_seeds"],
            layout,
            cfg["precision"],
        )
        # Re-derive the merged grid from committed shards, without copying large outputs again.
        if rows(bank.root / "candidates.jsonl") != [
            r for shard in shards for r in rows(shard.root / "candidates.jsonl")
        ]:
            raise ValueError("Merged bank differs from complete shards")
        proof = prove_repeat(*probes, bank)
        retain_incomplete(arm / "replay", root, log)
        if not (arm / "replay/manifest.json").exists():
            create_replay(
                bank,
                [Policy(f"fixed-k{k}", "fixed", k, k) for k in layout["fixed_k"]],
                arm / "replay",
                log=log,
            )
        rm, _ = load_replay(arm / "replay", bank)
        arms.append(
            {
                "temperature": temp,
                "bank_fingerprint": bank.fingerprint,
                "replay_fingerprint": rm["fingerprint"],
                "repeat": proof,
                "shard_fingerprints": [s.fingerprint for s in shards],
            }
        )
        log("temperature_arm_committed", **arms[-1])
    # All policy decisions are committed before greedy or scoring.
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
            batch_size=layout["batch_size"],
            seed=42,
            precision=cfg["precision"],
            emit=log,
        )
        write_rows(root / "greedy.jsonl", greedy)
        del model
        gc.collect()
    receipt = {
        "arms": arms,
        "greedy_sha256": file_sha256(root / "greedy.jsonl"),
        "contract_fingerprint": config_digest(contract),
    }
    if (root / "generation_receipt.json").exists() and read(
        root / "generation_receipt.json"
    ) != receipt:
        raise ValueError("Existing generation receipt differs")
    write_json(root / "generation_receipt.json", receipt)
    log("matrix_generation_complete", wall_seconds_this_invocation=time.perf_counter() - began)
    return evaluate(kit, root)


def evaluate(kit, root):
    kit, root = Path(kit), Path(root)
    cfg, frozen, codec, manifest = verify_kit(kit)
    contract, receipt = read(root / "contract.json"), read(root / "generation_receipt.json")
    if (
        contract["kit_fingerprint"] != manifest["fingerprint"]
        or receipt["contract_fingerprint"] != config_digest(contract)
        or file_sha256(root / "greedy.jsonl") != receipt["greedy_sha256"]
    ):
        raise ValueError("Generation commit/checksum differs")
    all_q = rows(kit / "questions.jsonl")
    mode = contract["mode"]
    if mode not in ("smoke", "full") or contract["layout"] != cfg[mode]:
        raise ValueError("Stored mode/layout differs from frozen protocol")
    expected_q = (
        all_q
        if mode == "full"
        else [q for q in all_q if q["question_id"] in frozen["smoke_question_ids"]]
    )
    if contract["question_ids"] != [q["question_id"] for q in expected_q]:
        raise ValueError("Stored question selection differs from freeze")
    qs = [q for q in all_q if q["question_id"] in contract["question_ids"]]
    if [q["question_id"] for q in qs] != contract["question_ids"]:
        raise ValueError("Question order differs")
    banks, replays = [], []
    for temp, saved in zip(cfg["temperatures"], receipt["arms"], strict=True):
        arm = root / f"t{temp:.1f}"
        generation = GenerationConfig(
            **cfg["generation"],
            temperature=temp,
            eos_token_id=codec.eos_token_id,
            pad_token_id=codec.pad_token_id,
        )
        cp = dict(id="context-selected400", sha256=CHECKPOINT_SHA)
        bank = validate_bank(
            SampleBank(arm / "bank"),
            qs,
            cp,
            codec,
            generation,
            cfg["trial_seeds"],
            contract["layout"],
            cfg["precision"],
        )
        rm, ds = load_replay(arm / "replay", bank)
        if (
            saved["temperature"] != temp
            or bank.fingerprint != saved["bank_fingerprint"]
            or rm["fingerprint"] != saved["replay_fingerprint"]
            or bank.manifest["runtime"] != contract["runtime"]
        ):
            raise ValueError("Committed temperature outputs changed")
        if rows(bank.root / "questions.jsonl") != qs:
            raise ValueError("Arm questions differ")
        policies = [Policy(f"fixed-k{k}", "fixed", k, k) for k in contract["layout"]["fixed_k"]]
        if rm["policies"] != [vars(p) for p in policies]:
            raise ValueError("Replay policies differ")
        probes = [
            validate_bank(
                SampleBank(arm / label),
                qs[:1],
                cp,
                codec,
                generation,
                cfg["trial_seeds"],
                contract["layout"] | {"candidates": contract["layout"]["batch_size"]},
                cfg["precision"],
            )
            for label in ("repeat-a", "repeat-b")
        ]
        if any(b.manifest["runtime"] != contract["runtime"] for b in probes):
            raise ValueError("Repeat runtime differs")
        proof = prove_repeat(*probes, bank)
        if proof != saved["repeat"]:
            raise ValueError("Repeat proof differs")
        banks.append(bank)
        replays.append(ds)
    # Only now parse gold/scoring metadata. Nothing below feeds policy decisions.
    refs = {
        r["question_id"]: r
        for r in rows(kit / "references.jsonl")
        if r["question_id"] in contract["question_ids"]
    }
    greedy_raw = rows(root / "greedy.jsonl")
    qmap = {q["question_id"]: q for q in qs}
    for g in greedy_raw:
        q = qmap[g["question_id"]]
        if g["question"] != q["question"] or g["prompt_ids_sha256"] != config_digest(
            encode_reasoning_prompt(codec, q["question"])
        ):
            raise ValueError("Greedy prompt mismatch")
    greedy, _ = score(greedy_raw, list(refs.values()), codec)
    greedy_map = {r["question_id"]: r for r in greedy}
    totals, details = [], []
    for temp, bank, ds in zip(cfg["temperatures"], banks, replays, strict=True):
        candidates = rows(bank.root / "candidates.jsonl")
        predictions, labelled_refs = [], []
        for c in candidates:
            qid = f"{c['question_id']}-{c['trial_seed']}-{c['candidate_index']}"
            predictions.append(c | {"question_id": qid})
            labelled_refs.append(refs[c["question_id"]] | {"question_id": qid})
        scored, _ = score(predictions, labelled_refs, codec)
        groups = {}
        for c, s in zip(candidates, scored, strict=True):
            groups.setdefault((c["question_id"], c["trial_seed"]), []).append(s)
        for d in ds:
            ref = refs[d["question_id"]]
            prefix = groups[d["question_id"], d["trial_seed"]][: d["draws"]]
            ri = d["representative_index"]
            correct = d["answer"] == ref["final_answer"]
            details.append(
                {
                    "question_id": d["question_id"],
                    "temperature": temp,
                    "seed": d["trial_seed"],
                    "k": d["draws"],
                    "panel": ref["panel"],
                    "cohort": ref["cohort"],
                    "regime": ref["regime"],
                    "operator": ref["operator"],
                    **ref["strata"],
                    "primary_correct": correct and ri is not None and prefix[ri]["format_valid"],
                    "numeric_correct": correct,
                    "coverage": any(s["correct"] for s in prefix),
                    "verified_coverage": any(s["joint_verified"] for s in prefix),
                    "tokens": d["observed_generated_tokens"],
                }
            )
        totals.append(
            {
                "temperature": temp,
                "records": len(candidates),
                "generated_tokens": sum(c["token_count"] for c in candidates),
                "finish_reasons": dict(Counter(c["finish_reason"] for c in candidates)),
            }
        )
        bank.assert_unchanged()
    table = []
    for temp in cfg["temperatures"]:
        for seed in cfg["trial_seeds"]:
            for k in contract["layout"]["fixed_k"]:
                for panel in PANELS:
                    subset = [
                        d
                        for d in details
                        if (d["temperature"], d["seed"], d["k"], d["panel"])
                        == (temp, seed, k, panel)
                    ]
                    if not subset:
                        continue
                    table.append(
                        {
                            "temperature": temp,
                            "seed": seed,
                            "k": k,
                            "panel": panel,
                            "questions": len(subset),
                            **{
                                key: sum(d[key] for d in subset)
                                for key in (
                                    "primary_correct",
                                    "numeric_correct",
                                    "coverage",
                                    "verified_coverage",
                                    "tokens",
                                )
                            },
                        }
                    )
    write_rows(root / "scored_decisions.jsonl", details)
    write_rows(root / "scored_greedy.jsonl", greedy)
    with (root / "tradeoff.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    strata = []
    for field in ("cohort", "regime", "operator", "direction", "carry_or_borrow_count", "gap_bin"):
        buckets = {}
        for d in details:
            key = (d["temperature"], d["seed"], d["k"], d["panel"], d[field])
            buckets.setdefault(key, []).append(d)
        for key, subset in sorted(buckets.items()):
            strata.append(
                dict(zip(("temperature", "seed", "k", "panel", "value"), key, strict=True))
                | {
                    "dimension": field,
                    "questions": len(subset),
                    "primary_correct": sum(d["primary_correct"] for d in subset),
                    "coverage": sum(d["coverage"] for d in subset),
                    "tokens": sum(d["tokens"] for d in subset),
                }
            )
    comparisons = paired_comparisons(details)
    report = {
        "scope": "reused_observed_development_no_calibration",
        "mode": contract["mode"],
        "kit_fingerprint": manifest["fingerprint"],
        "contract": contract,
        "arms": totals,
        "tradeoff": table,
        "stratified": strata,
        "paired_vs_temperature_0_8": comparisons,
        "greedy_by_panel": {
            panel: {
                "questions": sum(r["panel"] == panel for r in refs.values()),
                "primary_correct": sum(
                    greedy_map[q]["correct"] for q, r in refs.items() if r["panel"] == panel
                ),
            }
            for panel in PANELS
        },
        "greedy_sha256": receipt["greedy_sha256"],
        "generation_receipt_sha256": file_sha256(root / "generation_receipt.json"),
        "no_threshold_fit": True,
        "reserved_confidence_payloads_opened": False,
    }
    write_json(root / "report.json", report)
    return report


def paired_comparisons(details):
    baseline = {
        (d["question_id"], d["seed"], d["k"]): d for d in details if d["temperature"] == 0.8
    }
    buckets = {}
    for d in details:
        if d["temperature"] == 0.8:
            continue
        b = baseline[d["question_id"], d["seed"], d["k"]]
        row = {
            "newly_correct": d["primary_correct"] and not b["primary_correct"],
            "regressed": b["primary_correct"] and not d["primary_correct"],
            "both_correct": b["primary_correct"] and d["primary_correct"],
            "both_wrong": not b["primary_correct"] and not d["primary_correct"],
            "token_delta": d["tokens"] - b["tokens"],
        }
        key = d["temperature"], d["seed"], d["k"], d["panel"]
        buckets.setdefault(key, []).append(row)
    return [
        dict(zip(("temperature", "seed", "k", "panel"), key, strict=True))
        | {"questions": len(values), **{k: sum(v[k] for v in values) for k in values[0]}}
        for key, values in sorted(buckets.items())
    ]


def export(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if not (root / "report.json").exists() or destination.is_relative_to(root):
        raise ValueError("Export requires a completed report and an external ZIP path")
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and not ({"shards", "incomplete"} & set(p.relative_to(root).parts))
    ]
    top = {
        "contract.json",
        "runtime.json",
        "run.log.jsonl",
        "generation_receipt.json",
        "report.json",
        "greedy.jsonl",
        "scored_decisions.jsonl",
        "scored_greedy.jsonl",
        "tradeoff.csv",
    }
    inputs = {
        "protocol.json",
        "frozen.json",
        "questions.jsonl",
        "references.jsonl",
        "bundle_manifest.json",
        "worker.py",
    }
    arms = {f"t{a['temperature']:.1f}" for a in read(root / "report.json")["arms"]}
    for path in files:
        parts = path.relative_to(root).parts
        allowed = (
            len(parts) == 1
            and parts[0] in top
            or len(parts) == 2
            and parts[0] == "inputs"
            and parts[1] in inputs
            or len(parts) >= 3
            and parts[0] in arms
            and parts[1] in {"bank", "replay", "repeat-a", "repeat-b"}
        )
        if not allowed or path.suffix in {".pt", ".pth", ".ckpt"}:
            raise ValueError("Unexpected result export file: " + str(path))
    if any(p.is_symlink() for p in files):
        raise ValueError("Result symlinks forbidden")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(root).as_posix())
    return {"zip": str(destination), "sha256": file_sha256(destination), "files": len(files)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "verify", "export"))
    p.add_argument("--kit", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--zip", type=Path)
    a = p.parse_args()
    if a.action == "export" and a.zip is None:
        p.error("export requires --zip")
    if a.action == "export":
        evaluate(a.kit, a.output)
    result = (
        run(a.kit, a.output, a.mode, a.device)
        if a.action == "run"
        else evaluate(a.kit, a.output)
        if a.action == "verify"
        else export(a.output, a.zip)
    )
    print(
        canonical_json(
            {
                "event": "temperature_pilot_" + a.action + "_passed",
                "result_fingerprint": config_digest(result),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
