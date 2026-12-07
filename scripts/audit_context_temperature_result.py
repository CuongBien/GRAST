"""Audit the final temperature archive and close collection without model inference."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from llm_scratch.context_arithmetic.runner import score
from llm_scratch.data.datasets import file_sha256
from llm_scratch.evaluation.pilot_metrics import extract_generated_final
from llm_scratch.research.bank_schema import PAYLOAD_FILES
from llm_scratch.research.policy_replay import load_replay
from llm_scratch.research.sample_bank import SampleBank
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


worker = module("temperature_audit_worker", "scripts/run_context_temperature_pilot.py")
stages = module("temperature_visible_stages", "scripts/analyze_context_arithmetic_result.py")


def expected_members():
    files = {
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
    files |= {
        "inputs/" + name
        for name in (
            "protocol.json",
            "frozen.json",
            "questions.jsonl",
            "references.jsonl",
            "bundle_manifest.json",
            "worker.py",
        )
    }
    for temp in (0.4, 0.8, 1.2):
        for folder in ("bank", "repeat-a", "repeat-b"):
            files |= {f"t{temp:.1f}/{folder}/{name}" for name in PAYLOAD_FILES | {"manifest.json"}}
        files |= {f"t{temp:.1f}/replay/{name}" for name in ("manifest.json", "decisions.jsonl")}
    return files


def extract(archive, destination):
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        names = [i.filename for i in entries]
        if (
            set(names) != expected_members()
            or len(names) != len(set(names))
            or sum(i.file_size for i in entries) > 512 * 1024**2
            or any(i.file_size > 64 * 1024**2 for i in entries)
        ):
            raise ValueError("Unexpected, duplicate or oversized result archive members")
        for i in entries:
            path = PurePosixPath(i.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in i.filename
                or ":" in i.filename
                or (i.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe result archive path/link")
        destination.mkdir(parents=True, exist_ok=False)
        z.extractall(destination)


def oracle(candidates, gold):
    """Independent post-decision numeric plurality/earliest-tie and token accounting."""
    counts, first = Counter(), {}
    for i, c in enumerate(candidates):
        if c.answer_valid:
            counts[c.extracted_answer] += 1
            first.setdefault(c.extracted_answer, i)
    winner = min(counts, key=lambda a: (-counts[a], first[a])) if counts else None
    return {
        "numeric_correct": winner == gold,
        "primary_correct": winner == gold and candidates[first[winner]].format_valid,
        "coverage": any(
            c.answer_valid and c.format_valid and c.extracted_answer == gold for c in candidates
        ),
        "tokens": sum(c.token_count for c in candidates),
        "winner": winner,
        "winner_votes": counts[winner] if winner is not None else 0,
        "distinct_valid_answers": len(counts),
    }


def audit(archive, kit, output):
    archive, kit, output = map(lambda p: Path(p).resolve(), (archive, kit, output))
    cfg, frozen, codec, manifest = worker.verify_kit(kit)
    registry = worker.read(ROOT / "experiments/context_temperature_pilot_handoff_20261207.json")
    if manifest["fingerprint"] != registry["kit_fingerprint"]:
        raise ValueError("Kit is not the registered final handoff")
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "received"
    extract(archive, raw)
    for p in (raw / "inputs").iterdir():
        if file_sha256(p) != file_sha256(kit / p.name):
            raise ValueError("Cloud input differs from frozen handoff: " + p.name)
    original = output / "cloud_original"
    original.mkdir()
    for name in ("report.json", "scored_decisions.jsonl", "scored_greedy.jsonl", "tradeoff.csv"):
        shutil.copyfile(raw / name, original / name)
    contract = worker.read(raw / "contract.json")
    if contract["mode"] != "full" or contract["layout"] != cfg["full"]:
        raise ValueError("This is not the declared full experiment")
    report = worker.evaluate(kit, raw)  # Checks banks/probes/replay, then re-scores; no forward.
    exact = {
        name: file_sha256(raw / name) == file_sha256(original / name)
        for name in ("report.json", "scored_decisions.jsonl", "scored_greedy.jsonl", "tradeoff.csv")
    }
    if not all(exact.values()):
        raise ValueError("Recomputed cloud scoring differs: " + str(exact))
    refs = {r["question_id"]: r for r in worker.rows(kit / "references.jsonl")}
    for r in refs.values():
        a, b = r["operands"]
        if r["operator"] not in ("+", "-") or r["final_answer"] != str(
            a + b if r["operator"] == "+" else a - b
        ):
            raise ValueError("Incorrect numeric reference")
    greedy = {}
    for r in worker.rows(raw / "greedy.jsonl"):
        parsed = extract_generated_final(r["generated_ids"], codec, r["finish_reason"])
        ref = refs[r["question_id"]]
        greedy[r["question_id"]] = parsed | {
            "correct": parsed["format_valid"] and parsed["predicted_answer"] == ref["final_answer"]
        }
    for panel, values in report["greedy_by_panel"].items():
        actual = [g for q, g in greedy.items() if refs[q]["panel"] == panel]
        if values != {
            "questions": len(actual),
            "primary_correct": sum(g["correct"] for g in actual),
        }:
            raise ValueError("Independent greedy counts disagree")
    cases = {
        q: {
            "question_id": q,
            "question": r["prompt"],
            "panel": r["panel"],
            "cohort": r["cohort"],
            "operands": r["operands"],
            "operator": r["operator"],
            "expected_answer": r["final_answer"],
            "greedy_answer": greedy[q]["predicted_answer"],
            "trials": [],
        }
        for q, r in refs.items()
        if not greedy[q]["correct"]
    }
    descriptive, arms = [], []
    records = decisions = 0
    for temp in cfg["temperatures"]:
        bank = SampleBank(raw / f"t{temp:.1f}/bank")
        rm, ds = load_replay(raw / f"t{temp:.1f}/replay", bank)
        records += bank.manifest["records"]
        decisions += len(ds)
        groups = {(g.question_id, g.trial_seed): g for g in bank.observations()}
        # Verify every published primary/numeric/coverage/cost row against a separate oracle.
        for row in (r for r in report["tradeoff"] if r["temperature"] == temp):
            values = [
                oracle(g.candidates[: row["k"]], refs[g.question_id]["final_answer"])
                for g in groups.values()
                if g.trial_seed == row["seed"] and refs[g.question_id]["panel"] == row["panel"]
            ]
            for key in ("primary_correct", "numeric_correct", "coverage", "tokens"):
                if sum(v[key] for v in values) != row[key]:
                    raise ValueError("Independent fixed-K counts disagree")
        candidates = worker.rows(bank.root / "candidates.jsonl")
        adapted, labelled = [], []
        for c in candidates:
            qid = f"{c['question_id']}-{c['trial_seed']}-{c['candidate_index']}"
            adapted.append(c | {"question_id": qid})
            labelled.append(refs[c["question_id"]] | {"question_id": qid})
        scored, _ = score(adapted, labelled, codec)
        sg = {}
        for c, s in zip(candidates, scored, strict=True):
            sg.setdefault((c["question_id"], c["trial_seed"]), []).append(s)
        for panel in worker.PANELS:
            for seed in cfg["trial_seeds"]:
                metrics = []
                for (qid, trial), group in groups.items():
                    if trial != seed or refs[qid]["panel"] != panel:
                        continue
                    ss = sg[qid, trial]
                    o = oracle(group.candidates, refs[qid]["final_answer"])
                    metrics.append(
                        o
                        | {
                            "correct_draws": sum(s["correct"] for s in ss),
                            "verified_draws": sum(s["joint_verified"] for s in ss),
                            "interpretation_correct": sum(s["interpretation_correct"] for s in ss),
                            "format_valid": sum(s["format_valid"] for s in ss),
                        }
                    )
                    if qid in cases:
                        parts = [stages.visible_stages(s, refs[qid]) for s in ss]
                        cases[qid]["trials"].append(
                            {
                                "temperature": temp,
                                "seed": trial,
                                **metrics[-1],
                                "answer_counts": dict(
                                    Counter(
                                        c.extracted_answer if c.answer_valid else "<invalid>"
                                        for c in group.candidates
                                    )
                                ),
                                "first_visible_difference": dict(
                                    Counter(
                                        p["first_difference"] or "none"
                                        if p["style"] == "context"
                                        else p["style"]
                                        for p in parts
                                    )
                                ),
                            }
                        )
                descriptive.append(
                    {
                        "temperature": temp,
                        "seed": seed,
                        "panel": panel,
                        "questions": len(metrics),
                        "candidates": len(metrics) * 16,
                        "correct_draws": sum(m["correct_draws"] for m in metrics),
                        "verified_draws": sum(m["verified_draws"] for m in metrics),
                        "interpretation_correct": sum(m["interpretation_correct"] for m in metrics),
                        "format_valid": sum(m["format_valid"] for m in metrics),
                        "coverage_but_wrong_plurality": sum(
                            m["coverage"] and not m["primary_correct"] for m in metrics
                        ),
                        "wrong_with_at_least_80pct_agreement": sum(
                            not m["numeric_correct"] and m["winner_votes"] >= 13 for m in metrics
                        ),
                    }
                )
        arms.append(
            {
                "temperature": temp,
                "bank_fingerprint": bank.fingerprint,
                "replay_fingerprint": rm["fingerprint"],
                "records": bank.manifest["records"],
                "runtime": bank.manifest["runtime"],
            }
        )
    if records != 4992 or decisions != 1560 or len(greedy) != 52:
        raise ValueError("Full grid is incomplete")
    compact = {
        k: report[k]
        for k in (
            "scope",
            "mode",
            "kit_fingerprint",
            "arms",
            "tradeoff",
            "paired_vs_temperature_0_8",
            "greedy_by_panel",
            "no_threshold_fit",
            "reserved_confidence_payloads_opened",
        )
    }
    compact["cloud_report_sha256"] = file_sha256(original / "report.json")
    analysis = {
        "scope": "postdecision_descriptive_development_only",
        "by_panel_seed": descriptive,
        "all_greedy_failure_cases": list(cases.values()),
    }
    receipt = {
        "archive_sha256": file_sha256(archive),
        "archive_bytes": archive.stat().st_size,
        "members": len(expected_members()),
        "kit_fingerprint": manifest["fingerprint"],
        "source_commit_from_kit_registry": worker.read(
            ROOT / "experiments/context_temperature_pilot_validation_20261207.json"
        )["source_commit"],
        "worker_sha256": file_sha256(kit / "worker.py"),
        "package_fingerprint": cfg["package_fingerprint"],
        "mode": "full",
        "runtime": contract["runtime"],
        "cloud_python": contract["python"],
        "sampled_candidates": records,
        "replay_decisions": decisions,
        "greedy_completions": 52,
        "repeat_probe_completions": 96,
        "nominal_accepted_completions": 5140,
        "cloud_inputs_match_frozen_kit": True,
        "recomputed_files_byte_identical": exact,
        "independent_numeric_references_verified": 52,
        "independent_primary_numeric_coverage_token_oracle": True,
        "all_three_repeat_proofs_verified": True,
        "local_model_forward_calls": 0,
        "protected_group_overlaps": frozen["forbidden_group_overlaps"],
        "threshold_fitted": False,
        "reserved_confidence_payloads_opened": False,
        "collection_status": "closed_no_further_training_or_benchmark_collection",
    }
    write_json(output / "completed.json", compact)
    write_json(output / "analysis.json", analysis)
    write_json(output / "audit.json", receipt)
    print(
        json.dumps(
            {
                "event": "final_temperature_audit_passed",
                "candidates": records,
                "decisions": decisions,
                "greedy": compact["greedy_by_panel"],
            }
        ),
        flush=True,
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--kit", type=Path, default=ROOT / "dist/context-temperature-pilot-v1/kit")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    audit(a.archive, a.kit, a.output)
