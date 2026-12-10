"""Exact column subtraction supervision and preserved parent/fresh-offset development gates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from llm_scratch.arithmetic_repair.data import Corpus as ParentCorpus
from llm_scratch.arithmetic_repair.data import make_row, regime_for
from llm_scratch.data.collator import collate_tokenized
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.easy_recovery.data import pair
from llm_scratch.reasoning.formatting import encode_sft_example
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.io import write_json

PARTS = ("train", "selection", "gate", "offset_gate")


def emit(event, **fields):
    print(canonical_json({"event": event, **fields}), flush=True)


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def column(left, right, incoming):
    if (
        any(type(v) is not int or not 0 <= v <= 9 for v in (left, right))
        or type(incoming) is not int
        or incoming not in (0, 1)
    ):
        raise ValueError("Invalid decimal-column operands or incoming borrow")
    outgoing = int(left - right - incoming < 0)
    augmented = left + 10 * outgoing
    return {
        "left": left,
        "right": right,
        "incoming": incoming,
        "borrow": outgoing,
        "augmented": augmented,
        "digit": augmented - right - incoming,
    }


def steps(a, b):
    if any(type(x) is not int or not 0 <= x <= 999 for x in (a, b)):
        raise ValueError("Column subtraction supports nonnegative three-digit operands")
    high, low = max(a, b), min(a, b)
    units = column(high % 10, low % 10, 0)
    tens = column(high // 10 % 10, low // 10 % 10, units["borrow"])
    hundreds = high // 100 - low // 100 - tens["borrow"]
    magnitude = 100 * hundreds + 10 * tens["digit"] + units["digit"]
    if not 0 <= hundreds <= 9 or magnitude != abs(a - b):
        raise ValueError("Column subtraction reconstruction failed")
    return {
        "high": high,
        "low": low,
        "negative": a < b,
        "units": units,
        "tens": tens,
        "hundreds": hundreds,
        "magnitude": magnitude,
    }


def digit_trace(a, b):
    s = steps(a, b)
    u, t = s["units"], s["tens"]
    return (
        f"S = {'-' if s['negative'] else '+'}; H = {s['high']}; L = {s['low']}.\n"
        f"B1 = {u['borrow']}; U = {u['augmented']} - {u['right']} - 0 = {u['digit']}.\n"
        f"B2 = {t['borrow']}; T = {t['augmented']} - {t['right']} - "
        f"{t['incoming']} = {t['digit']}.\n"
        f"C = {s['high'] // 100} - {s['low'] // 100} - {t['borrow']} = {s['hundreds']}.\n"
        f"Digits = {s['hundreds']} {t['digit']} {u['digit']}; V = {s['magnitude']}.\n"
        f"R1 = {a} - {b} = {a - b}."
    )


def transform(base, arm, codec):
    if arm not in ("digit", "control"):
        raise ValueError("Unknown digit-curriculum arm")
    r = dict(base)
    a, b = r["operands"]
    plain = f"R1 = {a} {r['operator']} {b} = {r['final_answer']}."
    detailed = digit_trace(a, b) if r["operator"] == "-" else None
    reasoning = detailed if arm == "digit" and detailed is not None else plain
    r.update(
        one_line_reasoning=plain,
        digit_reasoning=detailed,
        reasoning=reasoning,
        supervision="column" if reasoning == detailed else "one_line",
    )
    r.update(encode_sft_example(codec, r["prompt"], reasoning, r["final_answer"]))
    return r


def atomic(left, right, incoming, template, codec):
    s = column(left, right, incoming)
    if template == "column":
        text = (
            f"Column subtraction: top digit {left}, bottom digit {right}, "
            f"incoming borrow {incoming}. "
            "Give the result digit after borrowing from the next column."
        )
    elif template == "numeric":
        text = (
            f"For one decimal column, subtract bottom = {right} and borrow-in = {incoming} "
            f"from top = {left}. Output the result digit (0-9)."
        )
    else:
        raise ValueError("Unknown atomic template")
    reasoning = f"B = {s['borrow']}. D = {s['augmented']} - {right} - {incoming} = {s['digit']}."
    return {
        "question_id": "digit-cell-" + config_digest([left, right, incoming, template]),
        "group": "column-" + config_digest([left, right, incoming]),
        "task": "digit_cell",
        "split": "train",
        "partition": "train",
        "left": left,
        "right": right,
        "incoming": incoming,
        "template": template,
        "prompt": text,
        "reasoning": reasoning,
        "final_answer": str(s["digit"]),
        **encode_sft_example(codec, text, reasoning, str(s["digit"])),
    }


def primitive_groups(a, b):
    s = steps(a, b)
    result = set()
    for v in (s["units"], s["tens"]):
        result |= {
            pair(v["augmented"], v["right"]),
            pair(v["augmented"] - v["right"], v["incoming"]),
        }
    result |= {
        pair(s["high"] // 100, s["low"] // 100),
        pair(s["high"] // 100 - s["low"] // 100, s["tens"]["borrow"]),
    }
    return result


def offset_bases(excluded, seed, per_cell):
    result, used = [], set(excluded)
    for negative in (False, True):
        for needs_borrow in (False, True):
            pool = sorted(
                (
                    (a, b)
                    for a in range(31, 100)
                    for b in range(31, 100)
                    if a != b
                    and (a < b) == negative
                    and bool(steps(a, b)["units"]["borrow"] or steps(a, b)["tens"]["borrow"])
                    == needs_borrow
                ),
                key=lambda ab: config_digest([seed, *ab]),
            )
            accepted = 0
            for a, b in pool:
                views = ((a, b), (a + 100, b + 100), (a + 100, b), (a, b + 100))
                groups = {pair(x, y) for x, y in views}
                if groups & used:
                    continue
                used |= groups
                result.append((a, b))
                accepted += 1
                if accepted == per_cell:
                    break
            if accepted != per_cell:
                raise ValueError("Not enough fresh offset groups")
    return result


def prepare(config, parent_root, diagnostic_plan, tokenizer, output):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    expected = {
        "schema_version",
        "seed",
        "block_size",
        "parent_fingerprint",
        "source_checkpoint_sha256",
        "diagnostic_plan_sha256",
        "tokenizer_fingerprint",
        "offset_per_cell",
    }
    if (
        set(cfg) != expected
        or cfg["schema_version"] != 1
        or type(cfg["seed"]) is not int
        or type(cfg["offset_per_cell"]) is not int
        or cfg["offset_per_cell"] < 1
        or type(cfg["block_size"]) is not int
        or cfg["block_size"] < 128
    ):
        raise ValueError("Invalid digit curriculum protocol")
    if file_sha256(diagnostic_plan) != cfg["diagnostic_plan_sha256"]:
        raise ValueError("Subtraction diagnosis plan mismatch")
    codec = ByteBPETokenizer.load(tokenizer, expected_fingerprint=cfg["tokenizer_fingerprint"])
    parent = {k: ParentCorpus(parent_root, k, codec) for k in ("train", "selection", "gate")}
    m = parent["train"].meta
    if m["fingerprint"] != cfg["parent_fingerprint"]:
        raise ValueError("Parent arithmetic dataset mismatch")
    diagnosed = json.loads(Path(diagnostic_plan).read_text(encoding="utf-8"))
    prior_pairs = {pair(r["a"], r["b"]) for r in diagnosed["rows"] if r["base_id"] is not None}
    excluded = set(m["excluded_groups"]) | prior_pairs
    all_parent = {r["group"] for c in parent.values() for r in c.examples}
    files = {}
    for arm in ("digit", "control"):
        for split in ("train", "selection"):
            rows = parent[split].examples
            if split == "selection":
                rows = [r for r in rows if r["template"] in ("r1", "symbolic")]
            files[f"{split}-{arm}.jsonl"] = [transform(r, arm, codec) for r in rows]
    files["gate.jsonl"] = [transform(r, "control", codec) for r in parent["gate"].examples]
    auxiliary = [
        atomic(a, b, incoming, template, codec)
        for a in range(10)
        for b in range(10)
        for incoming in (0, 1)
        for template in ("column", "numeric")
    ]
    auxiliary.sort(key=lambda r: config_digest([cfg["seed"], r["question_id"]]))
    files["digit_cells.jsonl"] = auxiliary
    offsets = []
    for a, b in offset_bases(excluded | all_parent, cfg["seed"], cfg["offset_per_cell"]):
        for view, (x, y) in zip(
            ("nn", "hh", "hn", "nh"),
            ((a, b), (a + 100, b + 100), (a + 100, b), (a, b + 100)),
            strict=True,
        ):
            r = make_row(x, y, "-", regime_for(x, y, "-"), "validation", "r1", codec)
            r.update(
                partition="offset_gate",
                probe_base_id=config_digest([a, b]),
                probe_view=view,
                probe_a=a,
                probe_b=b,
            )
            offsets.append(transform(r, "control", codec))
    files["offset_gate.jsonl"] = offsets
    primitive = set()
    for r in files["train-digit.jsonl"]:
        if r["operator"] == "-":
            primitive |= primitive_groups(*r["operands"])
    for r in auxiliary:
        s = column(r["left"], r["right"], r["incoming"])
        primitive |= {
            pair(s["augmented"], s["right"]),
            pair(s["augmented"] - s["right"], s["incoming"]),
        }
    if primitive & set(m["protected_groups"]):
        raise ValueError("Digit primitive would expose a protected WP09 confidence fact")
    if any(r["group"] in excluded for r in files["train-digit.jsonl"]):
        raise ValueError("Protected/diagnosed top-level fact appears in training")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    specs = {}
    for name, rows in files.items():
        if max(len(r["input_ids"]) for r in rows) > cfg["block_size"]:
            raise ValueError("Digit trace exceeds block cap; no truncation allowed")
        p = output / name
        p.write_text(
            "".join(canonical_json(r) + "\n" for r in rows), encoding="utf-8", newline="\n"
        )
        specs[name] = {
            "sha256": file_sha256(p),
            "records": len(rows),
            "max_tokens": max(len(r["input_ids"]) for r in rows),
        }
    top_groups = {
        k: {r["group"] for r in files[f"{k}-digit.jsonl"]} for k in ("train", "selection")
    }
    top_groups["gate"] = {r["group"] for r in files["gate.jsonl"]}
    top_groups["offset_gate"] = {r["group"] for r in offsets}
    seen = set()
    for groups in top_groups.values():
        if groups & seen:
            raise ValueError("Whole-problem partition leakage")
        seen |= groups
    meta = {
        "schema_version": 1,
        "scope": "digit-subtraction-v1",
        "config": cfg,
        "vocab_size": len(codec),
        "tokenizer_fingerprint": codec.fingerprint,
        "block_size": cfg["block_size"],
        "splits": specs,
        "legacy_confidence_groups": m["protected_groups"],
        "excluded_top_level_groups": sorted(excluded),
        "parent_files": {f"{k}.jsonl": m["splits"][k]["sha256"] for k in parent},
        "whole_groups": {k: len(v) for k, v in top_groups.items()},
        "primitive_overlap_selection_groups": len(primitive & top_groups["selection"]),
        "primitive_overlap_gate_groups": len(primitive & top_groups["gate"]),
        "protected_confidence_primitive_overlap": 0,
        "scope_limit": "Known development cohorts; atomic digit facts are intentionally shared.",
        "training_mix": "Whole questions plus cyclic digit cells, at least 25% atomic slots.",
        "reserved_confidence_payloads_opened": False,
    }
    meta["fingerprint"] = config_digest(meta)
    write_json(output / "manifest.json", meta)
    emit("digit_curriculum_ready", output=str(output), fingerprint=meta["fingerprint"], files=specs)
    return output


class Corpus:
    def __init__(self, root, partition_name, codec, arm="digit"):
        if arm not in ("digit", "control") or partition_name not in PARTS:
            raise ValueError("Invalid digit curriculum arm/partition")
        self.root, self.partition, self.arm, self.codec = Path(root), partition_name, arm, codec
        self.split = "train" if partition_name == "train" else "validation"
        self.meta = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        m = self.meta
        if (
            m.get("scope") != "digit-subtraction-v1"
            or m.get("tokenizer_fingerprint") != codec.fingerprint
            or config_digest({k: v for k, v in m.items() if k != "fingerprint"})
            != m.get("fingerprint")
        ):
            raise ValueError("Digit manifest/tokenizer mismatch")
        name = (
            f"{partition_name}-{arm}.jsonl"
            if partition_name in ("train", "selection")
            else f"{partition_name}.jsonl"
        )
        names = [name, "digit_cells.jsonl"] if partition_name == "train" else [name]
        loaded = {}
        for file in names:
            path = self.root / file
            if file_sha256(path) != m["splits"][file]["sha256"]:
                raise ValueError("Digit payload checksum mismatch")
            rows = read_rows(path)
            if len(rows) != m["splits"][file]["records"]:
                raise ValueError("Digit payload count mismatch")
            for r in rows:
                if r["task"] == "digit_cell":
                    if file != "digit_cells.jsonl" or partition_name != "train":
                        raise ValueError("Atomic training cells cannot appear in development gates")
                    expected = atomic(r["left"], r["right"], r["incoming"], r["template"], codec)
                else:
                    a, b = r["operands"]
                    base = make_row(
                        a, b, r["operator"], r["regime"], self.split, r["template"], codec
                    )
                    base["partition"] = partition_name
                    if partition_name == "offset_gate":
                        va, vb = r["probe_a"], r["probe_b"]
                        views = {
                            "nn": (va, vb),
                            "hh": (va + 100, vb + 100),
                            "hn": (va + 100, vb),
                            "nh": (va, vb + 100),
                        }
                        if views[r["probe_view"]] != (a, b):
                            raise ValueError("Invalid offset probe")
                        base.update(
                            probe_a=va,
                            probe_b=vb,
                            probe_base_id=config_digest([va, vb]),
                            probe_view=r["probe_view"],
                        )
                    expected = transform(
                        base, arm if partition_name in ("train", "selection") else "control", codec
                    )
                    if r["group"] in m["excluded_top_level_groups"]:
                        raise ValueError("Protected whole-problem fact in digit curriculum")
                if expected != r or len(r["input_ids"]) > m["block_size"]:
                    raise ValueError("Digit arithmetic/trace/framing mismatch")
            loaded[file] = rows
        whole = loaded[name]
        if partition_name == "train":
            cells = loaded["digit_cells.jsonl"]
            slots = max(len(cells), math.ceil(len(whole) / 3))
            self.unique_examples = whole + cells
            self.examples = whole + [cells[i % len(cells)] for i in range(slots)]
        else:
            self.unique_examples = self.examples = whole
        self.repeat = 1
        self.stamps = {
            p: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in [self.root / n for n in names] + [self.root / "manifest.json"]
        }

    def assert_unchanged(self):
        if any((p.stat().st_size, p.stat().st_mtime_ns) != v for p, v in self.stamps.items()):
            raise RuntimeError("Digit curriculum changed during execution")

    @property
    def identity(self):
        self.assert_unchanged()
        return {
            "fingerprint": self.meta["fingerprint"],
            "partition": self.partition,
            "arm": self.arm,
            "virtual_rows": len(self),
        }

    def __len__(self):
        return len(self.examples)

    def batch(self, indices):
        self.assert_unchanged()
        return {
            k: torch.tensor(v, dtype=torch.long)
            for k, v in collate_tokenized([self.examples[i] for i in indices], self.codec).items()
        }

    def validation_batches(self, size):
        for start in range(0, len(self), size):
            yield self.batch(list(range(start, min(start + size, len(self)))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "parent-root", "diagnostic-plan", "tokenizer", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    prepare(a.config, a.parent_root, a.diagnostic_plan, a.tokenizer, a.output)


if __name__ == "__main__":
    main()
