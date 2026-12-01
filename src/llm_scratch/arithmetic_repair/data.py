"""Fact-grouped arithmetic ranges and instruction forms, excluding the old confidence bank."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch

from llm_scratch.data.collator import collate_tokenized
from llm_scratch.data.datasets import file_sha256
from llm_scratch.easy_recovery.data import pair
from llm_scratch.reasoning.formatting import encode_sft_example
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.io import write_json

BANDS = {"small": (1, 30), "medium": (31, 99), "three": (100, 199)}
REGIMES = tuple(
    f"{a}-{b}-{op}" for i, a in enumerate(BANDS) for b in list(BANDS)[i:] for op in ("add", "sub")
)
CONTROL = {f"{b}-{b}-{op}" for b in ("small", "medium") for op in ("add", "sub")}
TEMPLATES = ("r1", "symbolic", "compute", "instruction", "unseen_wording")


def emit(event, **fields):
    print(canonical_json({"event": event, **fields}), flush=True)


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def partition(group, seed):
    slot = int(config_digest([seed, group])[:16], 16) % 100
    return "train" if slot < 70 else "selection" if slot < 85 else "gate"


def regime_for(a, b, op):
    if any(type(v) is not int or not 1 <= v <= 199 for v in (a, b)) or op not in ("+", "-"):
        raise ValueError("Unsupported arithmetic operands/operator")
    bands = [next(k for k, (lo, hi) in BANDS.items() if lo <= v <= hi) for v in (a, b)]
    bands.sort(key=list(BANDS).index)
    return "-".join([*bands, "add" if op == "+" else "sub"])


def prompt(a, b, op, template):
    word = "sum" if op == "+" else "difference"
    if template == "r1":
        return f"R1 is the {word} of {a} and {b}. What is R1? Give only the numeric answer."
    if template == "symbolic":
        return f"What is {a} {op} {b}?"
    if template == "compute":
        return f"Compute {a} {op} {b} and give the result."
    if template == "instruction":
        return f"Start with {a}. {'Add' if op == '+' else 'Subtract'} {b}. What number do you get?"
    if template == "unseen_wording":
        return f"Find the {word}: the first number is {a} and the second number is {b}."
    raise ValueError("Unknown arithmetic instruction template")


def make_row(a, b, op, regime, split, template, codec):
    if regime != regime_for(a, b, op):
        raise ValueError("Arithmetic regime does not match operands/operator")
    result = a + b if op == "+" else a - b
    group = pair(a, b)
    reasoning = f"R1 = {a} {op} {b} = {result}."
    text = prompt(a, b, op, template)
    return {
        "question_id": "repair-" + config_digest([group, a, b, op, template]),
        "group": group,
        "operands": [a, b],
        "operator": op,
        "expression": {"operator": op, "left": {"value": a}, "right": {"value": b}},
        "task": "single",
        "origin": "authored",
        "split": split,
        "regime": regime,
        "difficulty": regime,
        "template": template,
        "prompt_length": "short",
        "prompt": text,
        "reasoning": reasoning,
        "final_answer": str(result),
        "negative_result": result < 0,
        **encode_sft_example(codec, text, reasoning, str(result)),
    }


def audit(parts, excluded):
    previous = set()
    for split, rows in parts.items():
        groups = {r["group"] for r in rows}
        if groups & (previous | excluded):
            raise ValueError("Arithmetic fact-group leakage or protected fact exposure")
        if len({r["question_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate arithmetic repair IDs")
        if any(r["split"] != split for r in rows):
            raise ValueError("Arithmetic partition mismatch")
        if split != "gate" and any(r["template"] == "unseen_wording" for r in rows):
            raise ValueError("Reserved wording appeared in training/selection")
        previous |= groups


def prepare(config, tokenizer, protected_index, prior_train, diagnostic_plan, output):
    from llm_scratch.data.tokenizer import ByteBPETokenizer

    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    fields = {
        "schema_version",
        "seed",
        "facts_per_regime",
        "block_size",
        "tokenizer_fingerprint",
        "source_checkpoint_sha256",
        "protected_index_sha256",
        "prior_train_sha256",
        "diagnostic_plan_sha256",
    }
    if (
        set(cfg) != fields
        or cfg["schema_version"] != 1
        or set(cfg["facts_per_regime"]) != {"train", "selection", "gate"}
        or any(type(n) is not int or n < 2 or n % 2 for n in cfg["facts_per_regime"].values())
        or type(cfg["seed"]) is not int
        or not 0 <= cfg["seed"] < 2**32
        or type(cfg["block_size"]) is not int
        or cfg["block_size"] < 32
    ):
        raise ValueError("Invalid balanced arithmetic data configuration")
    for name, path in (
        ("protected_index", protected_index),
        ("prior_train", prior_train),
        ("diagnostic_plan", diagnostic_plan),
    ):
        if file_sha256(path) != cfg[name + "_sha256"]:
            raise ValueError(f"Repair preparation checksum mismatch: {name}")
    index = read_rows(protected_index)
    if any(
        set(r) != {"question_id", "partition", "difficulty", "semantic_id", "fact_groups"}
        for r in index
    ):
        raise ValueError("Use only the answer-free WP09 index, not reference/question files")
    protected = {g for r in index for g in r["fact_groups"]}
    if not all(re.fullmatch(r"pair-[a-f0-9]{64}", g) for g in protected):
        raise ValueError("Invalid opaque fact-group index")
    diagnosed = json.loads(Path(diagnostic_plan).read_text(encoding="utf-8"))
    excluded = protected | {pair(r["a"], r["b"]) for r in diagnosed["rows"]}
    prior = {pair(*r["operands"]) for r in read_rows(prior_train)}
    codec = ByteBPETokenizer.load(tokenizer, expected_fingerprint=cfg["tokenizer_fingerprint"])
    parts = {k: [] for k in cfg["facts_per_regime"]}
    for regime in REGIMES:
        left, right, operation = regime.split("-")
        op = "+" if operation == "add" else "-"
        pools = {k: [] for k in parts}
        aa, bb = BANDS[left], BANDS[right]
        for a in range(aa[0], aa[1] + 1):
            for b in range(bb[0], bb[1] + 1):
                if left == right and a > b:
                    continue
                group = pair(a, b)
                if group in excluded:
                    continue
                if op == "-" and int(config_digest([cfg["seed"], group, "direction"])[0], 16) % 2:
                    x, y = b, a
                else:
                    x, y = a, b
                pools[partition(group, cfg["seed"])].append((x, y, group))
        for split, pool in pools.items():
            count = cfg["facts_per_regime"][split]
            if split != "train":
                pool = [r for r in pool if r[2] not in prior]
            ranked = sorted(pool, key=lambda v: config_digest([cfg["seed"], regime, v[2]]))
            if op == "-":
                chosen = [r for r in ranked if r[0] >= r[1]][: count // 2]
                chosen += [r for r in ranked if r[0] < r[1]][: count // 2]
            else:
                chosen = ranked[:count]
            if len(chosen) != count:
                raise ValueError(f"Insufficient {split}/{regime} facts: {len(chosen)} < {count}")
            for a, b, _ in chosen:
                for template in TEMPLATES if split == "gate" else TEMPLATES[:-1]:
                    row = make_row(
                        a,
                        b,
                        op,
                        regime,
                        "train" if split == "train" else "validation",
                        template,
                        codec,
                    )
                    # The partition label is distinct from the public SFT split field.
                    row["partition"] = split
                    if len(row["input_ids"]) > cfg["block_size"]:
                        raise ValueError("Repair row exceeds context; truncation is forbidden")
                    parts[split].append(row)
        emit("arithmetic_regime_prepared", regime=regime)
    # Audit uses partition names; SFT examples retain train/validation split semantics.
    audit({k: [r | {"split": k} for r in rs] for k, rs in parts.items()}, excluded)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    specs = {}
    for name, rows in parts.items():
        path = output / f"{name}.jsonl"
        path.write_text(
            "".join(canonical_json(r) + "\n" for r in rows), encoding="utf-8", newline="\n"
        )
        specs[name] = {
            "sha256": file_sha256(path),
            "records": len(rows),
            "regimes": dict(Counter(r["regime"] for r in rows)),
            "templates": dict(Counter(r["template"] for r in rows)),
            "fact_groups": len({r["group"] for r in rows}),
            "prior_recovery_train_fact_groups": len({r["group"] for r in rows} & prior),
            "max_tokens": max(len(r["input_ids"]) for r in rows),
        }
    meta = {
        "schema_version": 1,
        "scope": "arithmetic-repair-v1",
        "config": cfg,
        "vocab_size": len(codec),
        "tokenizer_fingerprint": codec.fingerprint,
        "block_size": cfg["block_size"],
        "splits": specs,
        "protected_groups": sorted(protected),
        "prior_recovery_train_groups": sorted(prior),
        "excluded_groups": sorted(excluded),
        "protected_group_count": len(protected),
        "excluded_group_count": len(excluded),
        "arms": {"repair": "all twelve regimes", "control": sorted(CONTROL)},
        "scope_limit": (
            "Development splits; warm-start training exposure is reported, not certified unseen."
        ),
        "reserved_confidence_questions_or_answers_read": False,
        "split_policy": (
            "Unordered operand pair, all operations/directions/templates share one partition."
        ),
    }
    meta["fingerprint"] = config_digest(meta)
    write_json(output / "manifest.json", meta)
    emit("arithmetic_data_ready", output=str(output), fingerprint=meta["fingerprint"], splits=specs)
    return output


class Corpus:
    def __init__(self, root, partition_name, codec, arm="repair"):
        if partition_name not in ("train", "selection", "gate") or arm not in ("repair", "control"):
            raise ValueError("Invalid arithmetic partition/arm")
        self.root, self.partition, self.codec, self.arm = Path(root), partition_name, codec, arm
        self.split = "train" if partition_name == "train" else "validation"
        self.meta = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        m = self.meta
        if (
            m.get("scope") != "arithmetic-repair-v1"
            or config_digest({k: v for k, v in m.items() if k != "fingerprint"})
            != m.get("fingerprint")
            or m.get("tokenizer_fingerprint") != codec.fingerprint
            or m.get("vocab_size") != len(codec)
        ):
            raise ValueError("Arithmetic manifest/tokenizer mismatch")
        path = self.root / f"{partition_name}.jsonl"
        if file_sha256(path) != m["splits"][partition_name]["sha256"]:
            raise ValueError("Arithmetic data checksum mismatch")
        rows = read_rows(path)
        if len(rows) != m["splits"][partition_name]["records"]:
            raise ValueError("Arithmetic row count mismatch")
        for r in rows:
            a, b = r["operands"]
            expected = make_row(a, b, r["operator"], r["regime"], self.split, r["template"], codec)
            expected["partition"] = partition_name
            if (
                expected != r
                or r["group"] in m["excluded_groups"]
                or (partition_name != "train" and r["group"] in m["prior_recovery_train_groups"])
                or partition(r["group"], m["config"]["seed"]) != partition_name
                or len(r["input_ids"]) > m["block_size"]
                or (partition_name != "gate" and r["template"] == "unseen_wording")
            ):
                raise ValueError("Arithmetic row arithmetic/framing/group/template mismatch")
        self.examples = (
            [r for r in rows if r["regime"] in CONTROL]
            if (arm == "control" and partition_name == "train")
            else rows
        )
        self.unique_examples, self.repeat = self.examples, 1
        if not self.examples:
            raise ValueError("Empty arithmetic partition")
        self.stamps = {
            p: (p.stat().st_size, p.stat().st_mtime_ns) for p in (path, self.root / "manifest.json")
        }

    def assert_unchanged(self):
        if any(
            (p.stat().st_size, p.stat().st_mtime_ns) != value for p, value in self.stamps.items()
        ):
            raise RuntimeError("Arithmetic data changed during execution")

    @property
    def identity(self):
        self.assert_unchanged()
        return {
            "fingerprint": self.meta["fingerprint"],
            "partition": self.partition,
            "arm": self.arm,
            "rows": len(self),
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
    for name in (
        "config",
        "tokenizer",
        "protected-index",
        "prior-train",
        "diagnostic-plan",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.config, a.tokenizer, a.protected_index, a.prior_train, a.diagnostic_plan, a.output)


if __name__ == "__main__":
    main()
