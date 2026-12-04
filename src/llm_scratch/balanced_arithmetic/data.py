"""Replay training facts with both column algorithms; isolate fresh evaluation groups."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from llm_scratch.arithmetic_repair.data import BANDS, REGIMES, make_row, regime_for
from llm_scratch.arithmetic_repair.data import Corpus as ParentCorpus
from llm_scratch.data.collator import collate_tokenized
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.digit_subtraction.data import Corpus as HistoryCorpus
from llm_scratch.digit_subtraction.data import atomic, digit_trace, offset_bases, primitive_groups
from llm_scratch.easy_recovery.data import pair
from llm_scratch.reasoning.formatting import encode_sft_example
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.io import write_json

TRAIN_FORMS = ("r1", "symbolic", "compute", "instruction", "first_second", "calculation")
SELECTION_FORMS = ("r1", "first_second")
GATE_FORMS = (*SELECTION_FORMS, "heldout_pair", "heldout_operands")
PARTS = ("train", "selection", "gate", "offset_gate")


def addition_step(left, right, incoming):
    if (
        any(type(v) is not int or not 0 <= v <= 9 for v in (left, right))
        or type(incoming) is not int
        or incoming not in (0, 1)
    ):
        raise ValueError("Invalid decimal addition cell")
    total = left + right + incoming
    return {"total": total, "carry": total // 10, "digit": total % 10}


def addition_trace(a, b):
    if any(type(v) is not int or not 0 <= v <= 199 for v in (a, b)):
        raise ValueError("Addition operands must be in 0..199")
    u = addition_step(a % 10, b % 10, 0)
    t = addition_step(a // 10 % 10, b // 10 % 10, u["carry"])
    h = a // 100 + b // 100 + t["carry"]
    if h * 100 + t["digit"] * 10 + u["digit"] != a + b:
        raise ValueError("Addition recomposition failed")
    return (
        f"S = +; H = {a}; L = {b}.\n"
        f"C1 = {u['carry']}; U = {a % 10} + {b % 10} + 0 = {u['total']}; D1 = {u['digit']}.\n"
        f"C2 = {t['carry']}; T = {a // 10 % 10} + {b // 10 % 10} + {u['carry']} "
        f"= {t['total']}; D2 = {t['digit']}.\n"
        f"C = {a // 100} + {b // 100} + {t['carry']} = {h}.\n"
        f"Digits = {h} {t['digit']} {u['digit']}; V = {a + b}.\n"
        f"R1 = {a} + {b} = {a + b}."
    )


def prompt(a, b, op, template):
    from llm_scratch.arithmetic_repair.data import prompt as old_prompt

    if template in TRAIN_FORMS[:4]:
        return old_prompt(a, b, op, template)
    word = "sum" if op == "+" else "difference"
    if template == "first_second":
        return f"Find the {word}: the first number is {a} and the second number is {b}."
    if template == "calculation":
        return (
            f"Calculate the result when {a} is {'increased' if op == '+' else 'decreased'} by {b}."
        )
    if template == "heldout_pair":
        return f"Please report the {word} for this ordered pair: ({a}, {b})."
    if template == "heldout_operands":
        return (
            f"Left operand: {a}; right operand: {b}; "
            f"operation: {'addition' if op == '+' else 'subtraction'}. What is the result?"
        )
    raise ValueError("Unknown balanced arithmetic wording")


def whole(a, b, op, partition, template, codec):
    allowed = (
        TRAIN_FORMS
        if partition == "train"
        else SELECTION_FORMS
        if partition == "selection"
        else GATE_FORMS
        if partition == "gate"
        else ("r1",)
    )
    if partition not in PARTS or template not in allowed:
        raise ValueError("Training/selection cannot contain held-out wording")
    r = make_row(
        a,
        b,
        op,
        regime_for(a, b, op),
        "train" if partition == "train" else "validation",
        "r1",
        codec,
    )
    trace = addition_trace(a, b) if op == "+" else digit_trace(a, b)
    text = prompt(a, b, op, template)
    r.update(
        question_id="balanced-" + config_digest([r["group"], a, b, op, template]),
        partition=partition,
        template=template,
        prompt=text,
        one_line_reasoning=r["reasoning"],
        digit_reasoning=trace,
        reasoning=trace,
        supervision="column",
    )
    r.update(encode_sft_example(codec, text, trace, r["final_answer"]))
    return r


def cell(a, b, incoming, op, template, codec):
    if op == "-":
        return atomic(a, b, incoming, template, codec) | {"operator": "-"}
    if op != "+" or template not in ("column", "numeric"):
        raise ValueError("Invalid balanced atomic cell")
    s = addition_step(a, b, incoming)
    text = (
        f"Column addition: top digit {a}, bottom digit {b}, incoming carry {incoming}. "
        "Give the result digit after carrying to the next column."
        if template == "column"
        else f"For one decimal column, add bottom = {b} and carry-in = {incoming} to top = {a}. "
        "Output the result digit (0-9)."
    )
    trace = (
        f"C = {s['carry']}. D = {a} + {b} + {incoming} = {s['total']}. Result digit = {s['digit']}."
    )
    return {
        "question_id": "add-cell-" + config_digest([a, b, incoming, template]),
        "group": "add-column-" + config_digest([a, b, incoming]),
        "task": "digit_cell",
        "split": "train",
        "partition": "train",
        "operator": "+",
        "left": a,
        "right": b,
        "incoming": incoming,
        "template": template,
        "prompt": text,
        "reasoning": trace,
        "final_answer": str(s["digit"]),
        **encode_sft_example(codec, text, trace, str(s["digit"])),
    }


def primitives(row):
    if row["task"] == "digit_cell":
        a, b, c = row["left"], row["right"], row["incoming"]
        if row["operator"] == "+":
            return {pair(a, b), pair(a + b, c)}
        from llm_scratch.digit_subtraction.data import column

        s = column(a, b, c)
        return {pair(s["augmented"], b), pair(s["augmented"] - b, c)}
    a, b = row["operands"]
    if row["operator"] == "-":
        return primitive_groups(a, b)
    u = addition_step(a % 10, b % 10, 0)
    t = addition_step(a // 10 % 10, b // 10 % 10, u["carry"])
    return {
        pair(a % 10, b % 10),
        pair(a % 10 + b % 10, 0),
        pair(a // 10 % 10, b // 10 % 10),
        pair(a // 10 % 10 + b // 10 % 10, u["carry"]),
        pair(a // 100, b // 100),
        pair(a // 100 + b // 100, t["carry"]),
    }


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def prepare(config, parent_root, history_root, tokenizer, output):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    fields = {
        "schema_version",
        "seed",
        "block_size",
        "parent_fingerprint",
        "history_fingerprint",
        "source_checkpoint_sha256",
        "tokenizer_fingerprint",
        "selection_facts",
        "gate_facts",
        "offset_per_cell",
    }
    if (
        set(cfg) != fields
        or cfg["schema_version"] != 1
        or type(cfg["seed"]) is not int
        or any(
            type(cfg[k]) is not int or cfg[k] < 2 or cfg[k] % 2
            for k in ("selection_facts", "gate_facts")
        )
        or type(cfg["offset_per_cell"]) is not int
        or cfg["offset_per_cell"] < 1
        or type(cfg["block_size"]) is not int
        or cfg["block_size"] < 128
    ):
        raise ValueError("Invalid balanced arithmetic protocol")
    codec = ByteBPETokenizer.load(tokenizer, expected_fingerprint=cfg["tokenizer_fingerprint"])
    parent = {k: ParentCorpus(parent_root, k, codec) for k in ("train", "selection", "gate")}
    history = HistoryCorpus(history_root, "offset_gate", codec)
    pm, hm = parent["train"].meta, history.meta
    if (
        pm["fingerprint"] != cfg["parent_fingerprint"]
        or hm["fingerprint"] != cfg["history_fingerprint"]
    ):
        raise ValueError("Parent/history manifest mismatch")
    train = []
    for row in parent["train"].examples:
        if row["template"] != "r1":
            continue
        a, b = row["operands"]
        for i, template in enumerate(TRAIN_FORMS):
            x, y = (b, a) if i % 2 else (a, b)
            train.append(whole(x, y, row["operator"], "train", template, codec))
    cells = [
        cell(a, b, c, op, t, codec)
        for op in ("+", "-")
        for a in range(10)
        for b in range(10)
        for c in (0, 1)
        for t in ("column", "numeric")
    ]
    cells.sort(key=lambda r: config_digest([cfg["seed"], r["question_id"]]))
    primitive = set().union(*(primitives(r) for r in train + cells))
    protected = set(pm["protected_groups"])
    if primitive & protected or {r["group"] for r in train} & protected:
        raise ValueError("Protected confidence group in whole/atomic training")
    blocked = (
        set(hm["excluded_top_level_groups"])
        | set(pm["prior_recovery_train_groups"])
        | {r["group"] for corpus in parent.values() for r in corpus.examples}
        | {r["group"] for r in history.examples}
        | primitive
    )
    parts = {"train": train, "selection": [], "gate": []}
    fresh_pool_sizes = {}
    for regime in REGIMES[::2]:
        left, right, _ = regime.split("-")
        aa, bb = BANDS[left], BANDS[right]
        pool = [
            (a, b)
            for a in range(aa[0], aa[1] + 1)
            for b in range(bb[0], bb[1] + 1)
            if a != b and (left != right or a < b) and pair(a, b) not in blocked
        ]
        pool.sort(key=lambda ab: config_digest([cfg["seed"], pair(*ab)]))
        fresh_pool_sizes[regime.removesuffix("-add")] = len(pool)
        n = cfg["selection_facts"] + cfg["gate_facts"]
        if len(pool) < n:
            raise ValueError(f"Insufficient fresh facts for {regime}: {len(pool)} < {n}")
        chosen = {
            "selection": pool[: cfg["selection_facts"]],
            "gate": pool[cfg["selection_facts"] : n],
        }
        for part, values in chosen.items():
            for i, (a, b) in enumerate(values):
                x, y = (a, b) if i % 2 else (b, a)
                for op in ("+", "-"):
                    for form in SELECTION_FORMS if part == "selection" else GATE_FORMS:
                        parts[part].append(whole(x, y, op, part, form, codec))
    occupied = blocked | {r["group"] for k in ("selection", "gate") for r in parts[k]}
    offsets = []
    for a, b in offset_bases(occupied, cfg["seed"], cfg["offset_per_cell"]):
        for view, (x, y) in zip(
            ("nn", "hh", "hn", "nh"),
            ((a, b), (a + 100, b + 100), (a + 100, b), (a, b + 100)),
            strict=True,
        ):
            for op in ("+", "-"):
                r = whole(x, y, op, "offset_gate", "r1", codec)
                r.update(probe_base_id=config_digest([a, b]), probe_view=view, probe_a=a, probe_b=b)
                offsets.append(r)
    parts["offset_gate"] = offsets
    slots = max(len(cells), math.ceil(len(train) / 3))
    virtual = train + [cells[i % len(cells)] for i in range(slots)]
    tokens = {
        op: sum(sum(v != -100 for v in r["labels"]) for r in virtual if r["operator"] == op)
        for op in ("+", "-")
    }
    shares = {op: n / sum(tokens.values()) for op, n in tokens.items()}
    if not all(0.4 <= v <= 0.6 for v in shares.values()):
        raise ValueError("Supervised token balance must stay within 40-60 percent per operator")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = {f"{k}.jsonl": v for k, v in parts.items()} | {"digit_cells.jsonl": cells}
    specs = {}
    for name, values in files.items():
        cap = max(len(r["input_ids"]) for r in values)
        if cap > cfg["block_size"]:
            raise ValueError(f"{name} exceeds block cap; no truncation")
        path = output / name
        path.write_text(
            "".join(canonical_json(r) + "\n" for r in values), encoding="utf-8", newline="\n"
        )
        specs[name] = {"sha256": file_sha256(path), "records": len(values), "max_tokens": cap}
    meta = {
        "schema_version": 1,
        "scope": "balanced-arithmetic-v1",
        "config": cfg,
        "vocab_size": len(codec),
        "block_size": cfg["block_size"],
        "tokenizer_fingerprint": codec.fingerprint,
        "splits": specs,
        "legacy_confidence_groups": sorted(protected),
        "fresh_excluded_groups": sorted(blocked),
        "train_forbidden_groups": hm["excluded_top_level_groups"],
        "operator_target_token_share": shares,
        "fresh_pool_available_groups": fresh_pool_sizes,
        "virtual_train_rows": len(virtual),
        "whole_groups": {k: len({r["group"] for r in v}) for k, v in parts.items()},
        "primitive_overlap_fresh_whole_groups": 0,
        "reserved_confidence_payloads_opened": False,
        "wording_scope": "first_second is deliberately promoted; only heldout_* remain unseen",
        "exposure_limit": (
            "Known indexed training/evaluation groups excluded; "
            "earlier language/intermediate exposure uncertified."
        ),
    }
    meta["fingerprint"] = config_digest(meta)
    write_json(output / "manifest.json", meta)
    print(
        canonical_json(
            {
                "event": "balanced_data_ready",
                "fingerprint": meta["fingerprint"],
                "files": specs,
                "operator_token_share": shares,
            }
        ),
        flush=True,
    )
    return output


class Corpus:
    def __init__(self, root, partition, codec, arm="balanced"):
        if arm != "balanced" or partition not in PARTS:
            raise ValueError("Expected balanced arm and valid partition")
        self.root, self.partition, self.arm, self.codec = Path(root), partition, arm, codec
        self.meta = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        m = self.meta
        if (
            m.get("scope") != "balanced-arithmetic-v1"
            or m.get("tokenizer_fingerprint") != codec.fingerprint
            or config_digest({k: v for k, v in m.items() if k != "fingerprint"})
            != m.get("fingerprint")
        ):
            raise ValueError("Balanced manifest/tokenizer mismatch")
        names = [f"{partition}.jsonl"] + (["digit_cells.jsonl"] if partition == "train" else [])
        loaded = {}
        for name in names:
            path = self.root / name
            if file_sha256(path) != m["splits"][name]["sha256"]:
                raise ValueError("Balanced payload checksum mismatch")
            values = read_rows(path)
            if len(values) != m["splits"][name]["records"]:
                raise ValueError("Balanced payload count mismatch")
            for r in values:
                if r["task"] == "digit_cell":
                    if name != "digit_cells.jsonl" or partition != "train":
                        raise ValueError("Atomic cells are training only")
                    expected = cell(
                        r["left"], r["right"], r["incoming"], r["operator"], r["template"], codec
                    )
                else:
                    expected = whole(*r["operands"], r["operator"], partition, r["template"], codec)
                    if partition == "offset_gate":
                        a, b = r["probe_a"], r["probe_b"]
                        views = {
                            "nn": (a, b),
                            "hh": (a + 100, b + 100),
                            "hn": (a + 100, b),
                            "nh": (a, b + 100),
                        }
                        if views[r["probe_view"]] != tuple(r["operands"]):
                            raise ValueError("Invalid balanced offset probe")
                        expected.update(
                            probe_a=a,
                            probe_b=b,
                            probe_view=r["probe_view"],
                            probe_base_id=config_digest([a, b]),
                        )
                    forbidden = (
                        m["train_forbidden_groups"]
                        if partition == "train"
                        else m["fresh_excluded_groups"]
                    )
                    if r["group"] in forbidden:
                        raise ValueError("Forbidden whole-problem group")
                if r != expected or len(r["input_ids"]) > m["block_size"]:
                    raise ValueError("Balanced arithmetic/wording/trace mismatch")
            loaded[name] = values
        whole_rows = loaded[names[0]]
        if partition == "train":
            cells = loaded["digit_cells.jsonl"]
            slots = max(len(cells), math.ceil(len(whole_rows) / 3))
            self.unique_examples = whole_rows + cells
            self.examples = whole_rows + [cells[i % len(cells)] for i in range(slots)]
        else:
            self.unique_examples = self.examples = whole_rows
        self.split = "train" if partition == "train" else "validation"
        self.repeat = 1
        self.stamps = {
            p: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in [self.root / n for n in names] + [self.root / "manifest.json"]
        }

    def assert_unchanged(self):
        if any((p.stat().st_size, p.stat().st_mtime_ns) != v for p, v in self.stamps.items()):
            raise RuntimeError("Balanced dataset changed during execution")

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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "parent-root", "history-root", "tokenizer", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    prepare(a.config, a.parent_root, a.history_root, a.tokenizer, a.output)
