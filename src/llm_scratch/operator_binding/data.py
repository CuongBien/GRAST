"""Paired role permutations on old training facts, with isolated fresh development facts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from llm_scratch.arithmetic_repair.data import BANDS, REGIMES, make_row, regime_for
from llm_scratch.balanced_arithmetic.data import Corpus as ParentCorpus
from llm_scratch.balanced_arithmetic.data import addition_trace, cell, primitives, read_rows
from llm_scratch.balanced_arithmetic.data import prompt as parent_prompt
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.digit_subtraction.data import digit_trace, offset_bases
from llm_scratch.easy_recovery.data import pair
from llm_scratch.reasoning.formatting import encode_sft_example
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.io import write_json

FACTORIAL = tuple(
    f"fields_{cue}_{position}_{order}"
    for cue in ("noun", "symbol", "word")
    for position in ("first", "last")
    for order in ("lr", "rl")
)
TRAIN_FORMS = ("r1", "symbolic", "first_second", "ordered_pair", *FACTORIAL)
SELECTION_FORMS = (
    "r1",
    "first_second",
    "fields_noun_last_lr",
    "fields_noun_last_rl",
    "fields_symbol_first_lr",
    "fields_word_first_rl",
)
HELDOUT_FORMS = ("heldout_roles_lr", "heldout_roles_rl")
GATE_FORMS = (*TRAIN_FORMS, *HELDOUT_FORMS)
PARTS = ("train", "selection", "gate", "offset_gate")
SCOPE = "operator-binding-v1"


def prompt(a, b, op, form):
    if op not in ("+", "-"):
        raise ValueError("Unknown binding operation")
    if form in ("r1", "symbolic", "first_second", "ordered_pair"):
        return parent_prompt(a, b, op, "heldout_pair" if form == "ordered_pair" else form)
    if form in HELDOUT_FORMS:
        fields = [f"the left-hand value is {a}", f"the right-hand value is {b}"]
        if form.endswith("_rl"):
            fields.reverse()
        noun = "addition" if op == "+" else "subtraction"
        return f"For {noun}, {' and '.join(fields)}. Apply it to left then right."
    if form not in FACTORIAL:
        raise ValueError("Unknown binding wording")
    _, cue, position, order = form.split("_")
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
    fields = [operation, *fields] if position == "first" else [*fields, operation]
    return "; ".join(fields) + ". What is the result?"


def interpretation(a, b, op):
    return f"Op = {op}; A = {a}; B = {b}."


def whole(a, b, op, partition, template, codec):
    forms = {
        "train": TRAIN_FORMS,
        "selection": SELECTION_FORMS,
        "gate": GATE_FORMS,
        "offset_gate": ("r1",),
    }
    if partition not in forms or template not in forms[partition]:
        raise ValueError("Partition cannot contain held-out or unknown wording")
    row = make_row(
        a,
        b,
        op,
        regime_for(a, b, op),
        "train" if partition == "train" else "validation",
        "r1",
        codec,
    )
    column = addition_trace(a, b) if op == "+" else digit_trace(a, b)
    text = prompt(a, b, op, template)
    reasoning = interpretation(a, b, op) + "\n" + column
    row.update(
        question_id="operator-binding-" + config_digest([a, b, op, template]),
        partition=partition,
        template=template,
        prompt=text,
        one_line_reasoning=row["reasoning"],
        digit_reasoning=column,
        reasoning=reasoning,
        supervision="interpretation_then_column",
    )
    row.update(encode_sft_example(codec, text, reasoning, row["final_answer"]))
    return row


def prepare(config, parent_root, tokenizer, output):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    keys = {
        "schema_version",
        "seed",
        "block_size",
        "parent_fingerprint",
        "source_checkpoint_sha256",
        "tokenizer_fingerprint",
        "selection_facts",
        "gate_facts",
        "offset_per_cell",
    }
    if (
        set(cfg) != keys
        or cfg["schema_version"] != 1
        or type(cfg["seed"]) is not int
        or type(cfg["block_size"]) is not int
        or cfg["block_size"] < 128
        or any(
            type(cfg[k]) is not int or cfg[k] < 2 or cfg[k] % 2
            for k in ("selection_facts", "gate_facts")
        )
        or type(cfg["offset_per_cell"]) is not int
        or cfg["offset_per_cell"] < 1
    ):
        raise ValueError("Invalid operator-binding data protocol")
    codec = ByteBPETokenizer.load(tokenizer, expected_fingerprint=cfg["tokenizer_fingerprint"])
    parent = {k: ParentCorpus(parent_root, k, codec) for k in PARTS}
    pm = parent["train"].meta
    if pm["fingerprint"] != cfg["parent_fingerprint"]:
        raise ValueError("Parent manifest mismatch")
    train = []
    training_pairs = set()
    for r in parent["train"].unique_examples:
        if r["task"] != "single" or r["template"] != "r1":
            continue
        a, b = r["operands"]
        training_pairs.add(tuple(sorted((a, b))))
    for a, b in sorted(training_pairs):
        for x, y in dict.fromkeys(((a, b), (b, a))):
            for op in ("+", "-"):
                for form in TRAIN_FORMS:
                    train.append(whole(x, y, op, "train", form, codec))
    cells = [
        cell(a, b, c, op, t, codec)
        for op in ("+", "-")
        for a in range(10)
        for b in range(10)
        for c in (0, 1)
        for t in ("column", "numeric")
    ]
    cells.sort(key=lambda r: config_digest([cfg["seed"], r["question_id"]]))
    primitive = set().union(*(primitives(r) for r in [*train, *cells]))
    protected = set(pm["legacy_confidence_groups"])
    if primitive & protected or {r["group"] for r in train} & set(pm["train_forbidden_groups"]):
        raise ValueError("Protected or forbidden training fact")
    blocked = (
        set(pm["fresh_excluded_groups"])
        | primitive
        | {r["group"] for c in parent.values() for r in c.unique_examples}
    )
    parts = {"train": train, "selection": [], "gate": [], "offset_gate": []}
    pool_sizes = {}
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
        pool_sizes[regime.removesuffix("-add")] = len(pool)
        count = cfg["selection_facts"] + cfg["gate_facts"]
        if len(pool) < count:
            raise ValueError(f"Insufficient fresh groups in {regime}: {len(pool)} < {count}")
        for part, values, forms in (
            ("selection", pool[: cfg["selection_facts"]], SELECTION_FORMS),
            ("gate", pool[cfg["selection_facts"] : count], GATE_FORMS),
        ):
            for i, (a, b) in enumerate(values):
                x, y = (a, b) if i % 2 else (b, a)
                for op in ("+", "-"):
                    for form in forms:
                        parts[part].append(whole(x, y, op, part, form, codec))
    occupied = blocked | {r["group"] for p in ("selection", "gate") for r in parts[p]}
    for a, b in offset_bases(occupied, cfg["seed"], cfg["offset_per_cell"]):
        for view, (x, y) in zip(
            ("nn", "hh", "hn", "nh"),
            ((a, b), (a + 100, b + 100), (a + 100, b), (a, b + 100)),
            strict=True,
        ):
            for op in ("+", "-"):
                r = whole(x, y, op, "offset_gate", "r1", codec)
                r.update(probe_base_id=config_digest([a, b]), probe_view=view, probe_a=a, probe_b=b)
                parts["offset_gate"].append(r)
    slots = max(len(cells), math.ceil(len(train) / 3))
    virtual = [*train, *(cells[i % len(cells)] for i in range(slots))]
    tokens = {
        op: sum(sum(v != -100 for v in r["labels"]) for r in virtual if r["operator"] == op)
        for op in ("+", "-")
    }
    shares = {op: n / sum(tokens.values()) for op, n in tokens.items()}
    if not all(0.4 <= v <= 0.6 for v in shares.values()):
        raise ValueError("Operator target token share outside 40-60 percent")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    specs = {}
    for name, values in (
        {f"{k}.jsonl": v for k, v in parts.items()} | {"digit_cells.jsonl": cells}
    ).items():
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
        "scope": SCOPE,
        "config": cfg,
        "vocab_size": len(codec),
        "block_size": cfg["block_size"],
        "tokenizer_fingerprint": codec.fingerprint,
        "splits": specs,
        "legacy_confidence_groups": sorted(protected),
        "fresh_excluded_groups": sorted(blocked),
        "train_forbidden_groups": pm["train_forbidden_groups"],
        "train_allowed_groups": sorted({r["group"] for r in train}),
        "operator_target_token_share": shares,
        "fresh_pool_available_groups": pool_sizes,
        "virtual_train_rows": len(virtual),
        "whole_groups": {k: len({r["group"] for r in v}) for k, v in parts.items()},
        "reserved_confidence_payloads_opened": False,
        "wording_scope": (
            "All observed diagnostic forms promoted; heldout_roles_* never trained/selected"
        ),
        "exposure_limit": (
            "Known indexed facts excluded; earlier language/intermediate exposure uncertified."
        ),
    }
    meta["fingerprint"] = config_digest(meta)
    write_json(output / "manifest.json", meta)
    print(
        canonical_json(
            {
                "event": "binding_data_ready",
                "fingerprint": meta["fingerprint"],
                "files": specs,
                "operator_token_share": shares,
            }
        ),
        flush=True,
    )
    return output


class Corpus(ParentCorpus):
    def __init__(self, root, partition, codec, arm="binding"):
        if arm != "binding" or partition not in PARTS:
            raise ValueError("Expected binding arm and valid partition")
        self.root, self.partition, self.arm, self.codec = Path(root), partition, arm, codec
        self.meta = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        m = self.meta
        if (
            m.get("scope") != SCOPE
            or m.get("tokenizer_fingerprint") != codec.fingerprint
            or config_digest({k: v for k, v in m.items() if k != "fingerprint"})
            != m.get("fingerprint")
        ):
            raise ValueError("Binding manifest/tokenizer mismatch")
        names = [f"{partition}.jsonl"] + (["digit_cells.jsonl"] if partition == "train" else [])
        loaded = {}
        for name in names:
            path = self.root / name
            if file_sha256(path) != m["splits"][name]["sha256"]:
                raise ValueError("Binding payload checksum mismatch")
            rows = read_rows(path)
            if len(rows) != m["splits"][name]["records"]:
                raise ValueError("Binding payload count mismatch")
            for r in rows:
                if r["task"] == "digit_cell":
                    if name != "digit_cells.jsonl" or partition != "train":
                        raise ValueError("Atomic rows are training only")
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
                            raise ValueError("Invalid offset view")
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
                    if r["group"] in forbidden or (
                        partition == "train" and r["group"] not in m["train_allowed_groups"]
                    ):
                        raise ValueError("Forbidden whole fact group")
                if r != expected or len(r["input_ids"]) > m["block_size"]:
                    raise ValueError("Binding wording/arithmetic/trace mismatch")
            loaded[name] = rows
        whole_rows = loaded[names[0]]
        cells = loaded.get("digit_cells.jsonl", [])
        self.unique_examples = whole_rows + cells
        self.examples = whole_rows + (
            [cells[i % len(cells)] for i in range(max(len(cells), math.ceil(len(whole_rows) / 3)))]
            if cells
            else []
        )
        self.split, self.repeat = ("train" if partition == "train" else "validation"), 1
        self.stamps = {
            p: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in [self.root / n for n in names] + [self.root / "manifest.json"]
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "parent-root", "tokenizer", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    prepare(a.config, a.parent_root, a.tokenizer, a.output)
