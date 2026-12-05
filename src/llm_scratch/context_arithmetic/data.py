"""Keep allowed training facts and reuse named development cohorts without fresh claims."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from llm_scratch.balanced_arithmetic.data import Corpus as BaseCorpus
from llm_scratch.balanced_arithmetic.data import cell, primitives, read_rows
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.digit_subtraction.data import steps
from llm_scratch.easy_recovery.data import pair
from llm_scratch.operator_binding.data import FACTORIAL, interpretation
from llm_scratch.operator_binding.data import Corpus as ParentCorpus
from llm_scratch.operator_binding.data import prompt as old_prompt
from llm_scratch.operator_binding.data import whole as old_whole
from llm_scratch.reasoning.formatting import encode_sft_example
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.io import write_json

SCOPE = "context-arithmetic-v1"
PARTS = ("train", "selection", "gate", "offset_gate")
RETENTION = ("r1", "symbolic", "first_second", "ordered_pair")
LOWER = tuple("lower_" + form for form in FACTORIAL)
HAND = tuple(
    f"hand_{case}_{position}_{order}"
    for case in ("upper", "lower")
    for position in ("first", "last")
    for order in ("lr", "rl")
)
SENTENCES = tuple(
    f"sentence_{label}_{case}_{order}"
    for label in ("hand", "operand")
    for case in ("upper", "lower")
    for order in ("lr", "rl")
)
TRAIN_FORMS = (*RETENTION, *FACTORIAL, *LOWER, *HAND, *SENTENCES)
SELECTION_FORMS = (
    "r1",
    "symbolic",
    "fields_noun_first_lr",
    "fields_noun_first_rl",
    "lower_fields_noun_first_lr",
    "lower_fields_noun_first_rl",
    "sentence_hand_lower_lr",
    "sentence_hand_lower_rl",
)
GATE_FORMS = (
    *SELECTION_FORMS,
    "hand_lower_first_lr",
    "hand_lower_first_rl",
    "sentence_operand_lower_lr",
    "sentence_operand_lower_rl",
)
FEATURES = (
    "magnitude_unit_conflict",
    "incoming_tens_borrow",
    "new_tens_borrow",
    "units_carry_without_tens",
    "mixed_width_hundreds",
)


def digits(value):
    return value // 100, value // 10 % 10, value % 10


def bridge_body(a, b, op):
    if any(type(v) is not int or not 1 <= v <= 199 for v in (a, b)) or op not in ("+", "-"):
        raise ValueError("Context arithmetic requires operands 1..199 and + or -")
    ah, at, au = digits(a)
    bh, bt, bu = digits(b)
    lines = [f"A digits = {ah} {at} {au}; B digits = {bh} {bt} {bu}."]
    if op == "+":
        u = au + bu
        c1 = u // 10
        t = at + bt + c1
        c2 = t // 10
        h = ah + bh + c2
        lines += [
            f"S = +; H = {a}; L = {b}.",
            f"U = {au} + {bu} + 0 = {u}; C1 = {c1}; D1 = {u % 10}.",
            f"T = {at} + {bt} + {c1} = {t}; C2 = {c2}; D2 = {t % 10}.",
            f"C = {ah} + {bh} + {c2} = {h}.",
            f"Digits = {h} {t % 10} {u % 10}; V = {a + b}.",
        ]
    else:
        s = steps(a, b)
        high, low = s["high"], s["low"]
        hh, ht, hu = digits(high)
        lh, lt, lu = digits(low)
        raw_u = hu - lu
        b1 = int(raw_u < 0)
        u = raw_u + 10 * b1
        raw_t = ht - lt - b1
        b2 = int(raw_t < 0)
        t = raw_t + 10 * b2
        h = hh - lh - b2
        assert (h * 100 + t * 10 + u) == abs(a - b)
        relation = "<" if a < b else ">" if a > b else "="
        lines += [
            f"Order = A {relation} B.",
            f"S = {'-' if a < b else '+'}; H = {high}; L = {low}.",
            f"H digits = {hh} {ht} {hu}; L digits = {lh} {lt} {lu}.",
            f"U0 = {hu} - {lu} - 0 = {raw_u}; B1 = {b1}; U = {raw_u} + {10 * b1} = {u}.",
            f"T0 = {ht} - {lt} - {b1} = {raw_t}; B2 = {b2}; T = {raw_t} + {10 * b2} = {t}.",
            f"C = {hh} - {lh} - {b2} = {h}.",
            f"Digits = {h} {t} {u}; V = {abs(a - b)}.",
        ]
    lines.append(f"R1 = {a} {op} {b} = {a + b if op == '+' else a - b}.")
    return "\n".join(lines)


def prompt(a, b, op, form):
    if form in (*RETENTION, *FACTORIAL):
        return old_prompt(a, b, op, form)
    if form in LOWER:
        return old_prompt(a, b, op, form.removeprefix("lower_")).replace(
            "Left operand", "left operand"
        )
    if form not in (*HAND, *SENTENCES):
        raise ValueError("Unknown contextual wording")
    if form in HAND:
        _, case, position, order = form.split("_")
        label = "hand"
        family = "fields"
    else:
        _, label, case, order = form.split("_")
        position = "first"
        family = "sentence"
    labels = (
        ["left-hand value", "right-hand value"]
        if label == "hand"
        else ["left operand", "right operand"]
    )
    if case == "upper":
        labels[0] = labels[0][0].upper() + labels[0][1:]
    fields = list(zip(labels, (a, b), strict=True))
    if order == "rl":
        fields.reverse()
    noun = "addition" if op == "+" else "subtraction"
    if family == "sentence":
        return (
            f"For {noun}, "
            + " and ".join(f"the {k} is {v}" for k, v in fields)
            + ". Apply it to left then right."
        )
    parts = [f"{k}: {v}" for k, v in fields]
    parts = (
        [f"operation: {noun}", *parts] if position == "first" else [*parts, f"operation: {noun}"]
    )
    return "; ".join(parts) + ". What is the result?"


def forms_for_pair(a, b, seed):
    group = pair(a, b)
    cue, pos = [(c, p) for c in ("noun", "word", "symbol") for p in ("first", "last")][
        int(config_digest([seed, group, "field"])[:8], 16) % 6
    ]
    position, case = [(p, c) for p in ("first", "last") for c in ("upper", "lower")][
        int(config_digest([seed, group, "hand"])[:8], 16) % 4
    ]
    label, sentence_case = [
        (label_name, c) for label_name in ("operand", "hand") for c in ("upper", "lower")
    ][int(config_digest([seed, group, "sentence"])[:8], 16) % 4]
    return (
        *RETENTION,
        *(f"fields_{cue}_{pos}_{o}" for o in ("lr", "rl")),
        *(f"lower_fields_{cue}_{pos}_{o}" for o in ("lr", "rl")),
        *(f"hand_{case}_{position}_{o}" for o in ("lr", "rl")),
        *(f"sentence_{label}_{sentence_case}_{o}" for o in ("lr", "rl")),
    )


def features(a, b, op):
    if op == "-":
        s = steps(a, b)
        h, low = s["high"], s["low"]
        return [
            k
            for k, flag in zip(
                FEATURES[:3],
                (
                    h // 10 > low // 10 and h % 10 < low % 10,
                    s["units"]["borrow"] == 1 and h // 10 % 10 == low // 10 % 10,
                    s["units"]["borrow"] == 0 and s["tens"]["borrow"] == 1,
                ),
                strict=True,
            )
            if flag
        ]
    c1 = (a % 10 + b % 10) // 10
    c2 = (a // 10 % 10 + b // 10 % 10 + c1) // 10
    return [
        k
        for k, flag in zip(
            FEATURES[3:], (c1 == 1 and c2 == 0, (a >= 100) != (b >= 100)), strict=True
        )
        if flag
    ]


def whole(a, b, op, partition, form, codec):
    allowed = {
        "train": TRAIN_FORMS,
        "selection": SELECTION_FORMS,
        "gate": GATE_FORMS,
        "offset_gate": ("r1",),
    }
    if partition not in allowed or form not in allowed[partition]:
        raise ValueError("Invalid context partition/form")
    r = old_whole(a, b, op, "train" if partition == "train" else "gate", "r1", codec)
    body = bridge_body(a, b, op)
    text = prompt(a, b, op, form)
    reasoning = interpretation(a, b, op) + "\n" + body
    r.update(
        question_id="context-" + config_digest([a, b, op, form]),
        partition=partition,
        template=form,
        prompt=text,
        bridge_body=body,
        reasoning=reasoning,
        supervision="decimal_context",
        curriculum_features=features(a, b, op),
    )
    r.update(encode_sft_example(codec, text, reasoning, r["final_answer"]))
    return r


def trace_primitives(r):
    result = primitives(r)
    if r["task"] == "single" and r["operator"] == "-":
        s = steps(*r["operands"])
        for v in (s["units"], s["tens"]):
            raw = v["left"] - v["right"] - v["incoming"]
            result |= {
                pair(v["left"], v["right"]),
                pair(v["left"] - v["right"], v["incoming"]),
                pair(raw, 10 * v["borrow"]),
            }
    return result


def virtual_rows(whole_rows, cells, seed, feature_names=FEATURES):
    examples = list(whole_rows)
    kinds = ["whole"] * len(examples)
    pools = {
        k: sorted(
            [i for i, r in enumerate(whole_rows) if k in r["curriculum_features"]],
            key=lambda i: config_digest([seed, k, whole_rows[i]["question_id"]]),
        )
        for k in feature_names
    }
    if any(not v for v in pools.values()):
        raise ValueError("Missing contextual stress category")
    stress = math.ceil(len(whole_rows) / 3)
    for i in range(stress):
        category = feature_names[i % len(feature_names)]
        pool = pools[category]
        examples.append(whole_rows[pool[(i // len(feature_names)) % len(pool)]])
        kinds.append("stress")
    atomic = max(len(cells), math.ceil(len(whole_rows) / 9))
    examples += [cells[i % len(cells)] for i in range(atomic)]
    kinds += ["atomic"] * atomic
    tokens = {
        op: sum(sum(v != -100 for v in r["labels"]) for r in examples if r["operator"] == op)
        for op in ("+", "-")
    }
    target = max(tokens.values())
    under = min(tokens, key=tokens.get)
    pool = sorted(
        [r for r in whole_rows if r["operator"] == under],
        key=lambda r: config_digest([seed, "balance", r["question_id"]]),
    )
    i = 0
    while tokens[under] < target:
        r = pool[i % len(pool)]
        i += 1
        examples.append(r)
        kinds.append("balance")
        tokens[under] += sum(v != -100 for v in r["labels"])
    shares = {k: v / sum(tokens.values()) for k, v in tokens.items()}
    info = {
        "virtual_rows": len(examples),
        "slot_counts": dict(Counter(kinds)),
        "operator_target_tokens": tokens,
        "operator_target_token_share": shares,
        "stress_unique_groups": {
            k: len({whole_rows[i]["group"] for i in v}) for k, v in pools.items()
        },
        "stress_slots_per_feature": dict(
            Counter(feature_names[i % len(feature_names)] for i in range(stress))
        ),
    }
    return examples, kinds, info


def prepare(config, parent_root, base_root, tokenizer, output):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    expected = {
        "schema_version",
        "seed",
        "block_size",
        "parent_fingerprint",
        "base_fingerprint",
        "source_checkpoint_sha256",
        "tokenizer_fingerprint",
        "stress_features",
    }
    if (
        set(cfg) != expected
        or cfg["schema_version"] != 1
        or type(cfg["seed"]) is not int
        or type(cfg["block_size"]) is not int
        or cfg["block_size"] < 256
        or not isinstance(cfg["stress_features"], list)
        or not cfg["stress_features"]
        or len(set(cfg["stress_features"])) != len(cfg["stress_features"])
        or set(cfg["stress_features"]) - set(FEATURES)
    ):
        raise ValueError("Invalid context recipe")
    codec = ByteBPETokenizer.load(tokenizer, expected_fingerprint=cfg["tokenizer_fingerprint"])
    parent = {p: ParentCorpus(parent_root, p, codec) for p in PARTS if p != "train"}
    base = BaseCorpus(base_root, "train", codec)
    pm = parent["gate"].meta
    if (
        pm["fingerprint"] != cfg["parent_fingerprint"]
        or base.meta["fingerprint"] != cfg["base_fingerprint"]
    ):
        raise ValueError("Parent/base manifest mismatch")
    pairs = sorted(
        {
            tuple(sorted(r["operands"]))
            for r in base.unique_examples
            if r["task"] == "single" and r["template"] == "r1"
        }
    )
    if {pair(*ab) for ab in pairs} != set(pm["train_allowed_groups"]):
        raise ValueError("Training group union differs from parent")
    train = [
        whole(a, b, op, "train", f, codec)
        for x, y in pairs
        for a, b in dict.fromkeys(((x, y), (y, x)))
        for op in ("+", "-")
        for f in forms_for_pair(x, y, cfg["seed"])
    ]
    parts = {"train": train}
    for part in ("selection", "gate", "offset_gate"):
        values = []
        for r in parent[part].examples:
            if r["template"] != "r1":
                continue
            forms = (
                SELECTION_FORMS
                if part == "selection"
                else GATE_FORMS
                if part == "gate"
                else ("r1",)
            )
            for form in forms:
                row = whole(*r["operands"], r["operator"], part, form, codec)
                if part == "offset_gate":
                    row.update(
                        {k: r[k] for k in ("probe_base_id", "probe_view", "probe_a", "probe_b")}
                    )
                values.append(row)
        parts[part] = values
    cells = [
        cell(a, b, c, op, f, codec)
        for op in ("+", "-")
        for a in range(10)
        for b in range(10)
        for c in (0, 1)
        for f in ("column", "numeric")
    ]
    cells.sort(key=lambda r: config_digest([cfg["seed"], r["question_id"]]))
    protected = set(pm["legacy_confidence_groups"])
    primitive = set().union(*(trace_primitives(r) for r in [*train, *cells]))
    eval_groups = {r["group"] for p in parent.values() for r in p.examples}
    train_groups = {r["group"] for r in train}
    if primitive & protected or train_groups & (eval_groups | protected) or primitive & eval_groups:
        raise ValueError("Training primitive/whole overlap with protected or development group")
    virtual, kinds, info = virtual_rows(train, cells, cfg["seed"], cfg["stress_features"])
    assert all(0.4 <= v <= 0.6 for v in info["operator_target_token_share"].values())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    specs = {}
    for name, values in (
        {p + ".jsonl": v for p, v in parts.items()} | {"digit_cells.jsonl": cells}
    ).items():
        cap = max(len(r["input_ids"]) for r in values)
        if cap > cfg["block_size"]:
            raise ValueError(f"{name} exceeds cap ({cap}); no truncation")
        path = output / name
        path.write_text(
            "".join(canonical_json(r) + "\n" for r in values), encoding="utf-8", newline="\n"
        )
        specs[name] = {"records": len(values), "sha256": file_sha256(path), "max_tokens": cap}
    meta = {
        "schema_version": 1,
        "scope": SCOPE,
        "config": cfg,
        "block_size": cfg["block_size"],
        "vocab_size": len(codec),
        "tokenizer_fingerprint": codec.fingerprint,
        "splits": specs,
        "curriculum": info,
        "train_allowed_groups": sorted(train_groups),
        "train_forbidden_groups": sorted(
            set(pm["train_forbidden_groups"]) | eval_groups | protected
        ),
        "evaluation_forbidden_groups": sorted(train_groups | primitive | protected),
        "legacy_confidence_groups": sorted(protected),
        "whole_groups": {p: len({r["group"] for r in v}) for p, v in parts.items()},
        "evaluation_scope": (
            "Reused observed development groups; no new heldout or fresh-fact claim"
        ),
        "all_gate_forms_promoted_to_training": True,
        "reserved_confidence_payloads_opened": False,
    }
    meta["fingerprint"] = config_digest(meta)
    write_json(output / "manifest.json", meta)
    print(
        canonical_json(
            {
                "event": "context_data_ready",
                "fingerprint": meta["fingerprint"],
                "splits": specs,
                "curriculum": info,
            }
        ),
        flush=True,
    )
    return output


class Corpus(BaseCorpus):
    def __init__(self, root, partition, codec, arm="context"):
        if arm != "context" or partition not in PARTS:
            raise ValueError("Expected context arm and valid partition")
        self.root, self.partition, self.arm, self.codec = Path(root), partition, arm, codec
        self.meta = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        m = self.meta
        if (
            m.get("scope") != SCOPE
            or m.get("tokenizer_fingerprint") != codec.fingerprint
            or config_digest({k: v for k, v in m.items() if k != "fingerprint"})
            != m.get("fingerprint")
        ):
            raise ValueError("Context manifest/tokenizer mismatch")
        names = [partition + ".jsonl"] + (["digit_cells.jsonl"] if partition == "train" else [])
        loaded = {}
        for name in names:
            path = self.root / name
            if file_sha256(path) != m["splits"][name]["sha256"]:
                raise ValueError("Context payload checksum mismatch")
            values = read_rows(path)
            if len(values) != m["splits"][name]["records"]:
                raise ValueError("Context payload count mismatch")
            for r in values:
                if r["task"] == "digit_cell":
                    if name != "digit_cells.jsonl" or partition != "train":
                        raise ValueError("Atomic training only")
                    expected = cell(
                        r["left"], r["right"], r["incoming"], r["operator"], r["template"], codec
                    )
                else:
                    expected = whole(*r["operands"], r["operator"], partition, r["template"], codec)
                    if partition == "train" and (
                        r["group"] not in m["train_allowed_groups"]
                        or r["group"] in m["train_forbidden_groups"]
                    ):
                        raise ValueError("Forbidden training group")
                    if partition != "train" and r["group"] in m["evaluation_forbidden_groups"]:
                        raise ValueError("Forbidden evaluation group")
                    if partition == "offset_gate":
                        a, b = r["probe_a"], r["probe_b"]
                        views = {
                            "nn": (a, b),
                            "hh": (a + 100, b + 100),
                            "hn": (a + 100, b),
                            "nh": (a, b + 100),
                        }
                        if tuple(r["operands"]) != views[r["probe_view"]] or r[
                            "probe_base_id"
                        ] != config_digest([a, b]):
                            raise ValueError("Invalid context offset")
                        expected.update(
                            {k: r[k] for k in ("probe_a", "probe_b", "probe_base_id", "probe_view")}
                        )
                if r != expected or len(r["input_ids"]) > m["block_size"]:
                    raise ValueError("Context arithmetic/wording mismatch")
            loaded[name] = values
        self.unique_examples = loaded[names[0]] + loaded.get("digit_cells.jsonl", [])
        if partition == "train":
            self.examples, self.slot_kinds, info = virtual_rows(
                loaded[names[0]],
                loaded["digit_cells.jsonl"],
                m["config"]["seed"],
                m["config"]["stress_features"],
            )
            if info != m["curriculum"]:
                raise ValueError("Curriculum schedule mismatch")
        else:
            self.examples = loaded[names[0]]
            self.slot_kinds = ["evaluation"] * len(self.examples)
        self.split, self.repeat = ("train" if partition == "train" else "validation"), 1
        self.stamps = {
            p: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in [self.root / n for n in names] + [self.root / "manifest.json"]
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "parent-root", "base-root", "tokenizer", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    prepare(a.config, a.parent_root, a.base_root, a.tokenizer, a.output)
