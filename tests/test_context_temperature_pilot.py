"""Metadata selection, homogeneous shard merging, repeat proofs and paired comparisons."""

import copy
import importlib.util
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.inference.config import GenerationConfig
from llm_scratch.research.capability_acceptance import make_fixture
from llm_scratch.research.sample_bank import build_bank
from llm_scratch.research.sample_bank_acceptance import questions
from llm_scratch.utils.seed import seed_everything

SPEC = importlib.util.spec_from_file_location(
    "temperature_build",
    Path(__file__).resolve().parents[1] / "scripts/build_context_temperature_pilot.py",
)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)
worker = builder.worker


def metadata():
    return [
        {
            "question_id": f"{band}-{a}-{b}-{op}-{form}",
            "operands": [a + 10 * band, b + 10 * band],
            "operator": op,
            "template": form,
            "regime": f"band{band}-{'add' if op == '+' else 'sub'}",
        }
        for band in range(6)
        for a, b in ((2, 3), (3, 2), (4, 5), (5, 4))
        for op in ("+", "-")
        for form in ("r1", *[f"form{i}" for i in range(11)])
    ]


def test_selection_uses_all_pairs_preserves_first_half_and_is_outcome_blind():
    source = metadata()
    chosen = builder.choose_core(source, 42)
    changed = copy.deepcopy(source)
    for i, r in enumerate(changed):
        r.update(correct=i % 2, final_answer=str(i), reasoning="secret")
    assert [r["question_id"] for r in chosen] == [
        r["question_id"] for r in builder.choose_core(changed[::-1], 42)
    ]
    assert len(chosen) == len({r["question_id"] for r in chosen}) == 48
    assert len({tuple(r["operands"]) for r in chosen}) == 24
    for op in ("+", "-"):
        values = [r for r in chosen if r["operator"] == op]
        assert set(Counter(r["template"] for r in values).values()) == {2}
        assert sum(r["operands"][0] < r["operands"][1] for r in values) == 12
    assert set(Counter(r["regime"] for r in chosen).values()) == {4}
    with pytest.raises(ValueError):
        builder.choose_core(source[:-1], 42)


@pytest.mark.parametrize(
    "a,b,op,steps,gap",
    [
        (46, 42, "-", 0, "0-9"),
        (35, 143, "-", 1, "100+"),
        (184, 180, "-", 0, "0-9"),
        (99, 1, "+", 2, "10-99"),
    ],
)
def test_difficulty_features_are_question_derived(a, b, op, steps, gap):
    x = builder.features(dict(operands=[a, b], operator=op))
    assert x["carry_or_borrow_count"] == steps and x["gap_bin"] == gap
    assert x["direction"] == ("ascending" if a < b else "descending")


@pytest.fixture(scope="module")
def banks(tmp_path_factory):
    root = tmp_path_factory.mktemp("temperature-shards")
    _, _, tokenizer, paths = make_fixture(root, Path("configs/evaluation/wp07_capability.toml"))
    codec = ByteBPETokenizer.load(tokenizer)
    cp = dict(id="tiny", kind="engine", path=str(paths[0]), sha256=file_sha256(paths[0]))
    generation = GenerationConfig(
        max_new_tokens=8, do_sample=True, top_k=20, temperature=0.4, eos_token_id=2
    )
    seed_everything(42, deterministic=True, num_threads=1)
    kw = dict(
        generation=generation,
        trial_seeds=[42, 43],
        candidates_per_question=2,
        batch_size=2,
        log=lambda *a, **k: None,
    )
    qs = questions()
    shards = [build_bank(root / f"shard{i}", [q], codec, [cp], **kw) for i, q in enumerate(qs)]
    full = build_bank(root / "full", qs, codec, [cp], **kw)
    repeat = build_bank(root / "repeat", qs[:1], codec, [cp], **kw)
    other = build_bank(
        root / "other",
        qs[:1],
        codec,
        [cp],
        **(kw | {"generation": GenerationConfig(**(generation.to_dict() | {"temperature": 1.2}))}),
    )
    return shards, full, repeat, other, codec, cp, generation


def test_merge_matches_continuous_generation_exactly_and_has_no_gold(banks, tmp_path):
    shards, full, repeat, _, codec, cp, generation = banks
    merged = worker.merge_banks(shards, tmp_path / "merged")
    assert merged.fingerprint == full.fingerprint
    assert merged.observations() == full.observations()
    assert worker.prove_repeat(shards[0], repeat, merged)["tokens_and_logprobs_exact"]
    worker.validate_bank(
        merged,
        questions(),
        cp,
        codec,
        generation,
        [42, 43],
        dict(candidates=2, batch_size=2),
        "float32",
    )
    with pytest.raises(ValueError, match="contract"):
        worker.validate_bank(
            merged,
            questions(),
            cp,
            codec,
            generation,
            [43, 42],
            dict(candidates=2, batch_size=2),
            "float32",
        )
    assert "reference" not in (merged.root / "manifest.json").read_text()


def test_merge_rejects_duplicate_questions_and_mixed_temperature(banks, tmp_path):
    shards, _, _, other, *_ = banks
    with pytest.raises(ValueError, match="Duplicate"):
        worker.merge_banks([shards[0], shards[0]], tmp_path / "duplicate")
    with pytest.raises(ValueError, match="contracts"):
        worker.merge_banks([shards[1], other], tmp_path / "different")


def test_incomplete_outputs_are_retained_only_inside_explicit_root(tmp_path):
    root = tmp_path / "run"
    path = root / "arm" / "bank"
    path.mkdir(parents=True)
    (path / "candidates.jsonl").write_text("partial")
    worker.retain_incomplete(path, root, lambda *a, **k: None)
    assert not path.exists()
    assert next((root / "incomplete").rglob("candidates.jsonl")).read_text() == "partial"
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="outside"):
        worker.retain_incomplete(outside, root, lambda *a, **k: None)
    assert outside.exists()


def test_paired_temperature_comparison_counts_gains_losses_and_cost():
    ds = [
        dict(
            question_id=f"q{i}",
            temperature=t,
            seed=42,
            k=16,
            panel="metadata_core",
            primary_correct=bool(v),
            tokens=100 + int(t * 10),
        )
        for t, values in ((0.8, [1, 0, 1, 0]), (1.2, [1, 1, 0, 0]))
        for i, v in enumerate(values)
    ]

    assert worker.paired_comparisons(ds) == [
        dict(
            temperature=1.2,
            seed=42,
            k=16,
            panel="metadata_core",
            questions=4,
            newly_correct=1,
            regressed=1,
            both_correct=1,
            both_wrong=1,
            token_delta=16,
        )
    ]


def test_merge_rejects_a_previously_opened_shard_after_payload_corruption(banks, tmp_path):
    shards, *_ = banks
    path = Path(shutil.copytree(shards[0].root, tmp_path / "copy"))
    bank = worker.SampleBank(path)
    with (path / "candidates.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(RuntimeError, match="changed"):
        worker.merge_banks([bank], tmp_path / "merge")


def test_export_rejects_unexpected_weights_and_stays_outside_result_root(tmp_path):
    root = tmp_path / "result"
    root.mkdir()
    worker.write_json(root / "report.json", {"arms": [{"temperature": 0.4}]})
    (root / "greedy.jsonl").write_text('{"generated_ids":[2]}\n')
    (root / "tradeoff.csv").write_text("temperature,k\n0.4,1\n")
    with pytest.raises(ValueError, match="external"):
        worker.export(root, root / "bad.zip")
    archive = tmp_path / "result.zip"
    worker.export(root, archive)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {"report.json", "greedy.jsonl", "tradeoff.csv"}
    (root / "source_model.pt").write_bytes(b"private weights")
    with pytest.raises(ValueError, match="Unexpected"):
        worker.export(root, archive)


def test_frozen_budget_covers_bank_greedy_and_repeats():
    c = worker.read(builder.DEFAULT)
    n = sum(c["questions"][k] for k in ("core", "regressions"))
    draws = n * len(c["temperatures"]) * len(c["trial_seeds"]) * c["full"]["candidates"]
    repeats = 2 * len(c["temperatures"]) * len(c["trial_seeds"]) * c["full"]["batch_size"]
    assert draws == c["budget"]["full_candidates"] == 4992
    assert draws + n + repeats == c["budget"]["full_completions"] == 5140
    assert (draws + n + repeats) * c["generation"]["max_new_tokens"] == 1973760


@pytest.mark.parametrize("platform", ["colab", "kaggle"])
def test_notebook_cells_compile_clear_outputs_and_stream_worker_logs(platform):
    spec = importlib.util.spec_from_file_location(
        "temperature_notebooks", builder.ROOT / "scripts/build_context_temperature_notebooks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nb = module.build(
        platform, dict(kit_filename="kit.zip", kit_sha256="0" * 64, manifest_sha256="1" * 64)
    )
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 7 and len({c["id"] for c in nb["cells"]}) == 8
    for c in code:
        compile(c["source"], c["id"], "exec")
        assert not c["outputs"] and c["execution_count"] is None
        assert "capture_output" not in c["source"]
    assert "RUN_FULL = True" in code[0]["source"]
