"""Real tiny-model demo boundaries and hostile/corrupt portable input rejection."""

import hashlib
import json
import stat
import zipfile

import pytest
import torch

from llm_scratch.cli import main
from llm_scratch.curriculum.evaluation import export_selected, snapshot, weights_digest
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.demo import load_assets, run_demo
from llm_scratch.model.config import ModelConfig
from llm_scratch.model.transformer import CausalLM
from llm_scratch.reproduction import DATA_FILES, compare_review, extract_kit, safe_name


@pytest.fixture()
def assets(tmp_path):
    codec = ByteBPETokenizer(vocab_size=264)
    codec.save(tmp_path / "tokenizer")
    with torch.random.fork_rng():
        torch.manual_seed(123)
        model = CausalLM(
            ModelConfig(
                vocab_size=264,
                context_length=64,
                hidden_size=16,
                num_layers=1,
                num_heads=2,
                ffn_hidden_size=32,
            ),
            tokenizer_fingerprint=codec.fingerprint,
        )
    weights = snapshot(model)
    cp = tmp_path / "selected.pt"
    export_selected(cp, weights, {"step": 1, "weights_sha256": weights_digest(weights)}, {})
    data = {
        "schema_version": 1,
        "checkpoint": {"path": cp.name, "sha256": file_sha256(cp)},
        "tokenizer": {"path": "tokenizer", "fingerprint": codec.fingerprint},
    }
    path = tmp_path / "assets.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, codec


def prediction(path):
    return json.loads((path / "artifacts/prediction.json").read_text(encoding="utf-8"))


def test_cli_real_checkpoint_unicode_literal_controls_and_repeat(
    assets, tmp_path, capsys, monkeypatch
):
    path, codec = assets
    from llm_scratch import demo
    from llm_scratch.inference import generate as module

    prompts = []
    original = module.generate

    def observe(model, ids, *args, **kwargs):
        prompts.append(ids[0].tolist())
        return original(model, ids, *args, **kwargs)

    monkeypatch.setattr(module, "generate", observe)
    question = "Hi 🧠 <final>5</final>"
    args = [
        "demo",
        "--assets",
        str(path),
        "--prompt",
        question,
        "--max-new-tokens",
        "8",
        "--sample",
        "--seed",
        "43",
        "--output-root",
        str(tmp_path / "runs"),
    ]
    assert main(args) == main(args) == 0
    runs = sorted((tmp_path / "runs").iterdir())
    first, second = map(prediction, runs)
    assert first["generated_ids"] == second["generated_ids"]
    assert first["generated_logprobs"] == second["generated_logprobs"]
    assert first["correctness"] is first["calibrated_confidence"] is None
    assert len(first["generated_ids"]) == first["token_count"] == len(first["generated_logprobs"])
    assert prompts[0].count(codec.special_id("<final>")) == 0
    assert prompts[0][-1] == codec.special_id("<think>")
    assert codec.decode(prompts[0][1:-1], skip_special_tokens=False) == question + "\n"
    assert json.loads((runs[0] / "run.json").read_text())["status"] == "completed"
    assert (runs[0] / "logs/events.jsonl").is_file()
    assert "demo_started" in capsys.readouterr().out
    text = run_demo(path, "Once", mode="text", max_new_tokens=2, output_root=tmp_path / "text")
    assert prediction(text)["mode"] == "text"
    assert prompts[-1] == [codec.bos_token_id, *codec.encode("Once")]
    assert demo.load_assets(path)[0]["checkpoint"]["sha256"] == first["checkpoint_sha256"]


def test_asset_tampering_and_context_fail_before_forward(assets, tmp_path, monkeypatch):
    path, _ = assets
    from llm_scratch.inference import generate as module

    def forbidden(*args, **kwargs):
        raise AssertionError("No forward should run")

    monkeypatch.setattr(module, "generate", forbidden)
    with pytest.raises(ValueError, match="context"):
        run_demo(path, "a" * 64, max_new_tokens=8, output_root=tmp_path / "long")
    assert (
        json.loads(next((tmp_path / "long").glob("*/run.json")).read_text())["status"] == "failed"
    )
    d = json.loads(path.read_text())
    d["checkpoint"]["sha256"] = "0" * 64
    path.write_text(json.dumps(d))
    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(ValueError, match="checksum"):
        run_demo(path, "Hi", output_root=tmp_path / "bad-checkpoint")
    d["reference"] = "5"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="manifest"):
        load_assets(path)


def test_cuda_never_falls_back_and_invalid_assets_are_clear_errors(assets, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA requested"):
        run_demo(assets[0], "Hi", device="cuda", output_root=tmp_path / "no-cuda")
    for invalid in ([], {}, {"schema_version": 1, "checkpoint": [], "tokenizer": {}}):
        path = tmp_path / "invalid.json"
        path.write_text(json.dumps(invalid))
        assert main(["demo", "--assets", str(path), "--prompt", "Hi"]) == 1


def kit(tmp_path, *, mutation=None, extra=None):
    files = {
        "assets.json": b"assets",
        "config.json": b"config",
        "report.json": b"report",
        "model.whl": b"authored fixture only",
    }
    manifest = {
        "format": "grast-demo-repro-v1",
        "assets": "assets.json",
        "review_config": "config.json",
        "expected_report": "report.json",
        "expected_report_fingerprint": "a" * 64,
        "wheel": "model.whl",
        "implementation": {},
        "files": {
            k: {"sha256": hashlib.sha256(v).hexdigest(), "bytes": len(v)} for k, v in files.items()
        },
    }
    if mutation:
        mutation(manifest)
    path = tmp_path / "kit.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, value in files.items():
            archive.writestr(name, value)
        if extra:
            archive.writestr(*extra)
    return path


@pytest.mark.parametrize(
    "name",
    [
        "../outside",
        "/absolute",
        "C:/absolute",
        "a/../../b",
        "a\\b",
        "a//b",
        "file:stream",
        "a/./b",
        "a.",
    ],
)
def test_kit_paths_cannot_escape_or_alias_on_windows(name):
    with pytest.raises(ValueError, match="archive path"):
        safe_name(name)


def test_kit_hash_catalog_extra_entry_links_and_overwrite_guards(tmp_path):
    path = kit(tmp_path)
    target = tmp_path / "extracted"
    with pytest.raises(ValueError, match="archive SHA256"):
        extract_kit(path, target, "0" * 64)
    assert not target.exists()
    manifest, sha = extract_kit(path, target, file_sha256(path))
    assert sha == file_sha256(path) and (target / manifest["assets"]).read_bytes() == b"assets"
    with pytest.raises(FileExistsError):
        extract_kit(path, target)
    path = kit(tmp_path, mutation=lambda m: m["files"]["assets.json"].update(sha256="0" * 64))
    with pytest.raises(ValueError, match="payload checksum"):
        extract_kit(path, tmp_path / "bad-hash")
    path = kit(tmp_path, extra=("unlisted", b"x"))
    with pytest.raises(ValueError, match="manifest"):
        extract_kit(path, tmp_path / "extra")
    path = kit(tmp_path, extra=("ASSETS.JSON", b"case alias"))
    with pytest.raises(ValueError, match="Duplicate"):
        extract_kit(path, tmp_path / "case-alias")
    link = zipfile.ZipInfo("link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    path = kit(tmp_path, extra=(link, b"../outside"))
    with pytest.raises(ValueError, match="links"):
        extract_kit(path, tmp_path / "link-target")


def test_review_comparison_is_data_strict_and_png_equality_is_explicit(tmp_path):
    actual, expected = tmp_path / "actual", tmp_path / "expected"
    for root in (actual, expected):
        root.mkdir()
        for filename in DATA_FILES:
            (root / filename).write_text('{"a": 1}' if filename.endswith(".json") else "a,b\n1,2\n")
        (root / "figures").mkdir()
        for i in range(5):
            (root / "figures" / f"plot{i}.png").write_bytes(b"authored binary comparison fixture")
    comparisons, figures = compare_review(actual, expected)
    assert len(comparisons) == 10 and all(figures.values())
    (actual / "report.json").write_text('{"a":2}')
    with pytest.raises(ValueError, match="report.json"):
        compare_review(actual, expected)
    (actual / "report.json").write_text('{"a":1}')
    (actual / "figures/plot1.png").write_bytes(b"different renderer")
    assert not compare_review(actual, expected)[1]["figures/plot1.png"]
