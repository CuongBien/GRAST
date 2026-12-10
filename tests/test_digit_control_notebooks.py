"""Protect the original handoff and reject accidental arm/precision changes in control."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "digit_notebook_builder", ROOT / "scripts/build_digit_subtraction_notebooks.py"
)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)
PINS = json.loads((ROOT / "experiments/digit_subtraction_validation_20261202.json").read_text())[
    "notebook_pins"
]


@pytest.mark.parametrize("platform", ["colab", "kaggle"])
def test_default_builder_still_recreates_original_digit_notebooks(platform, monkeypatch, tmp_path):
    (tmp_path / "notebooks").mkdir()
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    path = builder.build(platform, PINS["kit_sha256"], PINS["manifest_sha256"])
    assert path.read_bytes() == (ROOT / "notebooks" / path.name).read_bytes()


@pytest.mark.parametrize("platform", ["colab", "kaggle"])
def test_control_uses_pinned_kit_and_rejects_wrong_arm_or_precision(
    platform, monkeypatch, tmp_path
):
    (tmp_path / "notebooks").mkdir()
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    path = builder.build(platform, PINS["kit_sha256"], PINS["manifest_sha256"], arm="control")
    assert path.name == f"digit_subtraction_control_{platform}.ipynb"
    notebook = json.loads(path.read_text())
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 7
    for cell in cells:
        ast.parse("".join(cell["source"]))
        assert cell["execution_count"] is None and cell["outputs"] == []
    namespace = {}
    exec(compile("".join(cells[0]["source"]), "setup", "exec"), namespace)
    assert namespace["ARM"] == "control" and namespace["PRECISION"] == "float16"
    assert namespace["SMOKE_ONLY"] is True and namespace["RESUME"] == ""
    assert namespace["KIT_SHA256"] == PINS["kit_sha256"]
    assert namespace["MANIFEST_SHA256"] == PINS["manifest_sha256"]
    train = "".join(cells[4]["source"])
    for wrong in (
        {"ARM": "digit", "PRECISION": "float16"},
        {"ARM": "control", "PRECISION": "bfloat16"},
    ):
        with pytest.raises(ValueError, match="Matched control"):
            exec(compile(train, "train", "exec"), wrong)
