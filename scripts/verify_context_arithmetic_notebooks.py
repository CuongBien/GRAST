"""Run the actual notebook train/resume/export cells locally with a tiny FP16 CUDA kit.

Cloud acquisition, dependency installation and browser downloads are not executed.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

from llm_scratch.data.datasets import file_sha256
from llm_scratch.research.training_acceptance import _same
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


def verify(tiny_inputs, installed, output):
    tiny_inputs, installed, output = map(Path, (tiny_inputs, installed, output))
    output.mkdir(parents=True, exist_ok=False)
    kit = output / "tiny-kit"
    kit.mkdir()
    shutil.copytree(tiny_inputs / "context0/data", kit / "data")
    shutil.copytree(tiny_inputs / "arithmetic-repair0/tokenizer", kit / "tokenizer")
    shutil.copy2(tiny_inputs / "balanced0/source.pt", kit / "source_model.pt")
    recipe = (tiny_inputs / "context0/context.toml").read_text()
    recipe = recipe.replace('precision = "float32"', 'precision = "float16"', 1)
    (kit / "context_arithmetic.toml").write_text(recipe, encoding="utf-8")
    write_json(kit / "bundle_manifest.json", {"scope": "tiny_local_interface_check_not_production"})
    os.environ["PYTHONPATH"] = str(installed.resolve())
    reports = {}
    for platform in ("colab", "kaggle"):
        path = ROOT / f"notebooks/context_arithmetic_{platform}.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        assert len(code) == 7
        sources = ["".join(c["source"]) for c in code]
        for i, source in enumerate(sources):
            compile(source, f"{platform}-cell-{i}", "exec")
            assert not code[i]["outputs"] and code[i]["execution_count"] is None
        ns = {"__name__": "__main__"}
        exec(compile(sources[0], f"{platform}-setup", "exec"), ns)
        ns.update(KIT=kit.resolve(), OUTPUT_BASE=(output / platform / "resumed").resolve())
        exec(compile(sources[4], f"{platform}-smoke", "exec"), ns)
        assert ns["report"]["step"] == 2 and not ns["report"]["gate_evaluated"]
        stopped = ns["RUN_PATH"]
        ns.update(SMOKE_ONLY=False, RESUME=str(stopped / "checkpoints/latest.pt"))
        exec(compile(sources[4], f"{platform}-resume", "exec"), ns)
        assert ns["report"]["status"] == "completed" and ns["report"]["gate_evaluated"]
        resumed = ns["RUN_PATH"]
        exec(compile(sources[5], f"{platform}-export", "exec"), ns)
        assert ns["model_file"].is_file() and ns["summary_file"].is_file()
        model_sha, summary_sha = file_sha256(ns["model_file"]), file_sha256(ns["summary_file"])
        ns.update(RESUME="", OUTPUT_BASE=(output / platform / "continuous").resolve())
        exec(compile(sources[4], f"{platform}-continuous", "exec"), ns)
        full = ns["RUN_PATH"]
        a, b = (torch.load(p / "checkpoints/latest.pt", weights_only=True) for p in (resumed, full))
        assert _same(a, b), "Full FP16 CUDA checkpoint differs after smoke/resume"
        reports[platform] = {
            "code_cells_compiled": len(sources),
            "outputs_cleared": True,
            "tiny_budget": 4,
            "smoke_has_no_gate": True,
            "full_budget_has_gate": True,
            "exports_created": True,
            "tiny_cuda_fp16_continuous_vs_smoke_resume_exact": True,
            "exported_model_sha256": model_sha,
            "summary_sha256": summary_sha,
        }
    report = {
        "actual_cloud_run": False,
        "notebooks": reports,
        "installed_package_path": str(installed.resolve()),
        "limitation": (
            "Local CUDA and existing dependencies; acquisition/install/download cells not run."
        ),
    }
    write_json(output / "verification.json", report)
    print(json.dumps({"event": "context_notebook_interfaces_verified", **report}), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tiny-inputs", "installed", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    verify(a.tiny_inputs, a.installed, a.output)
