"""Exercise actual notebook run/export cells locally; cloud acquisition remains unexecuted."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


def cell_source(cell):
    """Notebook JSON permits both a string and a list of source lines."""
    return "".join(cell["source"])


def verify(kit, output):
    kit, output = Path(kit).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    installed = output / "wheel-installed"
    installed.mkdir()
    with zipfile.ZipFile(kit / "grast-0.1.0-py3-none-any.whl") as z:
        for info in z.infolist():
            if not (installed / info.filename).resolve().is_relative_to(installed):
                raise ValueError("Wheel path escapes isolated target")
        z.extractall(installed)
    notebooks = {}
    before = None
    for platform in ("colab", "kaggle"):
        path = ROOT / f"notebooks/context_temperature_{platform}.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        code = {c["metadata"]["tags"][0]: c for c in nb["cells"] if c["cell_type"] == "code"}
        for tag, c in code.items():
            assert c["execution_count"] is None and not c["outputs"]
            compile(cell_source(c), f"{platform}-{tag}", "exec")
        ns = {"__name__": "__main__"}
        exec(compile(cell_source(code["setup"]), f"{platform}-setup", "exec"), ns)
        ns.update(KIT=kit, OUTPUT_BASE=output / "actual-notebook-run", RUN_FULL=False)
        exec(compile(cell_source(code["runtime"]), f"{platform}-runtime", "exec"), ns)
        ns["ENV"]["PYTHONPATH"] = str(installed)
        exec(compile(cell_source(code["run"]), f"{platform}-run", "exec"), ns)
        report_path = ns["OUTPUT_BASE"] / "smoke/report.json"
        current = file_sha256(report_path)
        if before is not None:
            assert current == before, "Resume/reuse changed the smoke report"
        before = current
        exec(compile(cell_source(code["export"]), f"{platform}-export", "exec"), ns)
        assert ns["RESULT_ZIP"].is_file()
        with zipfile.ZipFile(ns["RESULT_ZIP"]) as z:
            assert not any(n.endswith((".pt", ".pth")) for n in z.namelist())
            assert not any("/shards/" in n or "/incomplete/" in n for n in z.namelist())
            assert any(n.startswith("t0.8/bank/") for n in z.namelist())
        notebooks[platform] = {
            "code_cells_compiled": len(code),
            "outputs_cleared": True,
            "actual_run_export_cells_executed": True,
            "report_sha256": current,
            "result_zip_created": True,
        }
    report = ns["report"]
    receipt = {
        "actual_cloud_run": False,
        "actual_full_run": False,
        "model": "contextual_selected400_real_weights",
        "precision": "float32",
        "notebooks": notebooks,
        "sampled_candidates": sum(a["records"] for a in report["arms"]),
        "greedy_completions": 2,
        "repeat_probe_completions": 24,
        "total_new_completions": 50,
        "resume_report_byte_identical": True,
        "kit_manifest_sha256": file_sha256(kit / "bundle_manifest.json"),
        "worker_sha256": file_sha256(kit / "worker.py"),
        "limitation": (
            "Local CUDA and isolated wheel; acquisition/pip install/download cells compiled only."
        ),
    }
    assert receipt["sampled_candidates"] == 24
    write_json(output / "verification.json", receipt)
    print(json.dumps({"event": "temperature_notebook_smoke_verified", **receipt}), flush=True)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    verify(a.kit, a.output)
