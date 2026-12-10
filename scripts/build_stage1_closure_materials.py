"""Build the final development plot and dated paper appendix, without model inference."""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


def build(pdf_python):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads(
        (ROOT / "experiments/context_temperature_completed_20261207.json").read_text()
    )
    audit = json.loads(
        (ROOT / "experiments/context_temperature_result_audit_20261207.json").read_text()
    )
    if audit["sampled_candidates"] != 4992 or not all(
        audit["recomputed_files_byte_identical"].values()
    ):
        raise ValueError("Complete the final audit before building the closure")
    stage = ROOT / "artifacts/stage1-closure-20261207"
    stage.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.0, 3.1), layout="constrained")
    for temp, color, marker in (
        (0.4, "#24557A", "o"),
        (0.8, "#A44D29", "s"),
        (1.2, "#24816A", "^"),
    ):
        means = []
        for k in (1, 2, 4, 8, 16):
            rs = [
                r
                for r in report["tradeoff"]
                if r["temperature"] == temp and r["panel"] == "metadata_core" and r["k"] == k
            ]
            if len(rs) != 2:
                raise ValueError("Need both declared seeds")
            means.append(
                (
                    sum(r["tokens"] / 48 for r in rs) / 2,
                    sum(100 * r["primary_correct"] / 48 for r in rs) / 2,
                )
            )
        ax.plot(
            *zip(*means, strict=True),
            color=color,
            marker=marker,
            markersize=5,
            linewidth=1.5,
            label=f"T={temp}",
        )
    greedy = report["greedy_by_panel"]["metadata_core"]["primary_correct"] / 48 * 100
    ax.axhline(greedy, color="#555555", linestyle="--", linewidth=1, label="Greedy")
    ax.set_xscale("log", base=2)
    ax.set_xticks([240, 480, 960, 1920, 3840], labels=["240", "480", "960", "1,920", "3,840"])
    ax.set_ylim(92.5, 97)
    ax.set_yticks([93, 94, 95, 96, 97])
    ax.set_xlabel("Mean generated prefix tokens / question", fontsize=10)
    ax.set_ylabel("Core primary accuracy (%)", fontsize=10)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=9, loc="upper right")
    for suffix in ("png", "pdf"):
        metadata = {"CreationDate": datetime(2026, 12, 7, tzinfo=UTC)} if suffix == "pdf" else None
        fig.savefig(stage / f"final_accuracy_cost.{suffix}", dpi=220, metadata=metadata)
    plt.close(fig)
    command = [
        str(pdf_python),
        str(ROOT / "reports/paper/build_closure_addendum.py"),
        "--figure",
        str(stage / "final_accuracy_cost.png"),
        "--appendix",
        str(ROOT / "output/pdf/grast_final_addendum.pdf"),
        "--output",
        str(ROOT / "output/pdf/grast_paper_final.pdf"),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    pdf = json.loads(result.stdout)
    receipt = {
        "status": "built_pending_visual_review",
        "model_forward_calls": 0,
        "experiment_collection_closed": True,
        "pdf": pdf,
        "source_report_sha256": file_sha256(
            ROOT / "experiments/context_temperature_completed_20261207.json"
        ),
        "source_audit_sha256": file_sha256(
            ROOT / "experiments/context_temperature_result_audit_20261207.json"
        ),
        "plot_png_sha256": file_sha256(stage / "final_accuracy_cost.png"),
        "plot_pdf_sha256": file_sha256(stage / "final_accuracy_cost.pdf"),
        "matplotlib_version": matplotlib.__version__,
    }
    write_json(stage / "build.json", receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf-python", default=sys.executable, type=Path)
    a = p.parse_args()
    build(a.pdf_python)
