"""Check final local materials and optionally record the completed visual review."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.utils.environment import package_fingerprint
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def check(write=False, visual_reviewed=False):
    audit = read("experiments/context_temperature_result_audit_20261207.json")
    build = read("artifacts/stage1-closure-20261207/build.json")
    original = read("reports/defense/final_rubric.json")
    validation = read("artifacts/wp11-4/slides/latest_validation.json")
    if (
        file_sha256(ROOT / "output/presentations/grast_defense.pptx") != validation["finalSha256"]
        or not validation["firstPartyImport"]["passed"]
        or not all(read("artifacts/wp11-4/slides/render_comparison.json").values())
    ):
        raise ValueError("Historical reviewed deck differs")
    notes = (ROOT / "reports/defense/closure_notes.md").read_text(encoding="utf-8")
    times = [int(x) for x in re.findall(r"\|\s*(\d+)\s*\|", notes)]
    if times[-1] != 600 or sum(times[:-1]) != 600:
        raise ValueError("Current defense plan must total 600 seconds")
    paper = subprocess.run(
        [sys.executable, "scripts/check_paper_evidence.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    paper_audit = json.loads(paper.stdout)
    updates = {
        "R04": "audited_bounded_study_complete_heldout_efficacy_unestablished",
        "R05": "eight_page_material_ready_default_ieee_style",
        "R06": "historical_deck_and_current_insert_ready_human_rehearsal_pending",
        "R07": "qa_material_ready_actual_defense_pending",
        "R08": "bounded_research_closed_real_calibration_and_heldout_efficacy_unestablished",
        "R09": "scoped_improvements_documented_instructor_judgment_pending",
    }
    criteria = [
        {k: c[k] for k in ("id", "name_en", "name_vi", "weight_percent")}
        | {"readiness": updates.get(c["id"], c["readiness"]), "awarded_score": None}
        for c in original["criteria"]
    ]
    if len(criteria) != 9 or sum(c["weight_percent"] for c in criteria) != 100:
        raise ValueError("Official rubric mapping differs")
    paths = [
        "output/pdf/grast_paper.pdf",
        "output/pdf/grast_paper_final.pdf",
        "output/pdf/grast_final_addendum.pdf",
        "output/pdf/grast_proposal.pdf",
        "output/presentations/grast_defense.pptx",
        "reports/defense/closure_notes.md",
        "reports/defense/defense_qa.md",
        "docs/grast_stage1_closure.md",
        "experiments/context_temperature_completed_20261207.json",
        "experiments/context_temperature_analysis_20261207.json",
        "experiments/context_temperature_result_audit_20261207.json",
        "artifacts/stage1-closure-20261207/final_accuracy_cost.png",
        "artifacts/stage1-closure-20261207/final_accuracy_cost.pdf",
        "artifacts/context-temperature-pilot-v1/cloud-result-audit-20261207/incoming/grast-context-temperature-full-results.zip",
        "dist/context-temperature-pilot-v1/kit/bundle_manifest.json",
    ]
    main = subprocess.run(
        ["git", "rev-parse", "main"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    tag = subprocess.run(
        ["git", "rev-parse", "wp11-local-freeze-20261201^{}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if (
        main != "aa8c36ca9349107862281bb0f43611fdc8976b08"
        or tag != "06f06404734af09411f45d4d6f69ae7cb49ac92a"
    ):
        raise ValueError("Historical refs changed")
    receipt = {
        "date": "2026-12-07",
        "status": "research_closed_human_delivery_pending",
        "experiment_collection_closed": True,
        "stopping_rule": (
            "Final declared 4992-candidate matrix complete; mixed results accepted; "
            "no automatic extension."
        ),
        "declared_final_candidates": 4992,
        "audited_replay_decisions": 1560,
        "new_model_forward_calls_during_close": 0,
        "library_fingerprint": package_fingerprint()["sha256"],
        "tokenizer_fingerprint": read("dist/context-temperature-pilot-v1/kit/frozen.json")[
            "tokenizer_fingerprint"
        ],
        "checkpoint_sha256": read("dist/context-temperature-pilot-v1/build_receipt.json")[
            "source_model_sha256"
        ],
        "temperature_kit_fingerprint": audit["kit_fingerprint"],
        "main_unchanged": main,
        "wp11_tag_unchanged": tag,
        "focused_tests": {
            "passed": 65,
            "failed": 0,
            "seconds": 17.96,
            "full_suite_rerun": False,
            "scope": "Recorded 2026-12-07 focused run; this checker does not rerun tests.",
        },
        "historical_paper_audit": paper_audit,
        "visual_review": {
            "passed": visual_reviewed,
            "paper_pages": 8,
            "original_seven_page_content_streams_unchanged": True,
            "reviewed": (
                "All-eight contact sheet and final full-size appendix after column adjustment"
            ),
        },
        "document_build": build,
        "planned_talk_seconds": 600,
        "human_rehearsal_observed": False,
        "submission_performed": False,
        "awarded_score": None,
        "rubric_weight_percent": 100,
        "rubric": criteria,
        "scientific_gaps": [
            "Real confidence calibration and learned threshold unestablished.",
            "No protected heldout confidence-stopping efficacy measurement.",
            "Small reused development facts/forms and correlated trials; no significance claim.",
            "Historical online measurements do not measure latency/VRAM for this matrix.",
        ],
        "human_actions_remaining": [
            "Review final documents.",
            "Rehearse the ten-minute talk.",
            "Confirm lecturer-specific format and portal rules.",
            "Submit and defend.",
        ],
        "artifact_sha256": {p: file_sha256(ROOT / p) for p in paths},
    }
    if receipt["library_fingerprint"] != audit["package_fingerprint"]:
        raise ValueError("Model/library implementation changed")
    if write:
        if not visual_reviewed:
            raise ValueError("Inspect rendered documents before recording visual review")
        write_json(ROOT / "experiments/grast_stage1_closure_20261207.json", receipt)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "record_written": write,
                "rubric_weight_percent": 100,
                "planned_seconds": 600,
            }
        ),
        flush=True,
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write-receipt", action="store_true")
    p.add_argument("--visual-reviewed", action="store_true")
    a = p.parse_args()
    check(a.write_receipt, a.visual_reviewed)
