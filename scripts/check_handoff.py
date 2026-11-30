"""Audit local defense material, exact result bindings and technical dry-run evidence."""

import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NS = {
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def audit():
    claim_result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_paper_evidence.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    claims = json.loads(claim_result.stdout)
    content = read("reports/defense/presentation.json")
    if len(content["slides"]) != 16 or sum(s["seconds"] for s in content["slides"]) != 600:
        raise ValueError("Defense deck must have 16 slides and a 600-second main plan")
    if sum(not s["backup"] for s in content["slides"]) != 12:
        raise ValueError("Expected 12 main slides and four backups")
    for path, expected in content["sources_lf_sha256"].items():
        text = (ROOT / path).read_text(encoding="utf-8").replace("\r\n", "\n")
        if hashlib.sha256(text.encode()).hexdigest() != expected:
            raise ValueError(f"Defense evidence drift: {path}")
    rubric = read("reports/defense/final_rubric.json")
    weights = [r["weight_percent"] for r in rubric["criteria"]]
    if sorted(weights) != [10] * 8 + [20] or rubric["awarded_score"] is not None:
        raise ValueError("Rubric weights or awarded-score boundary changed")
    questions = re.findall(
        r"^## (\d+)\.", (ROOT / "reports/defense/defense_qa.md").read_text(encoding="utf-8"), re.M
    )
    if list(map(int, questions)) != list(range(1, 31)):
        raise ValueError("Expected thirty distinct numbered defense questions")

    benchmark = read("experiments/wp10_1_validation_20261129.json")
    online = read("experiments/wp10_3_validation_20261130.json")
    savings = online["consensus_vs_fixed_k16_same_subset"]
    expected_values = [
        [
            [r["mean_agreement"] for r in benchmark["overall_metrics"]],
            [r["majority_accuracy_at_k"] for r in benchmark["overall_metrics"]],
        ],
        [[r["mean_consumed_prefix_tokens"] for r in benchmark["overall_metrics"]]],
        [
            [
                next(
                    r
                    for r in online["system_summaries"]
                    if r["prompt_length"] == length and r["mode"] == mode
                )["summary"]["decode_tokens_per_second"]["p50"]
                for length in (128, 512, 1024, 2048)
            ]
            for mode in ("cached", "uncached")
        ],
        [
            [
                savings[k]
                for k in (
                    "saving_from_mean_prefix_tokens",
                    "saving_from_mean_physical_tokens",
                    "saving_from_mean_request_latency",
                )
            ]
        ],
    ]
    expected_values = [
        [[round(v, 6) for v in series] for series in chart] for chart in expected_values
    ]
    pptx = ROOT / "output/presentations/grast_defense.pptx"
    with zipfile.ZipFile(pptx) as package:
        charts = sorted(
            (
                n
                for n in package.namelist()
                if re.fullmatch(r"ppt/(?:slides/)?charts/chart\d+\.xml", n)
            ),
            key=lambda n: int(re.search(r"chart(\d+)", n)[1]),
        )
        if len(charts) != 4:
            raise ValueError("Expected four editable result charts")
        for name, values in zip(charts, expected_values, strict=True):
            actual = []
            for series in ET.fromstring(package.read(name)).findall(".//c:ser", NS):
                cells = series.findall("c:val/c:numRef/c:numCache/c:pt/c:v", NS)
                actual.append([float(c.text) for c in cells])
            if actual != values:
                raise ValueError(f"Native chart values disagree with sources: {name}")
        workbooks = [
            n for n in package.namelist() if n.startswith("ppt/embeddings/") and n.endswith(".xlsx")
        ]
        if len(workbooks) != 4:
            raise ValueError("Each native chart must retain its editable workbook")
        notes = [
            n for n in package.namelist() if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", n)
        ]
        if len(notes) != 16:
            raise ValueError("Expected speaker notes for all sixteen slides")
    finalizer = read("artifacts/wp11-4/slides/latest_validation.json")
    if sha(pptx) != finalizer["finalSha256"] or not finalizer["firstPartyImport"]["passed"]:
        raise ValueError("Final PPTX differs from its validated/imported file")
    comparison = read("artifacts/wp11-4/slides/render_comparison.json")
    if len(comparison) != 16 or not all(comparison.values()):
        raise ValueError("Final-deck renders differ from the visually reviewed slides")
    sources = read("reports/paper/paper_sources.json")
    for path, expected in sources["normalized_source_sha256"].items():
        file = ROOT / path
        payload = (
            canonical(json.loads(file.read_text(encoding="utf-8")))
            if file.suffix == ".json"
            else (file.read_text(encoding="utf-8").replace("\r\n", "\n").encode())
        )
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Paper source changed: {path}")
    for filename, pages in (("grast_paper.pdf", 7), ("grast_proposal.pdf", 2)):
        info = subprocess.run(
            ["pdfinfo", str(ROOT / "output/pdf" / filename)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1]) != pages:
            raise ValueError(f"Unexpected PDF page count: {filename}")
    kit = read("experiments/wp11_3_validation_20261130.json")["kit"]
    if sha(ROOT / kit["path"]) != kit["sha256"]:
        raise ValueError("Local runtime kit checksum changed")
    files = {
        p.relative_to(ROOT / "src/llm_scratch").as_posix(): sha(p)
        for p in sorted((ROOT / "src/llm_scratch").rglob("*.py"))
    }
    package_digest = hashlib.sha256(canonical(files)).hexdigest()
    verified_digest = read("experiments/wp11_3_validation_20261130.json")[
        "implementation_package_fingerprint"
    ]
    if package_digest != verified_digest:
        raise ValueError("Runtime code changed since clean-install/regression verification")
    runs = sorted((ROOT / "artifacts/wp11-4/dry-run").glob("*/artifacts/reproduction.json"))
    if not runs:
        raise ValueError("Missing phase-four technical dry run")
    dry_run = json.loads(runs[-1].read_text(encoding="utf-8"))
    if (
        dry_run["status"] != "passed"
        or len(dry_run["data_comparisons"]) != 10
        or not all(dry_run["figure_png_byte_matches"].values())
        or not dry_run["demo"]["same_seed_token_ids_exact"]
    ):
        raise ValueError("Technical dry-run acceptance did not pass")
    return {
        "status": "local_materials_verified_not_submitted",
        "claim_assertions": claims["exact_assertions"],
        "main_slides": 12,
        "backup_slides": 4,
        "planned_seconds": 600,
        "native_charts_and_workbooks": 4,
        "defense_questions": 30,
        "rubric_weight": 100,
        "paper_pages": 7,
        "proposal_pages": 2,
        "paper_source_files": len(sources["normalized_source_sha256"]),
        "technical_dry_run": runs[-1].relative_to(ROOT).as_posix(),
        "runtime_package_fingerprint": package_digest,
        "human_rehearsal_observed": False,
        "scientific_acceptance": "partial_not_heldout_efficacy",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
