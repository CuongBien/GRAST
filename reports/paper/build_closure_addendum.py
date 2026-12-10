"""Create a dated one-page, two-column appendix and append it to the frozen IEEE report."""

import argparse
import hashlib
import json
from pathlib import Path

import pypdf
import reportlab
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    PageTemplate,
    Paragraph,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def build(figure, appendix, output):
    report = read("experiments/context_temperature_completed_20261207.json")
    audit = read("experiments/context_temperature_result_audit_20261207.json")
    original = ROOT / "output/pdf/grast_paper.pdf"
    base = PdfReader(original)
    if len(base.pages) != 7 or audit["sampled_candidates"] != 4992:
        raise ValueError("Expected the frozen seven-page paper and audited final matrix")
    width, height = map(float, (base.pages[0].mediabox.width, base.pages[0].mediabox.height))
    col = (width - 108 - 18) / 2
    style = ParagraphStyle("body", fontName="Times-Roman", fontSize=9, leading=11, spaceAfter=6)
    heading = ParagraphStyle(
        "head", parent=style, fontName="Times-Bold", fontSize=10, spaceBefore=6
    )
    caption = ParagraphStyle("caption", parent=style, fontSize=8, leading=9.6)
    appendix, output = Path(appendix), Path(output)
    appendix.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(appendix),
        pagesize=(width, height),
        title="GRAST final development appendix",
        author="Bien Cao Cuong",
        invariant=1,
    )
    frames = [
        Frame(
            54 + i * (col + 18),
            45,
            col,
            height - 139,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        for i in (0, 1)
    ]

    def header(canvas, _):
        canvas.saveState()
        canvas.setFont("Times-Bold", 12)
        canvas.drawString(
            54, height - 41, "Appendix: Final Development Audit and Stopping Decision"
        )
        canvas.setFont("Times-Roman", 9)
        canvas.drawString(54, height - 55, "Bien Cao Cuong - Faculty of Information Technology")
        canvas.drawString(
            54, height - 67, "Da Nang University of Science and Technology - 7 December 2026"
        )
        canvas.setStrokeColor(colors.grey)
        canvas.line(54, height - 76, width - 54, height - 76)
        canvas.setFont("Times-Roman", 8)
        canvas.drawCentredString(width / 2, 25, "8")
        canvas.restoreState()

    doc.addPageTemplates(PageTemplate(id="two-columns", frames=frames, onPage=header))
    story = []

    def para(text, head=False):
        story.append(Paragraph(text, heading if head else style))

    para("A. Scope and fixed protocol", True)
    para(
        "This dated follow-up supplements the historical frozen study in pages 1-7; it does not "
        "replace its checkpoint, fit cohort or online timings. The contextual selected400 "
        "checkpoint "
        "has 46,148,096 parameters and uses the same byte-level BPE. Its inference-only ablation "
        "contains 48 metadata-selected prompts (24 numeric pairs) and four separately reported, "
        "outcome-conditioned subtraction regressions. All facts/forms are reused observed "
        "development; this is not a held-out efficacy test or a matched checkpoint comparison."
    )
    para(
        "The predeclared matrix uses temperatures 0.4/0.8/1.2, seeds 42/43, FP32, batch 8, "
        "top-k 40, top-p 0.95 and at most 384 generated tokens. Each question/trial has 16 ordered "
        "draws. Fixed K=1/2/4/8/16 replays shared prefixes, using numeric plurality with "
        "earliest-class "
        "tie breaking. Invalid answers remain in cost denominators. Greedy is run separately."
    )
    para("B. Primary accuracy and offline token cost", True)
    para(
        "Greedy solves <b>45/48 (93.75%)</b> core prompts. At K=4, temperatures 0.8 and 1.2 "
        "each solve <b>46/48 (95.83%) in both seeds</b>, an observed 2.08 percentage-point gain "
        "for roughly four times the generated tokens. At K=16 all six temperature/seed settings "
        "return to 45/48, despite increased empirical coverage. K=1 denotes a stochastic draw."
    )
    cells = [["T", "K4 correct\n42 / 43", "K16 correct\n42 / 43", "K16 coverage\n42 / 43"]]
    for temp in (0.4, 0.8, 1.2):

        def values(k, key, temp=temp):
            return [
                next(
                    r[key]
                    for r in report["tradeoff"]
                    if r["temperature"] == temp
                    and r["seed"] == seed
                    and r["panel"] == "metadata_core"
                    and r["k"] == k
                )
                for seed in (42, 43)
            ]

        cells.append(
            [
                str(temp),
                " / ".join(map(str, values(4, "primary_correct"))),
                " / ".join(map(str, values(16, "primary_correct"))),
                " / ".join(map(str, values(16, "coverage"))),
            ]
        )
    table = Table(cells, colWidths=[24, (col - 24) / 3, (col - 24) / 3, (col - 24) / 3])
    table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Times-Roman", 8),
                ("FONT", (0, 0), (-1, 0), "Times-Bold", 8),
                ("LINEABOVE", (0, 0), (-1, 0), 0.6, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(table)
    story.append(Image(str(figure), width=col, height=col * 0.62))
    story.append(
        Paragraph(
            "Fig. A1. Core accuracy and mean generated prefix tokens per question, "
            "averaged descriptively across the two seeds. Seed-level counts are retained "
            "in the audit. Token cost is an offline proxy, not measured policy latency.",
            caption,
        )
    )
    story.append(FrameBreak())
    para("C. Regression panel and failure interpretation", True)
    para(
        "On the four deliberately selected regressions, greedy scores 0/4. At K=16, temperature "
        "0.4 scores 0/4 in both seeds; 0.8 and 1.2 score 2/4 in both seeds. Coverage reaches 4/4 "
        "at 1.2, yet plurality still misses two answers. These diagnostic rates cannot be pooled "
        "with the core or treated as population accuracy."
    )
    para(
        "For <b>184 - 180 = 4</b>, temperature 0.4 produces the wrong answer <b>96 in all 16 draws "
        "in each seed</b>. Thus unanimous observed agreement is not a correctness guarantee. "
        "All 4,992 draws have valid native format; 4,989 identify operation/operands correctly. "
        "Most residual errors first diverge later in visible arithmetic (ordering or local "
        "subtraction). "
        "Seven greedy failure questions are archived. A canonical trace match describes "
        "stored text, "
        "not causal reasoning faithfulness."
    )
    para("D. Reproducibility and final stop", True)
    para(
        "The declared collection is complete: <b>4,992 candidates, 1,560 replay decisions, "
        "52 greedy completions and 96 repeat-probe completions</b>. The runtime is one Tesla T4, "
        "PyTorch 2.11.0+cu130 / CUDA 13.0, Python 3.13.16. All draws end with EOS. Separate repeat "
        "banks match tokens and raw log-probabilities exactly, including their merged-bank "
        "prefixes. "
        "Raw probabilities precede sampling filters. Re-scoring and replay verification on local "
        "Python 3.11 reproduce the cloud report, decisions, greedy scoring and CSV byte-for-byte, "
        "with no new model forward calls. An independent post-decision oracle checks numeric "
        "answers, plurality, coverage and token sums. Gold labels never enter stopping decisions."
    )
    para(
        "<b>Collection stops here.</b> The bounded result is mixed: small intermediate-K "
        "development "
        "gains coexist with wrong consensus and non-monotonic returns at larger K. Neither higher "
        "accuracy nor another training round is a completion condition. Correlated "
        "facts/forms/seeds, "
        "a small reused cohort and targeted regressions limit interpretation. No real confidence "
        "threshold is fitted, and reserved confidence payloads remain unopened. "
        "Calibrated/held-out "
        "stopping efficacy remains unestablished. Additional experiments belong to future work."
    )
    story.append(
        Paragraph(
            "Provenance: final result ZIP SHA-256 starts 43638b121a4d0d9d; source kit "
            "starts 4065506160523f63. Full hashes, all K/seed tables, seven failures and "
            "reproduction commands are in the final local handoff. No submission or "
            "instructor grade is claimed.",
            caption,
        )
    )
    doc.build(story)
    if len(PdfReader(appendix).pages) != 1:
        raise ValueError("Closure appendix must fit exactly one page")
    writer = PdfWriter()
    writer.append(base)
    writer.append(PdfReader(appendix))
    writer.add_outline_item("Final development audit and stopping decision", 7)
    writer.add_metadata(
        {
            "/Title": "GRAST - IEEE report with final development appendix",
            "/Author": "Bien Cao Cuong",
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        writer.write(stream)
    final = PdfReader(output)
    if len(final.pages) != 8 or "46/48" not in final.pages[-1].extract_text():
        raise ValueError("Final report count/text check failed")
    return {
        "paper_pages": 8,
        "appendix_pages": 1,
        "base_paper_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
        "final_paper_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "reportlab_version": reportlab.Version,
        "pypdf_version": pypdf.__version__,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figure", required=True, type=Path)
    p.add_argument("--appendix", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(build(a.figure, a.appendix, a.output)), flush=True)
