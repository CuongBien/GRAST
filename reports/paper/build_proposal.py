"""Build the two-page proposal without importing the model or its dependencies."""

import argparse
import json
from html import escape
from pathlib import Path

from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
INK = colors.HexColor("#152c3c")


def build(source: Path, output: Path) -> None:
    data = json.loads(source.read_text(encoding="utf-8"))
    rl_config.invariant = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = A4
    margin = 18 * mm
    body = ParagraphStyle(
        "Body",
        fontName="Times-Roman",
        fontSize=10,
        leading=12.2,
        alignment=TA_JUSTIFY,
        spaceAfter=5.5,
    )
    heading = ParagraphStyle(
        "Heading",
        fontName="Times-Bold",
        fontSize=11,
        leading=13,
        textColor=INK,
        spaceBefore=6,
        spaceAfter=5,
        keepWithNext=True,
    )
    title = ParagraphStyle(
        "Title",
        fontName="Times-Bold",
        fontSize=19,
        leading=21,
        textColor=INK,
        spaceAfter=5,
    )
    subtitle = ParagraphStyle(
        "Subtitle",
        fontName="Times-Roman",
        fontSize=12,
        leading=14,
        spaceAfter=9,
    )
    small = ParagraphStyle(
        "Small",
        fontName="Times-Roman",
        fontSize=8.4,
        leading=10,
        spaceAfter=2.5,
    )
    cell = ParagraphStyle("Cell", parent=body, fontSize=9, leading=10.6, spaceAfter=0)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#c3cbd0"))
        canvas.line(margin, 15 * mm, width - margin, 15 * mm)
        canvas.setFont("Times-Roman", 8)
        canvas.setFillColor(INK)
        canvas.drawString(
            margin, 10.5 * mm, "GRAST | Proposal | Diagnostic evidence, scoped claims"
        )
        canvas.drawRightString(width - margin, 10.5 * mm, f"{doc.page} / 2")
        canvas.restoreState()

    doc = BaseDocTemplate(
        str(output),
        pagesize=A4,
        title=data["title"],
        author="GRAST project",
        subject="WP11.1 updated system proposal",
        leftMargin=margin,
        rightMargin=margin,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
    )
    doc.addPageTemplates(
        PageTemplate(
            id="proposal",
            frames=[
                Frame(
                    margin,
                    20 * mm,
                    width - 2 * margin,
                    height - 36 * mm,
                    leftPadding=0,
                    rightPadding=0,
                    topPadding=0,
                    bottomPadding=0,
                )
            ],
            onPage=footer,
        )
    )
    story = [
        Paragraph(escape(data["title"]), title),
        Paragraph(escape(data["subtitle"]), subtitle),
        Paragraph(escape(data["project"]), small),
        Spacer(1, 4),
    ]
    for i, page in enumerate(data["pages"]):
        if i:
            story.append(PageBreak())
        for section in page["sections"]:
            story.append(Paragraph(escape(section["heading"]), heading))
            story.extend(Paragraph(escape(p), body) for p in section["paragraphs"])
            if "table" in section:
                table_data = section["table"]
                rows = [[Paragraph(f"<b>{escape(t)}</b>", cell) for t in table_data["headers"]]]
                rows += [[Paragraph(escape(t), cell) for t in r] for r in table_data["rows"]]
                table = Table(rows, colWidths=[39 * mm, width - 2 * margin - 39 * mm])
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef1")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
                            ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#aab9c3")),
                            ("LEFTPADDING", (0, 0), (-1, -1), 6),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story += [table, Spacer(1, 6)]
            story.extend(Paragraph(escape(p), body) for p in section.get("after", []))
        if "references" in page:
            story.append(Paragraph("References", heading))
            story.extend(Paragraph(escape(r), small) for r in page["references"])
    doc.build(story)
    reader = PdfReader(output)
    if len(reader.pages) != 2:
        raise ValueError(f"Proposal must be exactly two pages, got {len(reader.pages)}")
    for index, page in enumerate(data["pages"]):
        text = reader.pages[index].extract_text()
        for section in page["sections"]:
            if section["heading"] not in text:
                raise ValueError(f"Missing/moved section: {section['heading']}")
    print(json.dumps({"proposal_pdf": str(output), "source": str(source), "pages": 2}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("proposal.json"))
    parser.add_argument("--output", type=Path, default=ROOT / "output/pdf/grast_proposal.pdf")
    args = parser.parse_args()
    build(args.source, args.output)
