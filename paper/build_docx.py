"""
build_docx.py — Renders draft.md into the assessed Word deliverable (paper.docx).

Handles the subset of Markdown used by the draft: H1 title, H1/H2 section
headings, paragraphs, one pipe table, and inline **bold** / *italic* / `code`.
References are typeset with a Harvard-style hanging indent.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC = HERE / "draft.md"
OUT = HERE / "paper.docx"

INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)")


def add_inline(paragraph, text: str) -> None:
    """Append runs to `paragraph`, honouring **bold**, *italic* and `code`."""
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(10)
        else:
            paragraph.add_run(part)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(9.5)
    run.font.name = "Times New Roman"


def add_table(doc: Document, lines: list[str]) -> None:
    rows = [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in lines]
    # Drop the markdown separator row (|---|---|...).
    rows = [r for r in rows if not all(set(c) <= {"-", ":"} and c for c in r)]
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            set_cell_text(table.cell(i, j), val, bold=(i == 0))
    doc.add_paragraph()


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    body, _, refs = text.partition("## References")

    doc = Document()

    # --- page setup: A4, modest margins --------------------------------
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)

    # --- base styles ----------------------------------------------------
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.15

    for name in ("Heading 1", "Heading 2", "Title"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(0, 0, 0)   # academic black headings

    # --- body -----------------------------------------------------------
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, line[2:])
        elif line.startswith("## "):
            h = doc.add_heading(level=1)
            add_inline(h, line[3:])
        elif line.startswith("### "):
            h = doc.add_heading(level=2)
            add_inline(h, line[4:])
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            add_table(doc, block)
            continue
        else:
            p = doc.add_paragraph()
            add_inline(p, line)
        i += 1

    # --- references -----------------------------------------------------
    h = doc.add_heading(level=1)
    h.add_run("References")
    for chunk in re.split(r"\n\s*\n", refs):
        chunk = chunk.strip()
        if not chunk or chunk.startswith("## "):
            continue
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(1.0)
        pf.first_line_indent = Cm(-1.0)
        pf.space_after = Pt(8)
        add_inline(p, chunk)

    doc.core_properties.title = (
        "Comparing Hand-Crafted and Induced Rule-Based Systems for "
        "Income Prediction on the Adult Census Dataset"
    )
    doc.core_properties.subject = "CPU5006-20P — Rule-Based AI Scientific Paper"
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
