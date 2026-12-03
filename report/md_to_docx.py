"""Конвертирует report.md в report.docx (заголовки, таблицы, списки, рисунки)."""
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2)
sec.top_margin = sec.bottom_margin = Cm(1.5)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
st.paragraph_format.space_after = Pt(3)
st.paragraph_format.line_spacing = 1.0
for lvl, size in ((1, 16), (2, 13), (3, 11.5)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.size = Pt(size)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after = Pt(3)

# Ширина рисунков, см (подобрана, чтобы отчёт уложился в 12 страниц)
WIDTH = {"01_class_distribution": 13, "02_feature_distributions": 13, "03_label_correlation": 9.5,
         "04_roc_pr": 14, "07_detection_by_category": 11.5, "10_ae_error_heatmap": 13, "11_robustness": 17}
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def add_runs(p, text, italic=False):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        elif part.startswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            r = p.add_run(part)
        if italic:
            r.italic = True


def add_table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [cells[0]] + cells[2:]
    t = doc.add_table(rows=len(cells), cols=len(cells[0]))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(cells):
        for j, val in enumerate(row):
            p = t.cell(i, j).paragraphs[0]
            add_runs(p, val)
            for r in p.runs:
                r.font.size = Pt(8.5)
                if i == 0:
                    r.bold = True
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(0)


lines = (HERE / "report.md").read_text(encoding="utf-8").splitlines()
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("|"):
        block = []
        while i < len(lines) and lines[i].startswith("|"):
            block.append(lines[i]); i += 1
        add_table(block)
        continue
    imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", ln)
    if imgs:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for src in imgs:
            width = WIDTH.get(Path(src).stem, 12) if len(imgs) == 1 else 7.5
            p.add_run().add_picture(str((HERE / src).resolve()), width=Cm(width))
    elif m := re.match(r"(#{1,3}) (.*)", ln):
        doc.add_heading(m.group(2), level=len(m.group(1)))
    elif re.match(r"\s*- ", ln):
        add_runs(doc.add_paragraph(style="List Bullet"), ln.strip()[2:])
    elif m := re.match(r"\s*(\d+)\. (.*)", ln):
        # Номер пишем вручную: стиль List Number в Word нумерует сквозь весь документ
        p = doc.add_paragraph()
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.75), Cm(-0.5)
        add_runs(p, f"{m.group(1)}. {m.group(2)}")
    elif ln.startswith(">"):
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(1)
        add_runs(p, ln.lstrip("> "))
        for r in p.runs:
            r.font.color.rgb = RGBColor(0x33, 0x55, 0x77)
    elif ln.startswith("*Рис") or ln.startswith("*(") :
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(p, ln.strip("*"), italic=True)
        for r in p.runs:
            r.font.size = Pt(9)
    elif ln.strip():
        add_runs(doc.add_paragraph(), ln)
    i += 1

doc.save(HERE / "report.docx")
print("report.docx saved")
