"""Convert the generated report HTML (a small, known subset of tags) into an
editable Word document with python-docx."""
import base64
import io
import re

from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BLUE, MUTED, FONT = RGBColor(0x2A, 0x78, 0xD6), RGBColor(0x52, 0x51, 0x4E), "Calibri"


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def bottom_border(par, color="2A78D6", size=12):
    pPr = par._p.get_or_add_pPr()
    b = OxmlElement("w:pBdr")
    e = OxmlElement("w:bottom")
    for k, v in {"w:val": "single", "w:sz": str(size), "w:space": "1", "w:color": color}.items():
        e.set(qn(k), v)
    b.append(e); pPr.append(b)


def add_runs(par, node, bold=False, italic=False, mono=False, size=None, color=None):
    for ch in node.children:
        if isinstance(ch, NavigableString):
            txt = re.sub(r"\s+", " ", str(ch))
            if not txt:
                continue
            r = par.add_run(txt)
            r.bold, r.italic = bold or None, italic or None
            if mono:
                r.font.name = "Consolas"; r.font.size = Pt(9)
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = color
        elif isinstance(ch, Tag):
            if ch.name == "br":
                par.add_run().add_break()
            elif ch.name == "sub" or ch.name == "sup":
                r = par.add_run(ch.get_text())
                r.font.subscript = ch.name == "sub"; r.font.superscript = ch.name == "sup"
            else:
                add_runs(par, ch, bold or ch.name == "b", italic or ch.name == "i", mono or ch.name == "code",
                         size or (9 if "small" in (ch.get("class") or []) else None),
                         MUTED if "muted" in (ch.get("class") or []) else color)


def add_img(doc, img, width_cm=16.5):
    data = base64.b64decode(img["src"].split(",", 1)[1])
    doc.add_picture(io.BytesIO(data), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_table(doc, tbl):
    rows = tbl.find_all("tr")
    ncol = max(len(r.find_all(["td", "th"])) for r in rows)
    t = doc.add_table(rows=0, cols=ncol)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    kv = "kv" in (tbl.get("class") or [])
    num = "num" in (tbl.get("class") or [])
    for r in rows:
        cells = r.find_all(["td", "th"])
        row = t.add_row().cells
        for j, c in enumerate(cells):
            p = row[j].paragraphs[0]
            add_runs(p, c, bold=c.name == "th" or (kv and j == 0), size=9)
            if num and j >= 2 and c.name == "td":
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if c.name == "th" or (kv and j == 0):
                shade(row[j], "F0EFEC")
    doc.add_paragraph()


def walk(doc, node):
    for el in node.children:
        if not isinstance(el, Tag):
            continue
        cls = el.get("class") or []
        if el.name == "h1":
            p = doc.add_paragraph(); add_runs(p, el, bold=True, size=24)
        elif el.name in ("h2", "h3"):
            if "pb" in cls:
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            p = doc.add_heading(level=1 if el.name == "h2" else 2)
            add_runs(p, el)
            if el.name == "h2":
                bottom_border(p)
        elif el.name == "p":
            p = doc.add_paragraph()
            add_runs(p, el, size=9 if "small" in cls else None, color=MUTED if "muted" in cls else None)
        elif el.name in ("ul", "ol"):
            for li in el.find_all("li", recursive=False):
                p = doc.add_paragraph(style="List Bullet" if el.name == "ul" else "List Number")
                add_runs(p, li, size=9 if "small" in cls else None)
        elif el.name == "table":
            add_table(doc, el)
        elif el.name == "figure":
            imgs = el.find_all("img")
            for im in imgs:
                add_img(doc, im)
            cap = el.find("figcaption")
            if cap:
                p = doc.add_paragraph(); add_runs(p, cap, italic=True, size=9, color=MUTED)
        elif el.name == "div":
            if "cover" in cls:
                walk(doc, el)
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            elif "box" in cls:
                t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"
                shade(t.rows[0].cells[0], "F3F7FD")
                add_runs(t.rows[0].cells[0].paragraphs[0], el)
                doc.add_paragraph()
            else:
                if "muted" in cls:
                    p = doc.add_paragraph(); add_runs(p, el, color=MUTED); continue
                walk(doc, el)


def convert(html: str, out_path):
    soup = BeautifulSoup(html, "html.parser")
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.0))
    st = doc.styles["Normal"]
    st.font.name = FONT; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(6)
    for name, size in [("Heading 1", 16), ("Heading 2", 13)]:
        h = doc.styles[name]
        h.font.name = FONT; h.font.size = Pt(size); h.font.bold = True
        h.font.color.rgb = RGBColor(0x0B, 0x0B, 0x0B)
        h.paragraph_format.space_before = Pt(14); h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True
        h.element.rPr.rFonts.set(qn("w:asciiTheme"), "minorHAnsi") if h.element.rPr is not None else None
    # page numbers in footer
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run()
    for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), tag); r._r.append(f)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r._r.append(it)
    walk(doc, soup.body)
    doc.save(out_path)
