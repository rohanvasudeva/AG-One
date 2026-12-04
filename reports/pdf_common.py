"""Shared ReportLab styles and helpers for AG-One PDFs."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "assets"
PRIMARY = colors.HexColor("#1f4e79")
ACCENT = colors.HexColor("#2c7fb8")
LIGHT = colors.HexColor("#e8f1f8")
GRAY = colors.HexColor("#444444")


def styles():
    base = getSampleStyleSheet()
    s = {
        "cover_title": ParagraphStyle(
            "cover_title", parent=base["Title"], fontSize=22, leading=26, textColor=PRIMARY, alignment=TA_CENTER, spaceAfter=12
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub", parent=base["Normal"], fontSize=13, leading=17, textColor=GRAY, alignment=TA_CENTER, spaceAfter=8
        ),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontSize=16, textColor=PRIMARY, spaceBefore=14, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=13, textColor=ACCENT, spaceBefore=10, spaceAfter=6),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontSize=11, textColor=PRIMARY, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base["Normal"], fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=6),
        "small": ParagraphStyle("small", parent=base["Normal"], fontSize=8.5, leading=11, textColor=GRAY),
        "center": ParagraphStyle("center", parent=base["Normal"], fontSize=10, alignment=TA_CENTER, spaceAfter=6),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontSize=9.5, leading=12, leftIndent=10),
        "code": ParagraphStyle("code", parent=base["Code"], fontSize=8, leading=10),
        "q": ParagraphStyle("q", parent=base["Normal"], fontSize=9.5, leading=12, textColor=PRIMARY, spaceBefore=6, spaceAfter=2),
        "a": ParagraphStyle("a", parent=base["Normal"], fontSize=9, leading=12, alignment=TA_JUSTIFY, spaceAfter=4, leftIndent=8),
    }
    return s


def header_footer(canvas, doc, title_short: str):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(1.8 * cm, A4[1] - 1.2 * cm, title_short)
    canvas.drawRightString(A4[0] - 1.8 * cm, A4[1] - 1.2 * cm, "AG-One Crop Yield Project")
    canvas.setStrokeColor(ACCENT)
    canvas.line(1.8 * cm, A4[1] - 1.35 * cm, A4[0] - 1.8 * cm, A4[1] - 1.35 * cm)
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def p(text, style):
    return Paragraph(text.replace("\n", "<br/>"), style)


def simple_table(rows, col_widths=None):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def img(path: Path, width=16 * cm):
    if not path.exists():
        return Spacer(1, 1)
    # preserve aspect
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    height = width * (h / w)
    if height > 10 * cm:
        height = 10 * cm
        width = height * (w / h)
    return Image(str(path), width=width, height=height)


def bullets(items, style):
    return ListFlowable(
        [ListItem(Paragraph(i, style), leftIndent=8) for i in items],
        bulletType="bullet",
        start="•",
    )
