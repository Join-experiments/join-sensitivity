"""Draw the two supplier policies in Figure 1."""

from pathlib import Path
import reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

here = Path(__file__).resolve().parent
for face, file in [("Normal", "Vera.ttf"), ("Bold", "VeraBd.ttf")]:
    pdfmetrics.registerFont(TTFont(face, str(Path(reportlab.__file__).parent / "fonts" / file)))
ink = "#192F43"
teal = "#00766D"
rust = "#AE471A"
slate = "#485C6C"
pale = "#DAE2E6"


def text(x, y, s, size=7, color=ink, bold=False, align="left"):
    c.setFont("Bold" if bold else "Normal", size)
    c.setFillColor(HexColor(color))
    {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](
        x, y, s
    )


def line(x, y, X, Y, color=pale, width=0.45):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, y, X, Y)


def shape(x, y, col, square=False):
    c.setFillColor(HexColor(col))
    if square:
        c.rect(x - 1.85, y - 1.85, 3.7, 3.7, fill=1, stroke=0)
    else:
        c.circle(x, y, 2.1, fill=1, stroke=0)


c = Canvas(
    str(here.parent / "terminal.pdf"), pagesize=(241, 95), invariant=1, initialFontName="Normal"
)
c.setTitle("Distinct terminal rows under two domain policies")
for j, start in enumerate((0, 126)):
    color = [teal, rust][j]
    text(start, 86, ["Fresh b", "Listed b = {0}"][j], 8.4, color, True)
    text(start + 16, 72, "y", 7, ink, True, "center")
    text(start + 65, 72, "z", 7, ink, True, "center")
    text(start + 99, 72, "b", 7, ink, True, "center")
    text(start + 41, 72, "S", 6.6, slate, False, "center")
    text(start + 82, 72, "T", 6.6, slate, False, "center")
    yy = [61, 45, 29]
    for i, k in [(0, 0), (0, 1), (1, 0), (1, 2), (2, 0)]:
        line(start + 16, yy[i], start + 65, yy[k], slate, 0.75)
    for i in range(3):
        line(start + 65, yy[i if j else 0], start + 99, yy[0 if j else i], color, 1.35)
        shape(start + 16, yy[i], ink)
        shape(start + 65, yy[i], color if j or i == 0 else "#B4C0C8")
        if not j or i == 0:
            shape(start + 99, yy[i], color, True)
    text(start, 12, ["3 rows reinforce one z", "3 rows require three z"][j], 7, ink, True)
    text(start, 2, ["9 completions", "5 completions"][j], 7, slate)
line(117, 3, 117, 92)
c.save()
