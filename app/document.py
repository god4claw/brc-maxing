from io import BytesIO
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, A5, letter
from reportlab.pdfgen.canvas import Canvas
from .ink import W, H
from . import lettering

INKS = {"blue": "#1d409f", "black": "#15171c", "purple": "#6943b8", "green": "#147468"}


SIZES = {"a4": A4, "a5": A5, "letter": letter}


def pdf(
    pages, ink="blue", paper="grid", outlines=False, size="auto", *, pen_width=None
):
    """Fit the same strokes to the selected sheet, preserving the aspect ratio."""
    native = letter if outlines else A4
    target = native if size == "auto" else SIZES[size]
    scale = min(target[0] / native[0], target[1] / native[1])
    out = BytesIO()
    canvas = Canvas(out, pagesize=target, pageCompression=1)
    canvas.setTitle("BRS Maxing")
    for page in pages:
        canvas.translate(
            (target[0] - scale * native[0]) / 2, (target[1] - scale * native[1]) / 2
        )
        canvas.scale(scale, scale)
        # Clip ruling lines to the original sheet, including when it has margins.
        clip = canvas.beginPath()
        clip.rect(0, 0, *native)
        canvas.clipPath(clip, stroke=0)
        if outlines:
            canvas.translate(0, letter[1])
            canvas.scale(letter[0] / lettering.W, -letter[1] / lettering.H)
            canvas.setStrokeColor(
                HexColor("#c8d6ed" if pen_width is not None else "#aec0ca")
            )
            canvas.setLineWidth(0.47)
            if paper != "plain":
                for i in range(57):
                    y = i * lettering.GRID * (1 if paper == "grid" else 2)
                    canvas.line(0, y, lettering.W, y)
                if paper == "grid":
                    for i in range(44):
                        x = i * lettering.GRID + 1
                        canvas.line(x, 0, x, lettering.H)
            if pen_width is not None:
                canvas.setStrokeColor(HexColor(INKS[ink]))
                canvas.setLineWidth(pen_width)
                canvas.setLineCap(1)
                canvas.setLineJoin(1)
                path = canvas.beginPath()
                for points in page:
                    path.moveTo(*points[0])
                    for point in points[1:] or points:
                        path.lineTo(*point)
                canvas.drawPath(path, stroke=1, fill=0)
                canvas.showPage()
                continue
            canvas.setFillColor(HexColor(INKS[ink]))
            path = canvas.beginPath()
            for points in page:
                path.moveTo(*points[0])
                for point in points[1:]:
                    path.lineTo(*point)
                path.close()
            canvas.drawPath(path, stroke=0, fill=1, fillMode=1)
            canvas.showPage()
            continue
        canvas.translate(0, A4[1])
        canvas.scale(A4[0] / W, -A4[1] / H)
        if paper != "plain":
            canvas.setStrokeColor(HexColor("#c1d9f0"))
            canvas.setLineWidth(1)
            for y in range(0, H, 32 if paper == "grid" else 48):
                canvas.line(0, y, W, y)
            if paper == "grid":
                for x in range(0, W, 32):
                    canvas.line(x, 0, x, H)
            canvas.setStrokeColor(HexColor("#ee989e"))
            canvas.setLineWidth(1.7)
            canvas.line(96, 0, 96, H)
        canvas.setLineWidth(3.05)
        canvas.setLineCap(1)
        canvas.setLineJoin(1)
        canvas.setStrokeColor(HexColor(INKS[ink]))
        path = canvas.beginPath()
        for points in page:
            path.moveTo(*points[0])
            for point in points[1:] or points:
                path.lineTo(*point)
        canvas.drawPath(path)
        canvas.showPage()
    canvas.save()
    return out.getvalue()
