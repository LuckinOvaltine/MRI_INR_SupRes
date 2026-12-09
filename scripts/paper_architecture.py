"""Draw the audited HCP-RDN adaptation diagram. Run after paper_architecture_audit.py."""
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import pymupdf

OUT = Path(__file__).resolve().parents[1] / "data/runs/paper_architecture_v1"
W, H = 1460, 870
INK, GRAY, LINE = "#152f43", "#42596c", "#4b6375"
FIXED = ("#edf2f7", "#415f80")
TAIL = ("#fff1e4", "#984721")
BOTH = ("#e3f5f1", "#006b61")
IO = ("#ffffff", "#526575")


def diagram(data):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'width="{W}" height="{H}" role="img" aria-labelledby="arssr-title arssr-desc" '
             'font-family="Arial, Helvetica, sans-serif">',
             '<title id="arssr-title">ArSSR with a residual dense encoder and two adaptation strategies</title>',
             '<desc id="arssr-desc">The encoder produces a grid of 128 features. A residual decoder maps '
             'sampled features and spatial coordinates to intensity. A1 updates the decoder. '
             'B1 also updates residual dense block 8, global fusion and the output convolution.</desc>',
             '<defs><marker id="end" markerWidth="8" markerHeight="8" refX="7.5" refY="4" '
             'orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0L8 4L0 8Z" fill="#4b6375"/></marker></defs>',
             '<rect width="100%" height="100%" fill="white"/>']
    add = parts.append

    def text(x, y, value, size=21, weight=400, color=INK, align="middle"):
        add(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" '
            f'font-size="{size}" text-anchor="{align}">{escape(value)}</text>')

    def path(d, arrow=True):
        mark = ' marker-end="url(#end)"' if arrow else ''
        add(f'<path d="{d}" stroke="{LINE}" stroke-width="2.3" fill="none"{mark}/>')

    def box(x, y, w, title, subtitle, theme=IO):
        fill, stroke = theme
        add(f'<rect x="{x}" y="{y-37}" width="{w}" height="74" rx="8" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        text(x+w/2, y-4, title, 21, 700, stroke)
        text(x+w/2, y+22, subtitle, 20)

    def plus(x, y):
        add(f'<circle cx="{x}" cy="{y}" r="18" fill="white" stroke="{LINE}" stroke-width="2"/>')
        text(x, y+9, "+", 29)

    def section(y, letter, label):
        text(24, y, letter, 27, 700, BOTH[1], "start")
        text(65, y, label, 27, 700, INK, "start")

    def rule(y):
        add(f'<path d="M24 {y}H1436" stroke="#c5d2da" stroke-width="1.7"/>')

    section(37, "A", "Residual dense encoder")
    for x, label, col in [(550, "Frozen in both", FIXED), (824, "Updated in B1 only", TAIL),
                          (1122, "Updated in A1 and B1", BOTH)]:
        add(f'<rect x="{x}" y="18" width="23" height="21" rx="3" stroke="{col[1]}" fill="{col[0]}" stroke-width="2"/>')
        text(x+34, 36, label, 21, 600, col[1], "start")
    y = 148
    text(22, y-3, "LR", 23, 700, INK, "start")
    text(22, y+22, "3D", 20, 400, GRAY, "start")
    box(96, y, 125, "Conv 1", "1 → 64", FIXED)
    box(254, y, 125, "Conv 2", "64 → 64", FIXED)
    box(412, y, 155, "RDB 1–7", "64 each", FIXED)
    box(600, y, 122, "RDB 8", "64", TAIL)
    box(755, y, 151, "Concat.", "8 × 64", IO)
    box(939, y, 168, "Global fusion", "512 → 64", TAIL)
    plus(1158, y)
    box(1210, y, 148, "Projection", "64 → 128", TAIL)
    text(1410, y+8, "F", 27, 700)
    for x, end in [(60,96),(221,254),(379,412),(567,600),(722,755),(906,939),
                   (1107,1140),(1176,1210),(1358,1391)]:
        path(f"M{x} {y}H{end}")
    path("M158 111V73H1158V130")
    path("M489 185V216H830V185")
    text(662, 242, "Outputs of blocks 1–7", 20, 400, GRAY)
    text(1432, 223, "F is defined on the LR grid", 20, 400, GRAY, "end")
    rule(262)

    section(302, "B", "Continuous coordinate decoding")
    text(1432, 302, "Each MLP stage has four linear layers with ReLU activations", 21, 400, GRAY, "end")
    y = 400
    box(25, y, 167, "Feature grid", "F", IO)
    box(233, y, 192, "Trilinear", "128 features")
    box(466, y, 178, "Concat.", "128 + 3 = 131")
    box(692, y, 218, "MLP stage 1", "131 → 256 × 3 → 131", BOTH)
    plus(963, y)
    box(1016, y, 218, "MLP stage 2", "131 → 256 × 3 → 1", BOTH)
    box(1275, y, 160, "Intensity", "I(q)")
    for x, end in [(192,233),(425,466),(644,692),(910,945),(981,1016),(1234,1275)]:
        path(f"M{x} {y}H{end}")
    path("M667 400V334H963V382")
    add(f'<circle cx="667" cy="400" r="4.2" fill="{LINE}"/>')
    text(25, 491, "Query q = (x, y, z)", 22, 700, INK, "start")
    path("M225 483H555V437")
    path("M329 483V437")
    add(f'<circle cx="329" cy="483" r="4.2" fill="{LINE}"/>')
    text(1432, 490, "One prediction per target voxel center", 21, 400, GRAY, "end")
    rule(518)
    section(558, "C", "Fine-tuning from the same HCP–RDN weights")
    text(1432, 558, f'{data["total"]:,} parameters in each model', 21, 400, GRAY, "end")
    columns = [26, 355, 664, 973, 1430]
    for j, label in enumerate(["Model", "Conv 1–2, RDB 1–7", "RDB 8, fusion, projection", "Decoder", "Trainable parameters"]):
        text(columns[j], 609, label, 21, 700, INK, ["start","middle","middle","middle","end"][j])
    rule(622)
    for i, name in enumerate(["Official", "A1", "B1"]):
        y = 656+i*51
        n = data.get(name, 0)
        text(26, y, name, 23, 700, INK, "start")
        text(355, y, "Frozen", 21, 400, FIXED[1])
        text(664, y, "Updated" if i==2 else "Frozen", 21, 700 if i==2 else 400, (TAIL if i==2 else FIXED)[1])
        text(973, y, "Updated" if i else "Frozen", 21, 700 if i else 400, (BOTH if i else FIXED)[1])
        text(1430, y, f'{n:,}  ({100*n/data["total"]:.1f}%)', 22, 600, INK, "end")
    rule(777)
    text(25, 813, "A1 and B1 use 96 IXI subjects, anisotropic box averaging, an L1 loss and 4,608 Adam updates.", 22, 400, INK, "start")
    text(25, 849, "Learning rates are 10⁻⁵ for the decoder and 10⁻⁶ for the unfrozen encoder layers in B1.", 22, 400, INK, "start")
    add("</svg>")
    return "\n".join(parts)


def main():
    svg = diagram(json.loads((OUT/"weights.json").read_text()))
    page = (f'<!doctype html><html lang="en"><meta charset="utf-8"><title>ArSSR adaptation</title>'
            f'<style>@page{{size:{W}px {H}px;margin:0}}body{{margin:0}}svg{{display:block}}'
            'main{overflow-x:auto}@media print{main{overflow:visible}}</style>'
            f'<main>{svg}</main></html>')
    (OUT/"adaptation.svg").write_text(svg, encoding="utf-8")
    (OUT/"adaptation.html").write_text(page, encoding="utf-8")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        t = Path(root)
        (t/"index.html").write_text(page, encoding="utf-8")
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        "--disable-background-networking", f"--user-data-dir={t/'profile'}",
                        f"--print-to-pdf={t/'fig.pdf'}", (t/"index.html").as_uri()],
                       cwd=t, timeout=45, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with pymupdf.open(t/"fig.pdf") as source, pymupdf.open() as doc:
            assert len(source)==1 and "Global fusion" in source[0].get_text()
            pg = doc.new_page(width=518.4, height=518.4*H/W)
            pg.show_pdf_page(pg.rect, source, 0)
            doc.save(OUT/"adaptation.pdf", garbage=4, deflate=True)
            for name, dpi in [("adaptation", 450), ("preview", 180)]:
                pg.get_pixmap(dpi=dpi).save(OUT/f"{name}.png")


if __name__ == "__main__":
    main()
