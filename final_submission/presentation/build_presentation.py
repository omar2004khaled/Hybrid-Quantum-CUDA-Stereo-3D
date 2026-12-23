"""Build the 20-slide Academic PowerPoint Presentation & Speaker Script.

Outputs:
  - final_submission/presentation/final_presentation.pptx
  - final_submission/presentation/presentation_script.md
  - final_submission/presentation/verify_pptx_report.json (structural & aspect-ratio QA)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Paths
ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "final_submission" / "report" / "figures"
OUT_DIR = ROOT / "final_submission" / "presentation"
EQ_DIR = OUT_DIR / "_eq_assets"
PPTX_PATH = OUT_DIR / "final_presentation.pptx"
SCRIPT_PATH = OUT_DIR / "presentation_script.md"

# Slide dimensions (16:9 widescreen)
SLIDE_W = 13.333
SLIDE_H = 7.5

# Refined Academic Engineering Palette
NAVY = RGBColor(0x16, 0x2B, 0x4D)
DARK_NAVY = RGBColor(0x0E, 0x1E, 0x38)
TEAL = RGBColor(0x1B, 0x6B, 0x63)
ACCENT_BLUE = RGBColor(0x2B, 0x5B, 0x9E)
AMBER = RGBColor(0xB4, 0x53, 0x09)
CRIMSON = RGBColor(0xB9, 0x1C, 0x1C)
SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
SLATE_MID = RGBColor(0x47, 0x55, 0x69)
SLATE_LIGHT = RGBColor(0x94, 0xA3, 0xB8)
BG_CANVAS = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
TINT_BLUE = RGBColor(0xEE, 0xF4, 0xFA)
TINT_TEAL = RGBColor(0xEC, 0xFD, 0xF5)
TINT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)

FONT_HEAD = "Segoe UI"
FONT_BODY = "Segoe UI"


def render_equation_png(tex: str, out_path: Path, fontsize: int = 18, color: str = "#162B4D", bg: str = "#EEF4FA") -> Path:
    """Render a crisp transparent/tinted LaTeX math expression as a high-DPI PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8.0, 1.0), dpi=320)
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(bg)
    ax.axis("off")
    ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fontsize, color=color, usetex=False)
    fig.savefig(out_path, dpi=320, bbox_inches="tight", pad_inches=0.08, facecolor=bg)
    plt.close(fig)
    return out_path


def set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color: RGBColor | None = None,
             line_color: RGBColor | None = None, line_pt: float = 0.75, rounded: bool = False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(slide, x, y, w, h, text: str, font_size: float = 13,
                bold: bool = False, italic: bool = False, color: RGBColor = SLATE_DARK,
                align=PP_ALIGN.LEFT, font_name: str = FONT_BODY, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items: Sequence[tuple[str, str] | str],
                font_size: float = 12.5, space_after: float = 5.5,
                bullet_color: RGBColor = TEAL, text_color: RGBColor = SLATE_DARK,
                bullet_prefix: str = "• "):
    """Add crisp, well-spaced bullet items. Tuple (lead, rest) bolds the lead phrase."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.12

        if bullet_prefix:
            r_bul = p.add_run()
            r_bul.text = bullet_prefix
            r_bul.font.name = FONT_BODY
            r_bul.font.size = Pt(font_size)
            r_bul.font.bold = True
            r_bul.font.color.rgb = bullet_color

        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_BODY
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY

            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT_BODY
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = text_color
        else:
            r1 = p.add_run()
            r1.text = item
            r1.font.name = FONT_BODY
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = text_color
    return tb


def add_image_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float,
                  border_color: RGBColor | None = None):
    """Embed image strictly preserving native aspect ratio, centered inside (x, y, max_w, max_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ar = iw / ih
    box_ar = max_w / max_h
    if ar > box_ar:
        w = max_w
        h = w / ar
    else:
        h = max_h
        w = h * ar
    px = x + (max_w - w) / 2.0
    py = y + (max_h - h) / 2.0
    if border_color is not None:
        add_rect(slide, px - 0.03, py - 0.03, w + 0.06, h + 0.06, fill_color=WHITE, line_color=border_color, line_pt=0.75)
    pic = slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))
    return pic, (px, py, w, h)


def add_header_footer(slide, slide_num: int, total_slides: int, kicker: str, title: str, subtitle: str = "") -> None:
    set_slide_bg(slide, BG_CANVAS)
    # Top accent strip
    add_rect(slide, 0, 0, SLIDE_W, 0.08, fill_color=NAVY)
    add_rect(slide, 0, 0, 2.8, 0.08, fill_color=TEAL)

    # Kicker & Title
    add_textbox(slide, 0.55, 0.16, 10.5, 0.24, kicker.upper(), font_size=9.5, bold=True, color=TEAL)
    add_textbox(slide, 0.55, 0.37, 12.2, 0.44, title, font_size=22.5, bold=True, color=NAVY, font_name=FONT_HEAD)
    if subtitle:
        add_textbox(slide, 0.55, 0.80, 12.2, 0.28, subtitle, font_size=11.5, italic=False, color=SLATE_MID)
        rule_y = 1.12
    else:
        rule_y = 0.88
    add_rect(slide, 0.55, rule_y, SLIDE_W - 1.10, 0.018, fill_color=CARD_BORDER)

    # Clean Footer
    add_rect(slide, 0.55, 7.10, SLIDE_W - 1.10, 0.012, fill_color=CARD_BORDER)
    add_textbox(
        slide, 0.55, 7.14, 9.8, 0.28,
        "Hybrid Quantum–CUDA Stereo 3D Reconstruction  |  Omar Khaled Hussein (22010962)  |  Alexandria University",
        font_size=8.8, color=SLATE_MID,
    )
    add_textbox(
        slide, 11.4, 7.14, 1.38, 0.28,
        f"{slide_num} / {total_slides}",
        font_size=9.2, bold=True, color=NAVY, align=PP_ALIGN.RIGHT,
    )


def add_card(slide, x, y, w, h, title: str | None = None, fill: RGBColor = WHITE,
             border: RGBColor = CARD_BORDER, accent_top: RGBColor | None = None):
    add_rect(slide, x, y, w, h, fill_color=fill, line_color=border, line_pt=0.8, rounded=True)
    if accent_top is not None:
        add_rect(slide, x + 0.02, y + 0.02, w - 0.04, 0.06, fill_color=accent_top)
    if title:
        add_textbox(slide, x + 0.16, y + 0.13, w - 0.32, 0.32, title, font_size=13.0, bold=True, color=NAVY)


def add_kpi_tile(slide, x, y, w, h, value: str, label: str, sub: str = "", accent: RGBColor = TEAL):
    add_rect(slide, x, y, w, h, fill_color=WHITE, line_color=CARD_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, x, y + 0.08, 0.07, h - 0.16, fill_color=accent)
    add_textbox(slide, x + 0.16, y + 0.08, w - 0.24, 0.42, value, font_size=21, bold=True, color=accent)
    add_textbox(slide, x + 0.16, y + 0.50, w - 0.24, 0.26, label, font_size=10.5, bold=True, color=NAVY)
    if sub:
        add_textbox(slide, x + 0.16, y + 0.74, w - 0.24, 0.24, sub, font_size=9.0, color=SLATE_MID)


def add_styled_table(slide, x, y, w, h, headers: Sequence[str], rows: Sequence[Sequence[str]],
                     col_widths: Sequence[float] | None = None, font_size: float = 10.2,
                     highlight_cols: set[int] | None = None, highlight_rows: set[int] | None = None):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    if col_widths is not None:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    # Header row
    for j, h_text in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_BODY
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Body rows
    for i, row in enumerate(rows):
        is_hi_row = highlight_rows is not None and i in highlight_rows
        bg = TINT_TEAL if is_hi_row else (WHITE if i % 2 == 0 else ROW_ALT)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_BODY
            r.font.size = Pt(font_size)
            is_bold = (j == 0) or is_hi_row or (highlight_cols is not None and j in highlight_cols)
            r.font.bold = is_bold
            r.font.color.rgb = TEAL if (highlight_cols is not None and j in highlight_cols) else (NAVY if j == 0 else SLATE_DARK)
    return tbl_shape


def set_notes(slide, notes_text: str, script_log: list[tuple[int, str, str]], slide_num: int, title: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = notes_text.strip()
    script_log.append((slide_num, title, notes_text.strip()))


def build_presentation() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EQ_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-render crisp math equation graphics
    eq_mrf = render_equation_png(
        r"$E(D) = \sum_{p \in \Omega} C(p, D_p) + \lambda \sum_{(p,q)\in \mathcal{N}_4} w_{pq}\,\rho(D_p - D_q)$",
        EQ_DIR / "eq_mrf.png", fontsize=17, color="#162B4D", bg="#EEF4FA",
    )
    eq_depth = render_equation_png(
        r"$Z = \frac{B \cdot f_x}{d + d_{\mathrm{offs}}}, \quad X = \frac{(x - c_{x0})Z}{f_x}, \quad Y = \frac{(y - c_{y0})Z}{f_y}$",
        EQ_DIR / "eq_depth.png", fontsize=16, color="#162B4D", bg="#EEF4FA",
    )
    eq_qubo = render_equation_png(
        r"$D_r(x_r) = (1-x_r)d_r^{(0)} + x_r d_r^{(1)} \;\Longrightarrow\; H_C = E_0 I + \sum_i h_i Z_i + \sum_{(i,j)} J_{ij} Z_i Z_j$",
        EQ_DIR / "eq_qubo.png", fontsize=15, color="#162B4D", bg="#ECFAF5",
    )

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]
    total = 20
    script_log: list[tuple[int, str, str]] = []

    # =========================================================================
    # SLIDE 1: TITLE & AUTHOR INFORMATION
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, DARK_NAVY)
    add_rect(s1, 0, 0, 0.28, SLIDE_H, fill_color=TEAL)
    add_rect(s1, 0.28, 0, 0.06, SLIDE_H, fill_color=ACCENT_BLUE)

    # Subtle right visual showcase panel
    add_rect(s1, 8.25, 0.72, 4.55, 6.06, fill_color=RGBColor(0x16, 0x2B, 0x4D), line_color=RGBColor(0x33, 0x4E, 0x7A), line_pt=1.0, rounded=True)
    add_textbox(s1, 8.42, 0.86, 4.2, 0.30, "LIVE IBM KINGSTON (156q) 3D OUTPUTS", font_size=9.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_image_fit(s1, FIG_DIR / "Adirondack_v2_IBM_QPU_4views.png", 8.40, 1.22, 4.25, 2.55)
    add_image_fit(s1, FIG_DIR / "Motorcycle_v2_IBM_QPU_4views.png", 8.40, 3.88, 4.25, 2.55)
    add_textbox(s1, 8.42, 6.46, 4.2, 0.24, "Adirondack (96.4% F@50mm) & Motorcycle (95.5% F@50mm)", font_size=8.6, color=SLATE_LIGHT, align=PP_ALIGN.CENTER)

    # University / Department Header
    add_textbox(s1, 0.78, 0.78, 7.2, 0.30, "ALEXANDRIA UNIVERSITY  •  FACULTY OF ENGINEERING", font_size=11.0, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_textbox(s1, 0.78, 1.08, 7.2, 0.28, "Department of Computer and Systems Engineering", font_size=11.0, color=SLATE_LIGHT)
    add_rect(s1, 0.78, 1.48, 2.4, 0.04, fill_color=TEAL)

    # Main Title
    add_textbox(s1, 0.78, 1.78, 7.2, 1.45, "Hybrid Quantum–CUDA\nStereo 3D Reconstruction", font_size=36, bold=True, color=WHITE, font_name=FONT_HEAD)
    add_textbox(
        s1, 0.78, 3.35, 7.1, 0.85,
        "Gate-Based QAOA on Real IBM Quantum Hardware (ibm_kingston)\nCombined with Native NVIDIA CUDA Acceleration Across Middlebury 2014",
        font_size=13.5, color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    # Author Metadata Block
    add_rect(s1, 0.78, 4.55, 7.0, 2.15, fill_color=RGBColor(0x16, 0x2B, 0x4D), line_color=RGBColor(0x2D, 0x4A, 0x77), line_pt=0.9, rounded=True)
    add_textbox(s1, 1.00, 4.72, 6.6, 0.35, "Omar Khaled Hussein", font_size=18, bold=True, color=WHITE)
    add_textbox(s1, 1.00, 5.10, 6.6, 0.28, "Student ID: 22010962  |  Computer and Systems Engineering", font_size=11.5, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_textbox(s1, 1.00, 5.52, 6.6, 0.26, "Supervisor: [Supervisor Name]   •   Term: [Course Code / Academic Year]", font_size=10.2, color=SLATE_LIGHT)
    add_textbox(s1, 1.00, 5.84, 6.6, 0.26, "Date: [Submission Date]   •   58/58 Verified Live IBM QPU Jobs", font_size=10.2, color=SLATE_LIGHT)
    add_textbox(s1, 1.00, 6.22, 6.6, 0.26, "CPU StereoSGBM  •  CUDA RTX 3060 (sm_86)  •  IBM Heron R2 (156 Qubits)", font_size=9.5, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))

    set_notes(s1, """Welcome everyone. My name is Omar Khaled Hussein, Student ID 22010962, from the Department of Computer and Systems Engineering, Faculty of Engineering, Alexandria University. Today I am presenting my research project: Hybrid Quantum–CUDA Stereo 3D Reconstruction. This project investigates whether a real gate-based superconducting quantum processor—specifically IBM's 156-qubit Heron processor ibm_kingston—can work together with native NVIDIA CUDA GPU kernels to solve dense two-view stereo matching and produce calibrated, recognizable 3D reconstructions like the two real-QPU models shown on the right. Every number we present today has been independently audited against live IBM Quantum job logs and raw Middlebury 2014 ground truth.""", script_log, 1, "Title & Author Information")

    # =========================================================================
    # SLIDE 2: RESEARCH MOTIVATION
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(s2, 2, total, "01 • Motivation", "Why Combine Native CUDA GPUs with Gate-Based Quantum Optimization?",
                      "Stereo 3D reconstruction splits naturally into massive pixel parallelism (GPU) and NP-hard global inference (QPU).")

    add_card(s2, 0.55, 1.32, 3.88, 4.35, "1. Why Stereo 3D Matters", accent_top=NAVY)
    add_bullets(s2, 0.72, 1.82, 3.55, 3.65, [
        ("Passive Metric Depth: ", "Two calibrated cameras recover 3D scene geometry without expensive LiDAR or active emitters."),
        ("Broad Engineering Impact: ", "Core perception primitive for robotics, autonomous vehicles, inspection, and 3D mapping."),
        ("Real-World Difficulty: ", "Flat textureless walls, sharp silhouettes, and half-occluded strips break simple local matching."),
    ], font_size=12.2, space_after=8)

    add_card(s2, 4.72, 1.32, 3.88, 4.35, "2. The Dual Bottleneck", accent_top=ACCENT_BLUE)
    add_bullets(s2, 4.89, 1.82, 3.55, 3.65, [
        ("Data-Parallel Cost Volume: ", "720×490 images × 80 disparities = ~28M hypotheses per view (~4 s on CPU; ~11 ms on GPU)."),
        ("NP-Hard Global MRF: ", "Discontinuity-preserving smoothness makes exact global multi-label inference NP-hard."),
        ("Non-Submodular Moves: ", "Real stereo fusion moves contain negative quadratic couplings unsolvable by exact graph cuts."),
    ], font_size=12.2, space_after=8)

    add_card(s2, 8.89, 1.32, 3.88, 4.35, "3. Why Hybrid CUDA + QPU?", accent_top=TEAL)
    add_bullets(s2, 9.06, 1.82, 3.55, 3.65, [
        ("NISQ Reality Check: ", "156-qubit QPUs cannot hold megapixel images—GPUs must handle dense pixel descriptors."),
        ("Gate-Based QAOA: ", "Superconducting QPUs natively sample binary combinatorial QUBO energy landscapes."),
        ("Research Gap: ", "Prior work used annealers on tiny patches or simulators—we test full scenes on live ibm_kingston."),
    ], font_size=12.2, space_after=8)

    add_rect(s2, 0.55, 5.90, 12.22, 0.96, fill_color=TINT_BLUE, line_color=ACCENT_BLUE, line_pt=0.9, rounded=True)
    add_textbox(s2, 0.78, 6.00, 11.8, 0.26, "SCIENTIFIC POSTURE — ZERO HYPE, EMPIRICAL MEASUREMENT", font_size=10.0, bold=True, color=TEAL)
    add_textbox(s2, 0.78, 6.26, 11.8, 0.50, "We do not assume quantum advantage. We measure real QPU optimization quality, 3D geometry, and full wall-clock latency fairly against CPU StereoSGBM, Native CUDA SGM, and identical-QUBO Classical Simulated Annealing.", font_size=12.0, color=NAVY)

    set_notes(s2, """Why combine GPUs and quantum processors for stereo 3D reconstruction? Dense stereo vision has two very different computational bottlenecks. First, evaluating matching costs across 28 million pixel-disparity pairs is embarrassingly parallel—something an NVIDIA CUDA GPU crushes in milliseconds. Second, enforcing global 3D smoothness without blurring sharp object edges is an NP-hard Markov Random Field combinatorial problem. Today's 156-qubit quantum processors cannot store megapixel images, so putting the entire pipeline on a QPU is impossible. Instead, we let CUDA do what GPUs do best, and ask whether real gate-based QAOA on IBM hardware can genuinely solve the hard combinatorial optimization core. Crucially, our posture is strictly scientific: we test honestly rather than assuming quantum advantage.""", script_log, 2, "Research Motivation")

    # =========================================================================
    # SLIDE 3: PROBLEM DEFINITION
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, 3, total, "02 • Problem Definition", "Central Research Question & Unified Stereo MRF Objective",
                      "All classical and quantum methods are benchmarked around a single discontinuity-preserving energy objective.")

    add_rect(s3, 0.55, 1.32, 12.22, 1.15, fill_color=NAVY, rounded=True)
    add_textbox(s3, 0.80, 1.44, 11.7, 0.25, "CENTRAL RESEARCH QUESTION", font_size=9.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_textbox(
        s3, 0.80, 1.72, 11.7, 0.65,
        "Can QAOA executing on a real gate-based IBM quantum processor meaningfully contribute to stereo disparity optimization, and how do its accuracy, 3D quality, and runtime compare fairly with classical CPU, CUDA, and SA?",
        font_size=14.0, bold=True, color=WHITE,
    )

    add_card(s3, 0.55, 2.66, 7.15, 4.18, "Unified Discontinuity-Preserving MRF Energy", accent_top=TEAL)
    add_image_fit(s3, eq_mrf, 0.72, 3.12, 6.80, 0.95)
    add_bullets(s3, 0.74, 4.20, 6.75, 2.50, [
        ("Data Term C(p, Dp): ", "CUDA AD-Census + horizontal Sobel gradient cost with bilateral aggregation (weighted by LRC reliability u_r)."),
        ("Edge Weight w_pq: ", "exp(−||I_p − I_q|| / σ_c) relaxes smoothing across sharp object silhouettes."),
        ("Truncated Huber ρ(Δ): ", "Quadratic for |Δ| ≤ 2 px (smooth slanted surfaces), linear above, capped at τ_s = 10 px to preserve depth jumps."),
    ], font_size=12.0, space_after=6.5)

    add_card(s3, 7.95, 2.66, 4.82, 4.18, "Four Strict Scientific Criteria", accent_top=AMBER)
    add_bullets(s3, 8.12, 3.16, 4.48, 3.55, [
        ("Full-Scene Participation: ", "100% of optimization graph regions execute on real IBM QPU—zero silent simulator fallback."),
        ("Two Fair Benchmarks: ", "(1) Practical end-to-end system vs. CUDA/CPU; (2) Controlled same-QUBO vs. SA/Ideal/Noisy."),
        ("Exact Scope Clarity: ", "Distinguish 1,073 superpixel variables from ~350,000 image pixels."),
        ("Auditable Evidence: ", "Bit-for-bit verification of live IBM job counts, RU billing, and raw Middlebury GT."),
    ], font_size=11.8, space_after=8)

    set_notes(s3, """Here is our precise problem formulation. We define one common stereo energy functional balancing the photometric matching cost C against an edge-aware, truncated Huber smoothness penalty. The edge weight w_pq prevents smoothing across color boundaries, while the truncated cap lets foreground objects detach cleanly from distant walls. To keep the study scientifically honest, we enforce four strict rules: full-scene hardware participation with no hidden simulator substitution, both end-to-end and controlled same-QUBO comparisons, crystal-clear distinction between superpixel variables and raw image pixels, and bit-for-bit verification of every IBM job and ground-truth metric.""", script_log, 3, "Problem Definition")

    # =========================================================================
    # SLIDE 4: STEREO VISION FUNDAMENTALS
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, 4, total, "03 • Stereo Fundamentals", "Calibrated Epipolar Geometry, Disparity & Metric 3D Triangulation",
                      "Rectified binocular pairs collapse 2D correspondence to a 1D scanline search along horizontal rows.")

    add_card(s4, 0.55, 1.32, 6.20, 5.52, "From Stereo Images to Calibrated 3D Coordinates", accent_top=NAVY)
    add_image_fit(s4, eq_depth, 0.72, 1.80, 5.86, 0.90)
    add_bullets(s4, 0.74, 2.86, 5.82, 3.85, [
        ("Epipolar Rectification: ", "Aligns left/right scanlines (verified median |Δy| = 0.057–0.142 px across all 4 Middlebury scenes)."),
        ("Disparity d = x_L − x_R: ", "Closer objects shift further horizontally; search range D = 80 px at working width W = 720 px."),
        ("AD-Census Matching Cost: ", "Combines RGB Absolute Difference, 9×7 62-bit Census Hamming distance (illumination invariant), and Sobel_x."),
        ("Quadratic Depth Sensitivity: ", "ΔZ ≈ −(Z² / Bf_x) Δd → small disparity errors at far range distort geometry; left-border pixels (x < d) are unseen in right view."),
    ], font_size=11.8, space_after=7.5)

    add_card(s4, 6.98, 1.32, 5.79, 5.52, "Verified Example: Motorcycle Stereo Pair & Ground Truth", accent_top=TEAL)
    add_image_fit(s4, FIG_DIR / "Motorcycle_6way_depth_comparison.png", 7.12, 1.78, 5.50, 3.85, border_color=CARD_BORDER)
    add_textbox(
        s4, 7.14, 5.76, 5.46, 0.96,
        "Baseline B = 0.193 m, f_x = 966.8 px, depth span 2.17–4.81 m (97.2% GT coverage). Notice how local ambiguity in dark floor/background regions requires global spatial consistency to recover clean metric depth.",
        font_size=10.6, color=SLATE_MID,
    )

    set_notes(s4, """For colleagues outside computer vision, here is the geometry in thirty seconds. Because the left and right cameras are horizontally rectified—verified to better than 0.14 pixels vertically on all four scenes—any 3D point appears on the same row in both images, shifted horizontally by disparity d. From disparity, focal length f_x, and baseline B, triangulation immediately gives metric 3D coordinates X, Y, Z. To match pixels robustly under real lighting variations, we use Mei's AD-Census cost combining color difference, a 62-bit local intensity ordering transform called Census, and horizontal gradient. Notice also that depth error grows quadratically with distance, and pixels on the far-left edge where x is smaller than the true disparity are physically invisible to the right camera—an important detail we will revisit later.""", script_log, 4, "Stereo Vision Fundamentals")

    # =========================================================================
    # SLIDE 5: PROPOSED HYBRID ARCHITECTURE
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, 5, total, "04 • System Architecture", "Three-Tier Hybrid CPU – CUDA GPU – IBM Quantum Pipeline",
                      "Strict separation of hardware tiers: CUDA SGM is isolated to Baseline B and never leaks into the quantum branch.")

    add_image_fit(s5, FIG_DIR / "fig_architecture.png", 0.55, 1.24, 12.22, 4.72, border_color=CARD_BORDER)

    add_kpi_tile(s5, 0.55, 6.06, 3.88, 0.92, "Host CPU (i7-12700H)", "Superpixels, Angles & Meshing", "SLIC (221→1,073), analytical p=1, Open3D", accent=NAVY)
    add_kpi_tile(s5, 4.72, 6.06, 3.88, 0.92, "CUDA RTX 3060 (sm_86)", "Dense Local Pixel Costs", "Dual AD-Census (21 ms), ±4 px refine, 3D proj", accent=TEAL)
    add_kpi_tile(s5, 8.89, 6.06, 3.88, 0.92, "IBM ibm_kingston (156q)", "Global Superpixel MRF", "138 × 25q tiles / scene (100% graph coverage)", accent=ACCENT_BLUE)

    set_notes(s5, """This diagram shows our complete three-tier heterogeneous architecture. On top, the Intel Core i7 CPU handles calibrated input, two-scale edge-aligned SLIC superpixels, analytical p=1 QAOA angle calculation, and Open3D surface meshing. In the middle, our RTX 3060 GPU runs native CUDA kernels to compute the heavy dual-view AD-Census cost volumes in 21 milliseconds. Crucially, notice that Baseline B—our classical CUDA 8-direction SGM—is completely isolated and NEVER feeds into the hybrid quantum branch. At the bottom, the real 156-qubit IBM processor ibm_kingston receives purely local CUDA costs packaged as 25-qubit Fusion-Move QUBOs, performs 100% of the global MRF discrete inference across 138 overlapping tiles per scene, and returns measured bitstrings for identical surface recovery.""", script_log, 5, "Proposed Hybrid Architecture")

    # =========================================================================
    # SLIDE 6: CLASSICAL CUDA STEREO PIPELINE
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, 6, total, "05 • Native CUDA Implementation", "Nine Custom sm_86 Kernels on NVIDIA GeForce RTX 3060",
                      "Compiled with nvcc 13.5 + MSVC 2022 into stereo_cuda.dll; verified bit-tight against pure CPU reference.")

    add_styled_table(
        s6, 0.55, 1.32, 7.85, 4.55,
        ["CUDA Kernel Group", "Launch Geometry", "CUDA SGM", "Hybrid QPU"],
        [
            ["k_bgr_to_gray, k_sobel_x", "2D (16×16)", "Yes", "Yes"],
            ["k_census_9x7 (62-bit uint64)", "2D (16×16)", "Yes", "Yes"],
            ["k_ad_census_cost (__popcll, __expf)", "2D (16×16)", "Yes", "Yes"],
            ["k_bilateral_agg_horiz / _vert", "3D (D, W, H)", "Yes", "Yes"],
            ["k_sgm_direction (8 paths, smem)", "1D scanlines, 128t", "Yes (Only)", "No (Isolated)"],
            ["k_wta_subpixel, k_lrc, k_fill_bg", "2D (16×16)", "Yes", "No"],
            ["k_aggregate_region_costs (atomic)", "2D / 1D", "No", "Yes"],
            ["k_guided_narrow_band + joint bilat.", "2D (16×16)", "Joint only", "Yes (±4 px)"],
            ["k_backproject_3d (metric XYZ)", "2D (16×16)", "Yes", "Yes"],
        ],
        col_widths=[3.25, 1.85, 1.35, 1.40], font_size=9.8, highlight_cols={2},
    )

    add_card(s6, 8.62, 1.32, 4.15, 5.52, "Verified GPU Execution Proofs", accent_top=TEAL)
    add_bullets(s6, 8.78, 1.82, 3.85, 4.85, [
        ("Live NVML Telemetry: ", "82.7% mean / 87.0% peak SM utilization across 150 samples during sustained 20-rep burst."),
        ("Strict VRAM Efficiency: ", "226–231 MB (dual cost volume) and 340–348 MB (full 8-dir SGM) — < 6% of 6,144 MB VRAM."),
        ("CPU Numerical Parity: ", "3.5×10⁻⁸ to 1.1×10⁻⁷ mean abs diff over ~28M cost entries across all 4 scenes."),
        ("Synchronized Timing: ", "Explicit cudaEventRecord + cudaEventSynchronize barriers; PCIe transfers timed separately."),
        ("Hybrid GPU Footprint: ", "~22 ms pure GPU kernels + ~85 ms PCIe + ~210 ms NumPy LRC wrapper."),
    ], font_size=11.3, space_after=8)

    add_rect(s6, 0.55, 6.02, 7.85, 0.82, fill_color=TINT_TEAL, line_color=TEAL, line_pt=0.8, rounded=True)
    add_textbox(s6, 0.72, 6.13, 7.50, 0.60, "Hardware Detail: k_census_9x7 packs 62 comparisons into one uint64 register so k_ad_census_cost computes Hamming distance in a single __popcll instruction, while k_sgm_direction uses 1 KiB shared-memory tree reductions per scanline.", font_size=10.5, color=NAVY)

    set_notes(s6, """To ensure genuine GPU acceleration rather than CPU wrappers labeled as CUDA, we wrote 1,065 lines of native CUDA C++ targeting Compute Capability 8.6 on our RTX 3060 Laptop GPU. All nine kernel groups are summarized on the left. Two design points matter most: first, the 9×7 Census transform packs 62 bits into a single 64-bit register so Hamming distance executes in one hardware popcount instruction; second, the 8-direction SGM dynamic programming kernel runs exclusively in the classical CUDA baseline and is strictly off-limits to the hybrid quantum pipeline. Independent verification confirmed 10⁻⁷ numerical parity against a pure CPU reference, less than 350 megabytes of VRAM usage, and 87% peak live SM utilization via NVML.""", script_log, 6, "Classical CUDA Stereo Pipeline")

    # =========================================================================
    # SLIDE 7: QUANTUM OPTIMIZATION FORMULATION
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, 7, total, "06 • Quantum Formulation", "Zero-Penalty Binary Fusion-Move QUBO → Exact Ising Mapping",
                      "Eliminates quadratic one-hot constraint penalties so 100.0% of measured hardware bitstrings are valid.")

    add_image_fit(s7, eq_qubo, 0.55, 1.24, 12.22, 0.72)
    add_image_fit(s7, FIG_DIR / "fig_qubo_and_hierarchy.png", 0.55, 2.02, 12.22, 3.45, border_color=CARD_BORDER)

    add_styled_table(
        s7, 0.55, 5.58, 7.25, 1.35,
        ["2×2 Real Patch Encoding", "Qubits", "ZZ Edges", "ISA 2Q Gates", "Feasible (Heron Noise)"],
        [
            ["One-Hot (K=3 labels, penalty α)", "12", "48", "86", "17.3% (82.7% invalid)"],
            ["Binary Fusion-Move (Ours, zero penalty)", "4", "4", "8", "100.0% (0% invalid)"],
        ],
        col_widths=[2.95, 0.85, 0.95, 1.05, 1.45], font_size=9.5, highlight_rows={1},
    )

    add_card(s7, 8.00, 5.58, 4.77, 1.35, fill=TINT_BLUE, border=ACCENT_BLUE)
    add_bullets(s7, 8.12, 5.66, 4.55, 1.22, [
        ("Exact Math Proof: ", "|E_QUBO − E_Ising| = 2.7×10⁻¹⁵; analytical p=1 = Statevector to 4.4×10⁻¹⁵."),
        ("Genuinely NP-Hard: ", "70%–78% of stereo edges are non-submodular (Q_ij < 0) — unsolvable by graph cuts."),
    ], font_size=10.3, space_after=4)

    set_notes(s7, """How do we map stereo matching onto a noisy superconducting quantum processor without wasting qubits? Earlier quantum-stereo papers used one-hot encoding, assigning one qubit per disparity label plus heavy penalty terms. On a tiny 2×2 patch with just 3 labels, we verified that one-hot encoding needs 86 two-qubit gates and loses 82.7% of shots to invalid constraint violations under Heron noise! Instead, we adopt Lempitsky's Binary Fusion Move: each superpixel uses just one qubit x_r choosing between two complete candidate disparity maps. Every bitstring is 100% feasible with zero penalty terms, exterior neighbors inject exact boundary magnetic fields, and 70% to 78% of stereo tile edges are genuinely non-submodular. Exact spin substitution maps each 5×5 tile to a 25-qubit Ising Hamiltonian verified to machine precision (10⁻¹⁵).""", script_log, 7, "Quantum Optimization Formulation")

    # =========================================================================
    # SLIDE 8: QAOA CIRCUIT & IBM HARDWARE
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, 8, total, "07 • QAOA & Real QPU", "Analytical p=1 QAOA, Heron R2 Scaling Frontier & Live ibm_kingston Proof",
                      "Closed-form p=1 angle optimization eliminates costly cloud variational loops; 5×5 (25q) tiles stay inside Heron's high-fidelity regime.")

    add_image_fit(s8, FIG_DIR / "fig_qaoa_circuit_and_heron.png", 0.55, 1.26, 12.22, 4.30, border_color=CARD_BORDER)

    add_kpi_tile(s8, 0.55, 5.72, 2.90, 1.18, "58 / 58 DONE", "Live Verified Jobs", "ibm_kingston (simulator=False)", accent=TEAL)
    add_kpi_tile(s8, 3.66, 5.72, 2.90, 1.18, "578 / 578 PUBs", "100% Bit-Exact Match", "591,360 verified real QPU shots", accent=NAVY)
    add_kpi_tile(s8, 6.77, 5.72, 2.90, 1.18, "12.1 – 16.2", "Mean ISA 2Q Depth", "41–58 CZ gates + XY4 DD active", accent=ACCENT_BLUE)
    add_kpi_tile(s8, 9.88, 5.72, 2.90, 1.18, "+0.077 ± 0.096", "Mean ΔE vs Exact p=1", "552/552 best shots ≤ theory", accent=TEAL)

    set_notes(s8, """Because superconducting hardware uses a sparse heavy-hex lattice rather than a degree-4 2D grid, transpilation adds SWAP gates that accumulate noise quickly. Before spending any real IBM quota, we ran the scaling study shown on the right using FakeKingston ISA transpilation and calibrated noise. At 25 and 36 qubits with depth p=1, QAOA retains 88% to 100% of the energy gain; beyond 36 qubits, noisy retention drops to 53% at 49 qubits and 21% at 56 qubits, and heuristic p=2 at 36 qubits fails completely at 2Q depth 80. Selecting 5×5 25-qubit tiles with Ozaeta's closed-form analytical p=1 angles and XY4 dynamical decoupling produced compact real circuits averaging 12 to 16 two-qubit depth across 58 live verified DONE jobs on ibm_kingston, matching live IBM Cloud counts bit-for-bit across all 578 circuits.""", script_log, 8, "QAOA Circuit & IBM Hardware")

    # =========================================================================
    # SLIDE 9: COARSE-TO-FINE SUPERPIXEL OPTIMIZATION
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, 9, total, "08 • Hierarchical Upgrade (v1 → v2)", "4.86× Spatial Resolution Scaling Cuts Real-QPU Error by 38.5%",
                      "Moving from 221 single-scale superpixels (v1) to a 221 → 1,073 LRC-weighted hierarchy (v2) closes the gap to classical stereo.")

    add_image_fit(s9, FIG_DIR / "fig_v1_vs_v2_breakthrough.png", 0.55, 1.28, 7.60, 5.56, border_color=CARD_BORDER)

    add_card(s9, 8.38, 1.28, 4.39, 5.56, "Why v2 Outperformed v1 Dramatically", accent_top=TEAL)
    add_bullets(s9, 8.54, 1.78, 4.08, 4.92, [
        ("v1 Bottleneck Audited: ", "Real QPU matched SA within 0.006 px (3.076 vs 3.070 px)—the error came from coarse 221-region discretization (~1,583 px/region), not QPU noise."),
        ("Two-Scale Hierarchy: ", "Scale 1 (221 coarse, 12 tiles) gives global wall context; Scale 2 (1,073 fine, 63 tiles × 2 rounds) fuses fine details (spokes, slats, toys)."),
        ("4-Color Batching Efficiency: ", "5.75× more circuits (24 → 138) still pack into only 12 batched SamplerV2 jobs per scene (~1.043 RUs)."),
        ("Dual-View LRC + Huber: ", "Occlusion reliability u_r ∈ [0.15, 1.0] + Truncated Huber smoothness cut Motorcycle QPU MAE from 3.076 → 1.892 px (−38.5%) and Bad-2px from 22.65% → 12.33%!"),
    ], font_size=11.3, space_after=8)

    set_notes(s9, """Our initial v1 baseline achieved 3.076 pixels MAE on Motorcycle on live ibm_kingston—significantly worse than dense CUDA's 1.136 pixels. Crucially, our forensic audit discovered that real QPU matched Classical Simulated Annealing within 0.006 pixels on that 221-region graph! That proved the bottleneck was coarse superpixel resolution, not quantum failure. By upgrading to our v2 hierarchical formulation—13×17 coarse superpixels feeding 29×37 fine superpixels (4.86 times more spatial variables), plus dual-view LRC confidence and Truncated Huber smoothness—we slashed live ibm_kingston error on Motorcycle by 38.5% down to 1.892 pixels, beating OpenCV CPU StereoSGBM while packing all 138 circuits into just 12 batched SamplerV2 jobs.""", script_log, 9, "Coarse-to-Fine Superpixel Optimization")

    # =========================================================================
    # SLIDE 10: EXPERIMENTAL SETUP & DATASETS
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(s10, 10, total, "09 • Experimental Setup", "Four Calibrated Middlebury 2014 Scenes & Controlled Evaluation Protocol",
                      "Screened from 14 real stereo scenes; evaluated identically across 6 methods under verified ground-truth masks.")

    add_image_fit(s10, FIG_DIR / "fig_dataset_overview.png", 0.55, 1.24, 12.22, 3.85, border_color=CARD_BORDER)

    add_card(s10, 0.55, 5.22, 6.00, 1.72, "Hardware & Software Stack", accent_top=NAVY)
    add_bullets(s10, 0.70, 5.64, 5.70, 1.25, [
        ("Local Workstation: ", "Win 11, i7-12700H (14C/20T, 32 GB), RTX 3060 (6 GB, nvcc 13.5)."),
        ("Quantum & Vision: ", "Python 3.13.5, Qiskit 2.6.3, Aer 0.18.4, Runtime 0.53.0, OpenCV 5.0, Open3D 0.20."),
        ("Real QPU: ", "IBM ibm_kingston (156q Heron R2, Open Plan, 10 RU monthly cap)."),
    ], font_size=10.3, space_after=4)

    add_card(s10, 6.77, 5.22, 6.00, 1.72, "Fair Multi-Method & Statistical Protocol", accent_top=TEAL)
    add_bullets(s10, 6.92, 5.64, 5.70, 1.25, [
        ("6 Pipelines: ", "CPU StereoSGBM, CUDA 8-Dir SGM, Hybrid SA, Ideal QAOA, Noisy QAOA, Real QPU."),
        ("Strict Masks: ", "Identical W=720, D=80, finite GT masks (94.2%–99.4% density), 0.000000 px audit match."),
        ("Rigor: ", "Multi-seed 95% CIs + paired Wilcoxon over 1,335–1,395 independent 16×16 spatial blocks."),
    ], font_size=10.3, space_after=4)

    set_notes(s10, """After screening 14 real stereo datasets across Middlebury 2014 and ETH3D, we selected four visually distinct, calibrated Middlebury 2014 scenes: Motorcycle for sharp mechanical geometry, Piano for indoor textureless walls and musical instruments, Adirondack for fine chair slats and 99.4% ground-truth density, and Playtable for complex tabletop toys with extreme close-range left-edge disparities. All six methods run on identical 720-pixel rectified inputs with disparity range 80. Every accuracy metric was independently recalculated from raw Middlebury PFM ground truth to zero discrepancy, and statistical comparisons use paired Wilcoxon tests over over 1,300 non-overlapping 16×16 spatial blocks per scene to prevent pixel-autocorrelation bias.""", script_log, 10, "Experimental Setup & Datasets")

    # =========================================================================
    # SLIDE 11: CUDA PERFORMANCE RESULTS
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_footer(s11, 11, total, "10 • CUDA Benchmarks", "Synchronized Multi-Repetition GPU Speedup & Fairness Audit",
                      "2 warm-ups + 10 synchronized reps on RTX 3060 (sm_86), separating GPU kernels from PCIe transfer & Python fill.")

    add_image_fit(s11, FIG_DIR / "fig_cuda_performance.png", 0.55, 1.26, 12.22, 4.18, border_color=CARD_BORDER)

    add_kpi_tile(s11, 0.55, 5.60, 2.90, 1.28, "86.0× – 99.0×", "Identical AD-Census Wall", "330×–376× GPU kernel-only", accent=TEAL)
    add_kpi_tile(s11, 3.66, 5.60, 2.90, 1.28, "77.4 – 77.9 ms", "CUDA 8-Dir SGM Median", "6.27×–6.74× med / 4.66×–4.98× mean", accent=NAVY)
    add_kpi_tile(s11, 6.77, 5.60, 2.90, 1.28, "87.0% Peak", "Live NVML SM Utilization", "82.7% mean across 150 samples", accent=ACCENT_BLUE)
    add_kpi_tile(s11, 9.88, 5.60, 2.90, 1.28, "23% – 43%", "Lower MAE vs CPU SGBM", "Far stronger cost + 8-dir dual SGM", accent=TEAL)

    set_notes(s11, """Here are our synchronized multi-repetition CUDA benchmarks on the RTX 3060. On the left, comparing the exact same AD-Census cost volume algorithm on CPU versus GPU yields an honest 86× to 99× end-to-end wall speedup including PCIe transfers and allocation, and 330× to 376× pure GPU kernel speedup. On the right, our full CUDA 8-direction SGM runs in 77.4 to 77.9 milliseconds median wall time—a 6.3× to 6.7× median speedup over CPU StereoSGBM—while slashing disparity error by 23% to 43%. In the spirit of full transparency, our audit also highlighted that 95% of CPU StereoSGBM's 500 millisecond runtime comes from its Python occlusion-fill loop while OpenCV's compiled C++ core runs in about 21 milliseconds.""", script_log, 11, "CUDA Performance Results")

    # =========================================================================
    # SLIDE 12: DISPARITY ACCURACY COMPARISON
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_footer(s12, 12, total, "11 • Disparity Accuracy", "Verified Four-Scene Disparity MAE Comparison (Lower Is Better)",
                      "All 24 benchmarks independently recalculated from raw Middlebury disp0.pfm with 0.000000 px discrepancy.")

    add_styled_table(
        s12, 0.55, 1.32, 12.22, 2.25,
        ["Scene (GT %)", "CPU SGBM", "CUDA SGM", "Classical SA", "Ideal QAOA", "Noisy QAOA", "Real IBM QPU"],
        [
            ["Motorcycle (97.2%)", "1.939", "1.136", "1.901", "1.839", "1.894", "1.892"],
            ["Piano (94.2%)",      "1.906", "1.475", "1.569", "1.565", "1.572", "1.561"],
            ["Adirondack (99.4%)", "2.643", "1.513", "1.637", "1.633", "1.673", "1.615"],
            ["Playtable (96.9%)",  "1.487", "0.899", "2.641", "2.424", "2.549", "2.620"],
        ],
        col_widths=[2.42, 1.55, 1.65, 1.65, 1.65, 1.65, 1.65], font_size=11.0, highlight_cols={2, 6},
    )

    add_image_fit(s12, FIG_DIR / "fig_multi_scene_6way.png", 0.55, 3.72, 8.20, 3.22, border_color=CARD_BORDER)

    add_card(s12, 8.95, 3.72, 3.82, 3.22, "Key Accuracy Takeaways", accent_top=NAVY)
    add_bullets(s12, 9.10, 4.18, 3.54, 2.66, [
        ("CUDA Wins All 4 Scenes: ", "0.899–1.513 px MAE via dense pixel-level 8-dir SGM."),
        ("Real QPU Beats CPU (3/4): ", "Outperforms CPU SGBM on Motorcycle, Piano (−18%), and Adirondack (−39%)."),
        ("Piano Metric Depth: ", "Real QPU Depth MAE (0.0647 m) slightly edges both CPU (0.0728 m) & CUDA (0.0654 m)."),
        ("Playtable Outlier: ", "2.620 px QPU & 2.641 px SA stem from left-edge occlusion trap (Slide 16)."),
    ], font_size=10.6, space_after=6)

    set_notes(s12, """Here is our authoritative four-scene disparity MAE table—where lower values are better—recalculated independently to six decimal places. Native CUDA AD-Census SGM clearly wins every scene at 0.90 to 1.51 pixels MAE because it optimizes all 350,000 pixels directly. Remarkably, our live ibm_kingston quantum pipeline outperforms OpenCV CPU StereoSGBM on three of four scenes—cutting Adirondack error by 38.9% and Piano error by 18.1%, and even achieving the lowest metric depth MAE on Piano at 6.47 centimeters. Notice however that Playtable is a clear outlier at 2.62 pixels for both Real QPU and Classical SA, which we diagnosed down to the exact pixel strip and will explain shortly.""", script_log, 12, "Disparity Accuracy Comparison")

    # =========================================================================
    # SLIDE 13: STATISTICAL SIGNIFICANCE & ABLATION
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header_footer(s13, 13, total, "12 • Ablation & Statistics", "Does the Real QPU Genuinely Help? Yes — With Honest Parity to SA",
                      "Bit-for-bit QPU replay (0.0 px diff), controlled A–G ablation, multi-seed 95% CIs, and 16×16 paired Wilcoxon tests.")

    add_image_fit(s13, FIG_DIR / "fig_ablation_and_stats.png", 0.55, 1.26, 12.22, 3.92, border_color=CARD_BORDER)

    add_card(s13, 0.55, 5.30, 5.95, 1.66, "PROVEN: Live ibm_kingston Drives Real Accuracy Gains", fill=TINT_TEAL, border=TEAL)
    add_bullets(s13, 0.70, 5.72, 5.68, 1.20, [
        ("Isolated MRF Gain: ", "Cuts refined MAE by −0.435 (Moto), −1.045 (Piano), −1.063 (Adir), −0.267 px (Play) over Fine No-MRF."),
        ("Dominates Post-Refine: ", "QPU gain is 3.2×–3.5× larger than all slanted-plane + ±4 px CUDA polish combined on Piano & Adirondack (77%–86% beneficial flips)."),
    ], font_size=10.4, space_after=4)

    add_card(s13, 6.72, 5.30, 6.05, 1.66, "HONEST VERDICT: No Quantum Advantage Over Classical SA", fill=TINT_AMBER, border=AMBER)
    add_bullets(s13, 6.87, 5.72, 5.78, 1.20, [
        ("QPU vs. SA = Statistical Tie: ", "Wilcoxon p = 0.979 (Moto), 0.215 (Piano), 0.304 (Adir), 0.169 (Play); median block Δ = 0.000 px on 4/4 scenes."),
        ("Hardware Fidelity Proof: ", "SA is deterministic (std=0.0000); Real QPU lies inside equal-shot (1,024sh) Ideal QAOA 95% CI on all 4 scenes."),
    ], font_size=10.4, space_after=4)

    set_notes(s13, """This slide answers the two most important scientific questions a reviewer will ask. First: did the real QPU actually contribute, or did classical post-refinement do all the work? Our controlled A-through-G ablation on the left—with exact 0.0-pixel bit-for-bit replay of archived ibm_kingston counts—proves the QPU genuinely reduces error by 0.27 to 1.06 pixels beyond identical classical initialization and identical refinement. On Piano and Adirondack, the QPU accounts for more than three times as much accuracy gain as all post-refinement combined. Second: did the QPU beat Classical Simulated Annealing? No! Although single-run QPU numbers were 0.01 to 0.02 pixels lower on paper, paired Wilcoxon tests across over 1,300 spatial blocks yield p-values from 0.17 to 0.98 with a 0.000 median difference. Real QPU achieves statistical parity with SA—proving physical fidelity, not quantum superiority.""", script_log, 13, "Statistical Significance & Ablation")

    # =========================================================================
    # SLIDE 14: 3D RECONSTRUCTION RESULTS (METRICS & MESHES)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_header_footer(s14, 14, total, "13 • 3D Geometry Evaluation", "Calibrated 3D Point Clouds & Discontinuity-Gated Triangle Meshes",
                      "All 16 audited meshes are 100% edge-manifold with 0 bridging triangles > 10 cm and 0 degenerate triangles.")

    add_styled_table(
        s14, 0.55, 1.30, 12.22, 2.38,
        ["Scene", "Method", "Clean Pts", "Mesh Tris", "Median Acc", "Chamfer L1", "F@20mm", "F@50mm"],
        [
            ["Motorcycle", "CUDA SGM / Real QPU (CPU)", "317k / 305k", "616k / 589k", "5.52 / 5.60 mm", "10.50 / 12.59 mm (15.65)", "89.1 / 86.2%", "97.6 / 95.5% (94.7)"],
            ["Piano",      "CUDA SGM / Real QPU (CPU)", "323k / 320k", "644k / 639k", "5.85 / 6.67 mm", "28.66 / 29.63 mm (31.36)", "72.4 / 68.5%", "83.2 / 80.7% (80.3)"],
            ["Adirondack", "CUDA SGM / Real QPU (CPU)", "327k / 322k", "649k / 642k", "4.16 / 4.39 mm", "7.96 / 10.15 mm (17.83)",  "92.8 / 89.9%", "98.2 / 96.4% (93.4)"],
            ["Playtable",  "CUDA SGM / Real QPU (CPU)", "319k / 307k", "622k / 596k", "3.62 / 5.03 mm", "9.25 / 31.42 mm (15.70)",  "89.1 / 76.3%", "96.9 / 87.4% (92.5)"],
        ],
        col_widths=[1.35, 2.10, 1.18, 1.18, 1.40, 2.26, 1.15, 1.60], font_size=9.3, highlight_cols={5, 7},
    )

    add_card(s14, 0.55, 3.82, 7.65, 3.12, "Pure Clay-Shaded Mesh Normal Audit — Adirondack (Zero Texture Masking)", accent_top=NAVY)
    add_image_fit(s14, FIG_DIR / "Adirondack_3d_mesh_shaded_audit.png", 0.68, 4.24, 7.40, 2.58)

    add_card(s14, 8.42, 3.82, 4.35, 3.12, "3D Quality Verification Highlights", accent_top=TEAL)
    add_bullets(s14, 8.56, 4.26, 4.06, 2.58, [
        ("CUDA Ranks #1: ", "7.96–28.66 mm Chamfer L1 and 83.2%–98.2% F@50mm across all scenes."),
        ("Real QPU Ranks #2 Overall: ", "4.39–6.67 mm median accuracy; beats CPU SGBM on Chamfer & F-score on 3/4 scenes."),
        ("Clean Silhouettes: ", "5.5 cm orth / 8.0 cm diag edge cutoff eliminates flying surface webs without inventing hidden geometry."),
    ], font_size=10.6, space_after=7)

    set_notes(s14, """Moving from 2D disparity maps to 3D geometry: every method passes through identical calibrated GPU back-projection, gradient flying-pixel filtering, Open3D statistical outlier removal, and discontinuity-gated triangulation with a 5.5-centimeter orthogonal edge threshold so foreground objects never web onto background walls. Across all 16 audited meshes, there are zero bridging triangles above 10 centimeters and zero degenerate triangles. Quantitatively against ground-truth 3D clouds, CUDA SGM ranks first on every scene, while live ibm_kingston QPU ranks second overall—achieving 4.4 to 6.7 millimeter median accuracy and outperforming CPU StereoSGBM on Chamfer distance and F-score on Motorcycle, Piano, and Adirondack. The clay-shaded Adirondack normal render below shows crisp chair slats and book edges without relying on RGB colors to hide defects.""", script_log, 14, "3D Reconstruction Results")

    # =========================================================================
    # SLIDE 15: FOUR-SCENE VISUAL 3D COMPARISON
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    add_header_footer(s15, 15, total, "14 • Multi-Scene 3D Showcase", "Uniform-Camera & Four-Angle Live IBM QPU 3D Reconstructions",
                      "All four calibrated Middlebury 2014 scenes reconstructed directly from verified ibm_kingston hardware bitstrings.")

    panels = [
        ("Motorcycle — Real QPU (305k pts | F@50: 95.5% | 12.6 mm)", FIG_DIR / "Motorcycle_v2_IBM_QPU_4views.png", 0.55, 1.26),
        ("Adirondack — Real QPU (322k pts | F@50: 96.4% | 10.2 mm)", FIG_DIR / "Adirondack_v2_IBM_QPU_4views.png", 6.76, 1.26),
        ("Piano — Real QPU (320k pts | F@50: 80.7% | 29.6 mm)",      FIG_DIR / "Piano_v2_IBM_QPU_4views.png",      0.55, 4.18),
        ("Playtable — Real QPU (307k pts | F@50: 87.4% | border defect)", FIG_DIR / "Playtable_v2_IBM_QPU_4views.png", 6.76, 4.18),
    ]
    for label, img_p, px, py in panels:
        is_warn = "Playtable" in label
        add_card(s15, px, py, 6.02, 2.80, fill=WHITE, border=AMBER if is_warn else CARD_BORDER)
        add_textbox(s15, px + 0.12, py + 0.05, 5.78, 0.25, label, font_size=10.2, bold=True, color=AMBER if is_warn else NAVY)
        add_image_fit(s15, img_p, px + 0.10, py + 0.32, 5.82, 2.40)

    set_notes(s15, """Here are all four live ibm_kingston 3D reconstructions shown from four viewing angles each. Top left, Motorcycle cleanly resolves the red tank, chrome engine pipes, front fork, wheels, and workshop shelves with 95.5% F-score at 50 millimeters. Top right, Adirondack is our strongest relative QPU result at 96.4% F-score and 4.4 millimeter median accuracy—notice every wooden chair slat, the yellow mug, books, and wall map. Bottom left, Piano captures the upright keys, sheet music, bench, guitar, and glowing lamp. Bottom right, Playtable produces sharp foreground toys and chairs at 5.0 millimeter median accuracy, while transparently displaying the far-left unseen border defect we now diagnose on Slide 16.""", script_log, 15, "Four-Scene Visual 3D Comparison")

    # =========================================================================
    # SLIDE 16: QUANTUM CONTRIBUTION & LIMITATIONS
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    add_header_footer(s16, 16, total, "15 • Forensic Diagnosis & Limitations", "Playtable Root Cause & Honest NISQ System Limitations",
                      "Playtable's 2.62 px MAE was an occlusion-proposal misspecification (fixed locally at 0 RU), not QPU failure.")

    add_image_fit(s16, FIG_DIR / "fig_playtable_diagnosis.png", 0.55, 1.24, 12.22, 3.40, border_color=CARD_BORDER)

    add_card(s16, 0.55, 4.78, 6.00, 2.16, "Playtable Root Cause & Zero-RU Local Fix", fill=TINT_TEAL, border=TEAL)
    add_bullets(s16, 0.70, 5.18, 5.72, 1.68, [
        ("Localized Error: ", "4.3% left-occluded pixels (x < d_gt) suffer 18.8 px MAE and cause 30.9% of total error; interior (x ≥ 130) is a clean 1.55 px!"),
        ("Why Random Beat SA/QPU: ", "Out-of-bounds neutralization created a low-d trap that stronger optimizers (SA & QPU) faithfully minimized."),
        ("Verified Local Fix (0 RU): ", "12-line directional R→L background proposal + coordinate descent cuts Ideal QAOA to 1.56 px (Left-Occ −82.4%)."),
    ], font_size=10.3, space_after=4.5)

    add_card(s16, 6.77, 4.78, 6.00, 2.16, "Core Engineering & NISQ Limitations", fill=TINT_AMBER, border=AMBER)
    add_bullets(s16, 6.92, 5.18, 5.72, 1.68, [
        ("Superpixel Ceiling: ", "1,073 regions (~325 px each) cannot match dense 350,000-pixel CUDA SGM on thin edges."),
        ("Heron Noise Frontier: ", "Heavy-hex SWAP overhead limits high-fidelity QAOA to ≤ 36 qubits and depth p=1."),
        ("Minor Audit Disclosures: ", "OR-merge overlap updates (identical across solvers) & v2 default shot asymmetry (resolved via equal-shot 1,024-shot CIs)."),
    ], font_size=10.3, space_after=4.5)

    set_notes(s16, """Why did Playtable score 2.62 pixels on QPU and 2.64 on SA—even losing to Random-1024? Looking at the error map on top, 4.3% of pixels along the far-left unseen strip cause over 30% of the entire scene's error, whereas the interior scores a clean 1.55 pixels. Because close furniture produces 70-pixel disparities at x=0, neutralizing out-of-bounds costs left an artificial low-disparity minimum in the energy that strong solvers—both SA and QPU—faithfully minimized. Testing a 12-line directional right-to-left background proposal locally at zero IBM cost cut left-occluded error by 82.4% and dropped Ideal QAOA to 1.56 pixels. On the right, we also summarize our broader NISQ limitations transparently: the superpixel resolution ceiling, the 36-qubit p=1 heavy-hex depth frontier, and two minor code-audit findings.""", script_log, 16, "Quantum Contribution & Limitations")

    # =========================================================================
    # SLIDE 17: RUNTIME & RESOURCE COMPARISON
    # =========================================================================
    s17 = prs.slides.add_slide(blank)
    add_header_footer(s17, 17, total, "16 • Runtime & IBM Quota", "Fair 12-Stage Wall-Clock Runtime & Verified IBM Resource Budget",
                      "Separating local GPU kernels, transpilation, cloud queueing, and billed QPU time across all 58 live jobs.")

    add_image_fit(s17, FIG_DIR / "fig_runtime_and_ru_budget.png", 0.55, 1.26, 12.22, 3.85, border_color=CARD_BORDER)

    add_styled_table(
        s17, 0.55, 5.26, 12.22, 1.68,
        ["Method (Motorcycle, 720×486)", "Preproc / Cost", "Core Opt / QPU", "Queue / Cloud", "Total Wall Time", "VRAM / IBM RUs"],
        [
            ["CPU StereoSGBM",            "0.3 ms",         "22.4 ms C++ (+479 ms Py)", "0 ms",              "0.501 s",       "0 MB / 0 RU"],
            ["CUDA AD-Census 8-Dir SGM",  "20.5 ms GPU",    "34.9 ms GPU (+22 ms PCIe)", "0 ms",             "0.078 s med",   "340 MB / 0 RU"],
            ["Hybrid Classical SA",       "2.63 s",         "11.05 s (Python SA)",       "0 ms",             "13.98 s",       "226 MB / 0 RU"],
            ["Hybrid Real IBM QPU (v2)",  "3.79 s + 4.3 s trans", "70.0 s billed QPU",   "15.8 s Q + ~111 s API", "219.7 s (170–233 s)", "226 MB / 1.043 RU"],
        ],
        col_widths=[2.65, 2.05, 2.30, 1.85, 1.75, 1.62], font_size=9.5, highlight_rows={1, 3},
    )

    set_notes(s17, """A fair performance comparison must never pit warm GPU kernel milliseconds against a full cloud quantum workflow without breaking down every stage. On the left, our log-scale 12-stage breakdown shows that median CUDA SGM finishes in 78 milliseconds, Classical SA in 14 seconds, and live ibm_kingston in 170 to 233 seconds across the four scenes—comprising 70 seconds of billed QPU sampling, 16 seconds of queue waiting, 3 to 11 seconds of transpilation, and about 100 seconds of cloud API and active-window overhead. Even ignoring cloud delays, 70 seconds of superconducting sampling is roughly 900 times slower than local CUDA. On the right, our complete 58-job campaign consumed exactly 4.638904 RUs out of our 10-RU monthly Open Plan allowance—matching IBM's billing API to six decimal places and preserving 53.61% of our free quota.""", script_log, 17, "Runtime & Resource Comparison")

    # =========================================================================
    # SLIDE 18: CONCLUSION & FUTURE WORK
    # =========================================================================
    s18 = prs.slides.add_slide(blank)
    add_header_footer(s18, 18, total, "17 • Conclusion & Outlook", "Verified Scientific Conclusions & Concrete Engineering Roadmap",
                      "Demonstrated genuine real-QPU 3D reconstruction while mapping exactly what quantum hardware needs next.")

    add_card(s18, 0.55, 1.32, 6.00, 5.52, "Four Verified Research Conclusions", accent_top=NAVY)
    add_bullets(s18, 0.72, 1.82, 5.66, 4.88, [
        ("1. Real Full-Scene QPU Execution Works: ", "58/58 live ibm_kingston jobs (578/578 PUBs, 591,360 shots, 100% feasible, 100% graph coverage) independently verified bit-for-bit."),
        ("2. Measurable Stereo & 3D Impact: ", "Hierarchical v2 cut QPU MAE by 38.5% on Motorcycle, beat CPU SGBM on 3/4 scenes in 3D geometry, and delivered −0.27 to −1.06 px MRF gain under controlled ablation."),
        ("3. Native CUDA Leads Practical Systems: ", "86×–99× identical-algorithm wall speedup, 78 ms median SGM, #1 accuracy & #1 3D geometry on all 4 scenes."),
        ("4. Honest No-Quantum-Advantage Verdict: ", "Real QPU matches SA statistically (p = 0.17–0.98) while incurring >2,200× cloud wall-time overhead."),
    ], font_size=11.6, space_after=10)

    add_card(s18, 6.77, 1.32, 6.00, 5.52, "Five High-Impact Directions for Future Work", accent_top=TEAL)
    add_bullets(s18, 6.94, 1.82, 5.66, 4.88, [
        ("Spatial Qubit Multiplexing (4×–5× RU Cut): ", "Pack 4–5 disjoint 25q stereo tiles simultaneously onto 156-qubit+ Heron processors per shot."),
        ("Confidence-Targeted Adaptive Patches: ", "Focus QPU qubits strictly on low-LRC occlusion islands and thin depth boundaries rather than flat walls."),
        ("Directional Occlusion & Coordinate Descent: ", "Integrate our locally verified R→L background proposal (−82.4% Playtable occlusion error) into future runs."),
        ("Higher-Connectivity QPUs & p ≥ 2 Warm Starts: ", "Native degree-4 lattices (neutral-atom or next-gen couplers) + M3 readout mitigation to break the 36q/p=1 ceiling."),
        ("Co-Located GPU–QPU Scheduling & ETH3D/KITTI: ", "Eliminate ~100 s cloud polling and evaluate outdoor automotive & high-res multi-view scenes."),
    ], font_size=11.6, space_after=8.5)

    set_notes(s18, """To conclude, our study proves four verified findings: first, full-scene gate-based QAOA on real 156-qubit IBM hardware is practical today with zero-penalty Fusion Moves; second, live QPU decisions genuinely drive large disparity and 3D mesh gains—beating OpenCV CPU StereoSGBM on three of four scenes; third, native CUDA dominates practical accuracy and real-time speed; and fourth, there is no quantum advantage over Classical Simulated Annealing on current NISQ hardware. Looking ahead, the clearest engineering wins are spatially multiplexing four to five 25-qubit tiles simultaneously onto one 156-qubit Heron chip to cut QPU cost by 4× to 5×, focusing qubits selectively on low-confidence occlusion regions, incorporating our directional occlusion fix, and testing higher-connectivity processors with co-located GPU–QPU runtimes.""", script_log, 18, "Conclusion & Future Work")

    # =========================================================================
    # SLIDE 19: SELECTED REFERENCES
    # =========================================================================
    s19 = prs.slides.add_slide(blank)
    add_header_footer(s19, 19, total, "18 • References", "Selected Verified Academic References",
                      "All bibliographic records verified against published conference, journal, and arXiv entries (full 21-item bibliography in report).")

    refs_left = [
        "[1] D. Scharstein & R. Szeliski, \"A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms,\" IJCV, 47(1–3):7–42, 2002.",
        "[2] D. Scharstein et al., \"High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth (Middlebury 2014),\" GCPR, LNCS 8753, pp. 31–42, 2014.",
        "[3] X. Mei et al., \"On Building an Accurate Stereo Matching System on Graphics Hardware (AD-Census),\" IEEE ICCV Workshops, pp. 467–474, 2011.",
        "[4] H. Hirschmüller, \"Stereo Processing by Semiglobal Matching and Mutual Information,\" IEEE TPAMI, 30(2):328–341, 2008.",
        "[5] V. Lempitsky et al., \"Fusion Moves for Markov Random Field Optimization,\" IEEE TPAMI, 32(8):1392–1405, 2010.",
        "[6] R. Achanta et al., \"SLIC Superpixels Compared to State-of-the-Art Superpixel Methods,\" IEEE TPAMI, 34(11):2274–2282, 2012.",
    ]
    refs_right = [
        "[7] E. Farhi, J. Goldstone & S. Gutmann, \"A Quantum Approximate Optimization Algorithm,\" arXiv:1411.4028, 2014.",
        "[8] A. Ozaeta, W. van Dam & P. L. McMahon, \"Expectation Values from the Single-Layer QAOA on Ising Problems,\" Quantum Sci. Technol., 7(4):045036, 2022.",
        "[9] W. Cruz-Santos, S. E. Venegas-Andraca & M. Lanzagorta, \"A QUBO Formulation of the Stereo Matching Problem for D-Wave,\" Entropy, 20(10):786, 2018.",
        "[10] C. Braunstein, E. Ilg & V. Golyanik, \"Hybrid Classical-Quantum Method for Multi-Frame Optical Flow Estimation,\" 3DV, 2024 (arXiv:2312.16118).",
        "[11] A. Javadi-Abhari et al., \"Quantum Computing with Qiskit,\" arXiv:2405.08810, 2024.",
        "[12] Q.-Y. Zhou, J. Park & V. Koltun, \"Open3D: A Modern Library for 3D Data Processing,\" arXiv:1801.09847, 2018.",
    ]

    add_card(s19, 0.55, 1.32, 6.00, 5.52, "Stereo Vision, CUDA & MRF Optimization", accent_top=NAVY)
    add_bullets(s19, 0.70, 1.82, 5.72, 4.92, refs_left, font_size=11.0, space_after=11, bullet_color=ACCENT_BLUE, bullet_prefix="")

    add_card(s19, 6.77, 1.32, 6.00, 5.52, "Quantum Optimization, QAOA & Tooling", accent_top=TEAL)
    add_bullets(s19, 6.92, 1.82, 5.72, 4.92, refs_right, font_size=11.0, space_after=11, bullet_color=TEAL, bullet_prefix="")

    set_notes(s19, """Here are twelve core verified references underpinning this research, spanning Middlebury 2014, AD-Census, Semi-Global Matching, Fusion Moves, SLIC superpixels, QAOA, Ozaeta's closed-form single-layer expectation formula, prior quantum stereo and optical-flow papers, Qiskit, and Open3D. The full 21-reference bibliography with DOIs is provided in the accompanying LaTeX research report.""", script_log, 19, "Selected References")

    # =========================================================================
    # SLIDE 20: QUESTIONS & DISCUSSION
    # =========================================================================
    s20 = prs.slides.add_slide(blank)
    set_slide_bg(s20, DARK_NAVY)
    add_rect(s20, 0, 0, 0.28, SLIDE_H, fill_color=TEAL)
    add_rect(s20, 0.28, 0, 0.06, SLIDE_H, fill_color=ACCENT_BLUE)

    add_textbox(s20, 0.85, 1.15, 11.6, 0.35, "THANK YOU FOR YOUR ATTENTION", font_size=12.0, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_textbox(s20, 0.85, 1.62, 11.6, 0.95, "Questions & Discussion", font_size=44, bold=True, color=WHITE, font_name=FONT_HEAD)
    add_rect(s20, 0.85, 2.70, 2.8, 0.05, fill_color=TEAL)

    add_textbox(s20, 0.85, 3.00, 11.4, 0.45, "Hybrid Quantum–CUDA Stereo 3D Reconstruction", font_size=19, bold=True, color=RGBColor(0xE2, 0xE8, 0xF0))
    add_textbox(s20, 0.85, 3.50, 11.4, 0.35, "Omar Khaled Hussein  |  Student ID: 22010962", font_size=14, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_textbox(s20, 0.85, 3.88, 11.4, 0.35, "Department of Computer and Systems Engineering  •  Faculty of Engineering  •  Alexandria University", font_size=12.5, color=SLATE_LIGHT)

    # 4-metric verified recap strip
    recap = [
        ("58 / 58 DONE", "Live ibm_kingston Jobs", "591,360 shots | 4.64 / 10 RUs"),
        ("86× – 99×", "CUDA AD-Census Speedup", "77.4–77.9 ms median SGM"),
        ("−38.5% MAE", "v1 → v2 QPU Breakthrough", "Beats CPU SGBM on 3/4 scenes"),
        ("18 / 18 Pass", "Offline Reproducibility", "0.0 px QPU replay | 0 secrets"),
    ]
    for idx, (val, lab, sub) in enumerate(recap):
        rx = 0.85 + idx * 2.98
        add_rect(s20, rx, 4.82, 2.76, 1.48, fill_color=RGBColor(0x16, 0x2B, 0x4D), line_color=RGBColor(0x33, 0x4E, 0x7A), line_pt=1.0, rounded=True)
        add_textbox(s20, rx + 0.14, 4.96, 2.48, 0.44, val, font_size=21, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
        add_textbox(s20, rx + 0.14, 5.44, 2.48, 0.30, lab, font_size=11.0, bold=True, color=WHITE)
        add_textbox(s20, rx + 0.14, 5.76, 2.48, 0.40, sub, font_size=9.3, color=SLATE_LIGHT)

    add_textbox(
        s20, 0.85, 6.62, 11.6, 0.32,
        "Full LaTeX Report, Audited Benchmark CSVs, Interactive Open3D Viewers & Code Available in Repository",
        font_size=10.5, italic=True, color=SLATE_LIGHT,
    )

    set_notes(s20, """Thank you very much for listening. Everything presented today—including the compiled LaTeX research report, 58 verified live ibm_kingston job logs, native CUDA kernels, interactive Open3D point clouds and meshes, and our complete offline verification test suite—is organized and reproducible in the project repository. I would be happy to answer any questions about the quantum QUBO formulation, IBM Heron hardware behavior, CUDA optimization, or 3D reconstruction results.""", script_log, 20, "Questions & Discussion")

    # Save PPTX
    prs.save(str(PPTX_PATH))
    print(f"Saved {len(prs.slides)}-slide presentation to {PPTX_PATH}")

    # Export clean standalone presentation_script.md
    lines = [
        "# Presentation Speaker Script — Hybrid Quantum–CUDA Stereo 3D Reconstruction",
        "",
        "**Author:** Omar Khaled Hussein (Student ID: 22010962)  ",
        "**Institution:** Alexandria University, Faculty of Engineering, Department of Computer and Systems Engineering  ",
        "**Slide Deck:** [`final_presentation.pptx`](final_presentation.pptx) (20 slides, 16:9 widescreen, embedded speaker notes synchronized verbatim below)",
        "",
        "---",
        "",
    ]
    for snum, stitle, notes in script_log:
        lines.append(f"## Slide {snum:02d} — {stitle}")
        lines.append("")
        lines.append(notes)
        lines.append("")
        lines.append("---")
        lines.append("")
    SCRIPT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved speaker script to {SCRIPT_PATH}")


if __name__ == "__main__":
    build_presentation()
