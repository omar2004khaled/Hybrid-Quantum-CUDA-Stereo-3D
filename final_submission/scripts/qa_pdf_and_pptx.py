"""Visual & Structural QA for research_report.pdf and final_presentation.pptx.

Saves temporary inspection contact sheets into the scratch folder so the agent can
visually inspect every PDF page and every PPTX slide via read_file.
"""

from __future__ import annotations

import csv
import io
import json
import tempfile
import textwrap
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = ROOT / "final_submission" / "report" / "research_report.pdf"
PPTX_PATH = ROOT / "final_submission" / "presentation" / "final_presentation.pptx"
CSV_PATH = ROOT / "final_audit" / "final_benchmark_results.csv"
SCRATCH = Path(tempfile.gettempdir()) / "hybrid_stereo_qa"


def qa_pdf() -> dict:
    out_dir = SCRATCH / "pdf_qa"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(PDF_PATH))
    n_pages = len(doc)
    undef_pages = []
    full_text = []
    page_imgs: list[Image.Image] = []

    for i, page in enumerate(doc):
        txt = page.get_text("text")
        full_text.append(txt)
        if "??" in txt:
            undef_pages.append(i + 1)
        # Render page at 120 DPI for contact sheets and select full pages at 150 DPI
        pix = page.get_pixmap(dpi=120)
        im = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        page_imgs.append(im)

    # Save full-res individual previews for critical pages (1=Title, 2=Abstract, TOC, Key Chapters)
    for pno in [1, 2, 14, 18, 22, 27, 30, 35, n_pages]:
        if 1 <= pno <= n_pages:
            pix = doc[pno - 1].get_pixmap(dpi=150)
            pix.save(str(out_dir / f"page_{pno:02d}.png"))

    # Build 2x3 contact sheets covering ALL pages of the PDF
    cols, rows = 3, 2
    per_sheet = cols * rows
    w0, h0 = page_imgs[0].size
    tw, th = 540, int(540 * h0 / w0)
    pad = 16
    sheet_paths = []
    for s_idx in range(0, n_pages, per_sheet):
        chunk = page_imgs[s_idx:s_idx + per_sheet]
        canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad + 26), (235, 240, 245))
        draw = ImageDraw.Draw(canvas)
        for j, im in enumerate(chunk):
            r, c = divmod(j, cols)
            x = pad + c * (tw + pad)
            y = pad + r * (th + pad) + 20
            thumb = im.resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x, y))
            draw.rectangle([x - 1, y - 1, x + tw, y + th], outline=(100, 116, 139), width=1)
            draw.text((x + 6, y - 16), f"PDF Page {s_idx + j + 1}/{n_pages}", fill=(22, 43, 77))
        sp = out_dir / f"pdf_sheet_{s_idx // per_sheet + 1:02d}.png"
        canvas.save(sp)
        sheet_paths.append(str(sp))

    joined = "\n".join(full_text)
    required_strings = [
        "Omar Khaled Hussein",
        "22010962",
        "Alexandria University",
        "1.892", "1.561", "1.615", "2.620",
        "1.136", "1.475", "1.513", "0.899",
        "4.638904", "591,360", "ibm_kingston",
    ]
    missing = [s for s in required_strings if s not in joined]
    doc.close()
    return {
        "pdf_pages": n_pages,
        "undefined_ref_pages": undef_pages,
        "missing_required_strings": missing,
        "contact_sheets": sheet_paths,
    }


def _load_font(size_px: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=max(8, size_px))
    return ImageFont.load_default()


def _rgb_from_fill(fill) -> tuple[int, int, int] | None:
    try:
        if fill.type is not None and fill.fore_color and fill.fore_color.rgb:
            rgb = fill.fore_color.rgb
            return (rgb[0], rgb[1], rgb[2])
    except Exception:
        pass
    return None


def qa_pptx() -> dict:
    out_dir = SCRATCH / "pptx_qa"
    out_dir.mkdir(parents=True, exist_ok=True)
    prs = Presentation(str(PPTX_PATH))
    sw_in = prs.slide_width / 914400.0
    sh_in = prs.slide_height / 914400.0

    dpi = 120
    cw, ch = int(round(sw_in * dpi)), int(round(sh_in * dpi))

    oob_issues = []
    aspect_issues = []
    missing_notes = []
    all_text = []
    rendered_slides: list[Image.Image] = []

    for s_idx, slide in enumerate(prs.slides, 1):
        # Notes check
        notes_txt = slide.notes_slide.notes_text_frame.text.strip() if slide.has_notes_slide else ""
        if len(notes_txt) < 40:
            missing_notes.append(s_idx)

        bg_rgb = _rgb_from_fill(slide.background.fill) or (255, 255, 255)
        img = Image.new("RGB", (cw, ch), bg_rgb)
        draw = ImageDraw.Draw(img)

        for shp in slide.shapes:
            x_in = shp.left / 914400.0
            y_in = shp.top / 914400.0
            w_in = shp.width / 914400.0
            h_in = shp.height / 914400.0

            if x_in < -0.05 or y_in < -0.05 or (x_in + w_in) > sw_in + 0.08 or (y_in + h_in) > sh_in + 0.08:
                oob_issues.append((s_idx, shp.name, round(x_in, 2), round(y_in, 2), round(x_in + w_in, 2), round(y_in + h_in, 2)))

            px, py = int(x_in * dpi), int(y_in * dpi)
            pw, ph = max(1, int(w_in * dpi)), max(1, int(h_in * dpi))

            if shp.shape_type == MSO_SHAPE_TYPE.PICTURE:
                blob = shp.image.blob
                with Image.open(io.BytesIO(blob)) as pim:
                    pim = pim.convert("RGBA")
                    orig_ar = pim.width / pim.height
                    box_ar = w_in / h_in
                    if abs(orig_ar - box_ar) / orig_ar > 0.025:
                        aspect_issues.append((s_idx, shp.name, round(orig_ar, 3), round(box_ar, 3)))
                    pim_res = pim.resize((pw, ph), Image.Resampling.LANCZOS)
                    img.paste(pim_res, (px, py), pim_res)
            elif shp.has_table:
                tbl = shp.table
                nrows, ncols = len(tbl.rows), len(tbl.columns)
                col_ws = [c.width / 914400.0 * dpi for c in tbl.columns]
                row_h = ph / max(1, nrows)
                cy = py
                for r_i, row in enumerate(tbl.rows):
                    cx = px
                    for c_i, cell in enumerate(row.cells):
                        cw_c = col_ws[c_i]
                        cbg = _rgb_from_fill(cell.fill) or (255, 255, 255)
                        draw.rectangle([cx, cy, cx + cw_c, cy + row_h], fill=cbg, outline=(203, 213, 225), width=1)
                        txt = cell.text.strip()
                        all_text.append(txt)
                        p0 = cell.text_frame.paragraphs[0]
                        fsize = 10
                        fbold = (r_i == 0)
                        fcol = (255, 255, 255) if r_i == 0 else (30, 41, 59)
                        if p0.runs:
                            r0 = p0.runs[0]
                            if r0.font.size:
                                fsize = int(r0.font.size.pt * dpi / 72.0)
                            if r0.font.bold is not None:
                                fbold = bool(r0.font.bold)
                            if r0.font.color and r0.font.color.rgb:
                                cr = r0.font.color.rgb
                                fcol = (cr[0], cr[1], cr[2])
                        fnt = _load_font(fsize, bold=fbold)
                        draw.text((cx + 5, cy + max(2, (row_h - fsize) / 2 - 1)), txt[:42], fill=fcol, font=fnt)
                        cx += cw_c
                    cy += row_h
            else:
                # Shape fill / outline
                sbg = None
                try:
                    sbg = _rgb_from_fill(shp.fill)
                except Exception:
                    pass
                sline = None
                try:
                    if shp.line and shp.line.fill.type is not None and shp.line.color.rgb:
                        lr = shp.line.color.rgb
                        sline = (lr[0], lr[1], lr[2])
                except Exception:
                    pass
                if sbg is not None or sline is not None:
                    draw.rectangle([px, py, px + pw, py + ph], fill=sbg, outline=sline, width=1 if sline else 0)

                if shp.has_text_frame:
                    ty = py + 3
                    for para in shp.text_frame.paragraphs:
                        full_p = "".join(r.text for r in para.runs)
                        if not full_p.strip():
                            continue
                        all_text.append(full_p)
                        r0 = para.runs[0]
                        fsize = int((r0.font.size.pt if r0.font.size else 12) * dpi / 72.0)
                        fbold = bool(r0.font.bold)
                        fcol = (30, 41, 59)
                        try:
                            if r0.font.color and r0.font.color.rgb:
                                cr = r0.font.color.rgb
                                fcol = (cr[0], cr[1], cr[2])
                        except Exception:
                            pass
                        fnt = _load_font(fsize, bold=fbold)
                        avg_char_w = max(5, fsize * 0.52)
                        wrap_cols = max(12, int((pw - 10) / avg_char_w))
                        for raw_line in full_p.split("\n"):
                            for line in textwrap.wrap(raw_line, width=wrap_cols) or [""]:
                                draw.text((px + 6, ty), line, fill=fcol, font=fnt)
                                ty += int(fsize * 1.22)
                        ty += 4

        rendered_slides.append(img)

    # Save 4 crisp 2x3 contact sheets (covering all 20 slides at high readability!)
    cols, rows = 2, 3
    per_sheet = 5  # 5 slides per sheet? Better: 2x2 = 4 slides per sheet -> 5 crisp sheets!
    cols, rows = 2, 2
    per_sheet = 4
    tw, th = 780, int(780 * ch / cw)
    pad = 16
    sheet_paths = []
    for s_idx in range(0, len(rendered_slides), per_sheet):
        chunk = rendered_slides[s_idx:s_idx + per_sheet]
        canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad + 26), (226, 232, 240))
        draw = ImageDraw.Draw(canvas)
        for j, im in enumerate(chunk):
            r, c = divmod(j, cols)
            x = pad + c * (tw + pad)
            y = pad + r * (th + pad) + 20
            thumb = im.resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x, y))
            draw.rectangle([x - 1, y - 1, x + tw, y + th], outline=(71, 85, 105), width=2)
            draw.text((x + 6, y - 16), f"Slide {s_idx + j + 1:02d} / {len(rendered_slides)}", fill=(22, 43, 77))
        sp = out_dir / f"pptx_sheet_{s_idx // per_sheet + 1:02d}.png"
        canvas.save(sp)
        sheet_paths.append(str(sp))

    # Cross-check CSV MAE values appear in PPTX text
    joined = "\n".join(all_text)
    csv_mismatches = []
    with CSV_PATH.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            val_3dp = f"{float(row['verified_disp_mae_px']):.3f}"
            if val_3dp not in joined:
                csv_mismatches.append((row["scene_id"], row["method"], val_3dp))

    return {
        "slide_count": len(prs.slides),
        "missing_notes_slides": missing_notes,
        "out_of_bounds_shapes": oob_issues,
        "aspect_ratio_issues": aspect_issues,
        "csv_mae_not_found_in_slides": csv_mismatches,
        "contact_sheets": sheet_paths,
    }


if __name__ == "__main__":
    res = {"pdf": qa_pdf(), "pptx": qa_pptx()}
    print(json.dumps(res, indent=2))
