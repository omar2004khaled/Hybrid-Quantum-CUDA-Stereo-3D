# Academic Research Report — LaTeX Source & Compilation Guide

**Title:** Hybrid Quantum–CUDA Stereo 3D Reconstruction  
**Author:** Omar Khaled Hussein (Student ID: 22010962)  
**Institution:** Alexandria University, Faculty of Engineering, Department of Computer and Systems Engineering  
**Compiled Deliverable:** [`research_report.pdf`](research_report.pdf)

---

## Directory Contents

- `main.tex` — Master LaTeX document (title page, abstract, front matter, 10 chapters, bibliography, appendix).
- `style.sty` — Custom academic typography, page layout, `fancyhdr`, `booktabs`, `titlesec`, and callout styling.
- `references.bib` — Verified BibTeX bibliography (21 genuine peer-reviewed / arXiv references).
- `chapters/ch01_introduction.tex` through `chapters/ch10_conclusion_future_work.tex` — Complete modular chapter files.
- `chapters/appendix_ibm_jobs.tex` — Verified IBM Quantum job ledger summary and offline/online reproduction commands.
- `figures/` — 31 high-resolution (260–300 DPI) architecture diagrams, performance charts, disparity/error comparisons, and 3D reconstruction sheets.
- `research_report.pdf` — Final compiled and visually audited PDF.

---

## Compilation Instructions

Requires a standard LaTeX distribution (MiKTeX or TeX Live) with `pdflatex` and `bibtex` (or `latexmk`).

### Windows PowerShell (MiKTeX / TeX Live)
```powershell
cd final_submission\report
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
Copy-Item -Force main.pdf research_report.pdf
```

### Linux / macOS (`latexmk`)
```bash
cd final_submission/report
latexmk -pdf -interaction=nonstopmode main.tex
cp main.pdf research_report.pdf
```

### Updating Placeholders Before Official Submission
In `main.tex`, replace the three clearly marked title-page placeholders (`[Supervisor Name]`, `[Course Code / Academic Year]`, `[Submission Date]`) and re-run the compilation commands above.
