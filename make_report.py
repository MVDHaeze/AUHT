# Author: Maxime Vanden Haezevelde
import nbformat
from pathlib import Path
from nbformat.v4 import new_notebook
import subprocess
import os
import sys
from pypdf import PdfWriter


BASE_DIR = Path(__file__).resolve().parent
NB_DIR = BASE_DIR / "notebooks" / "report"
MERGED_NB = BASE_DIR / "merged.ipynb"
BODY_PDF = BASE_DIR / "body.pdf"
COVER_PDF = BASE_DIR / "cover" / "cover.pdf"
FINAL_PDF = BASE_DIR / f"{BASE_DIR.name} report.pdf"

notebooks = sorted(NB_DIR.glob("*.ipynb"))
merged_nb = new_notebook()
merged_nb.cells = []

for nb_file in notebooks:
    notebook = nbformat.read(nb_file, as_version=4)
    merged_nb.cells.extend(notebook.cells)

nbformat.write(merged_nb, MERGED_NB)

subprocess.run(
    [
        sys.executable,
        "-m",
        "nbconvert",
        "--to",
        "pdf",
        "--TagRemovePreprocessor.remove_cell_tags",
        "{'hide_code'}",
        "--TagRemovePreprocessor.remove_input_tags",
        "{'remove_input'}",
        "--TagRemovePreprocessor.remove_all_outputs_tags",
        "{'remove_output'}",
        "--template", "latex",
        "--template-file", "mytemplate.tex.j2",
        str(MERGED_NB),
        "--output",
        BODY_PDF.stem,
    ],
    check=True,
)


writer = PdfWriter()
for pdf in (COVER_PDF, BODY_PDF):
    writer.append(str(pdf))
writer.write(FINAL_PDF)
writer.close()

MERGED_NB.unlink()
BODY_PDF.unlink()
