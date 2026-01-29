from __future__ import annotations
from pathlib import Path
from typing import Callable, Tuple
import openpyxl
import pandas as pd
from docx import Document
from openpyxl.worksheet.worksheet import Worksheet
from pypdf import PdfReader

SUPPORTED = {".txt", ".pdf", ".docx", ".xlsx", ".xlsm", ".xls"}

LoaderFn = Callable[[Path], Tuple[str, str]]

def load_text_from_file(path: str) -> Tuple[str, str]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".doc":
        raise ValueError("Legacy .doc not supported. Convert to .docx first (LibreOffice/Word)")
    loader = _get_loader(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(SUPPORTED)}")

    return loader(p)


def _get_loader(ext: str) -> LoaderFn | None:
    loaders: dict[str, LoaderFn] = {
        ".txt": _load_txt,
        ".pdf": _load_pdf,
        ".docx": _load_docx,
        ".xlsx": _load_xlsx_like,
        ".xlsm": _load_xlsx_like,
        ".xls": _load_xls_legacy,
    }

    return loaders.get(ext)


def _load_txt(p: Path) -> Tuple[str, str]:
    return p.read_text(encoding="utf-8", errors="ignore"), "text/plain"


def _load_pdf(p: Path) -> Tuple[str, str]:
    reader = PdfReader(str(p))
    parts: list[str] = [(page.extract_text() or "") for page in reader.pages]

    return "\n".join(parts), "application/pdf"

def _load_docx(p: Path) -> Tuple[str, str]:
    doc = Document(str(p))
    parts: list[str] = [para.text for para in doc.paragraphs]

    return "\n".join(parts), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

def _load_xlsx_like(p: Path) -> Tuple[str, str]:
    wb = openpyxl.load_workbook(str(p), data_only=True)
    parts: list[str] = []

    for ws in wb.worksheets:
        parts.append(f"### SHEET: {ws.title}")
        parts.extend(_iter_sheet_lines(ws))

    return "\n".join(parts), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

def _iter_sheet_lines(ws: Worksheet) -> list[str]:
    lines: list[str] = []

    for row in ws.iter_rows(values_only=True):
        vals = ["" if v is None else str(v) for v in row]
        line = "\t".join(vals).strip()
        if line:
            lines.append(line)

    return lines

def _load_xls_legacy(p: Path) -> Tuple[str, str]:
    parts: list[str] = []
    xls = pd.ExcelFile(str(p), engine="xlrd")

    for sheet in xls.sheet_names:
        df = xls.parse(sheet_name=sheet)
        parts.append(f"### SHEET: {sheet}")
        parts.append(df.to_csv(index=False, sep="\t").strip())

    return "\n".join(parts), "application/vnd.ms-excel"
