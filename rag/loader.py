"""Extract text with page-level OCR fallback, then chunk without losing page numbers."""

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag import config, ocr

PdfSource = str | Path | bytes | BinaryIO
OCR_MODES = ("Auto", "All pages", "Off")


def load_pdf(
    source: PdfSource,
    filename: str = "document.pdf",
    *,
    ocr_mode="Auto",
    notices=None,
    on_page=None,
) -> list[Document]:
    """Use OCR for empty or nearly empty pages. Keep native text on OCR failure."""
    if ocr_mode not in OCR_MODES:
        raise ValueError("Unknown OCR mode")
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    elif isinstance(source, bytes):
        data = source
    else:
        source.seek(0)
        data = source.read()
    reader = PdfReader(BytesIO(data))
    executable = ocr.find_tesseract() if ocr_mode != "Off" else None
    pages = []
    issues = {}
    total = len(reader.pages)
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        needs_scan = ocr_mode == "All pages" or (
            ocr_mode == "Auto" and sum(ch.isalnum() for ch in text) < 24
        )
        if on_page:
            on_page(number, total, bool(needs_scan and executable))
        meta = {"source": filename, "page": number}
        if needs_scan and executable:
            try:
                scan = ocr.read_scan(data, number - 1, executable)
                if scan and (ocr_mode == "All pages" or len(scan) > len(text)):
                    text = scan
                    meta["ocr"] = True
            except Exception:
                issues.setdefault("OCR failed or timed out", []).append(number)
        elif needs_scan:
            issues.setdefault("Tesseract unavailable", []).append(number)
        if text:
            pages.append(Document(page_content=text, metadata=meta))
        else:
            issues.setdefault("No readable text, skipped", []).append(number)
    if notices is not None:
        for reason, numbers in issues.items():
            label = ", ".join(map(str, numbers[:10])) + ("…" if len(numbers) > 10 else "")
            notices.append(f"{reason} on page(s) {label}.")
    return pages


def split_documents(
    pages: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Split pages into overlapping chunks. Each chunk keeps its page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks
