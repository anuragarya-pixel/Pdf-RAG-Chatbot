"""Page-at-a-time local OCR. No PDF data is written to a shared filename."""

import math
import os
import shutil
import subprocess
import threading
from io import BytesIO
from pathlib import Path

# PDFium is process-global and must not be called concurrently by Streamlit sessions.
_RENDER_LOCK = threading.Lock()


def find_tesseract():
    configured = os.getenv("TESSERACT_CMD", "").strip().strip('"')
    if configured:
        return shutil.which(configured)
    found = shutil.which("tesseract")
    if found or os.name != "nt":
        return found
    for variable, subdir in [("ProgramFiles", ""), ("LOCALAPPDATA", "Programs")]:
        if os.getenv(variable):
            path = Path(os.environ[variable]) / subdir / "Tesseract-OCR" / "tesseract.exe"
            if path.is_file():
                return str(path)
    return None


def _render(data, index):
    with _RENDER_LOCK:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(data)
        try:
            page = pdf[index]
            try:
                w, h = page.get_size()
                if not all(math.isfinite(n) and n > 0 for n in (w, h)):
                    raise ValueError("Invalid page geometry")
                scale = min(3.5, math.sqrt(10_000_000 / (w * h)), 5000 / max(w, h))
                bitmap = page.render(scale=scale, grayscale=True)
                try:
                    buf = BytesIO()
                    bitmap.to_pil().save(buf, format="PNG")
                    return buf.getvalue()
                finally:
                    bitmap.close()
            finally:
                page.close()
        finally:
            pdf.close()


def read_scan(data, index, executable):
    image = _render(data, index)
    result = subprocess.run(
        [executable, "stdin", "stdout", "-l", "eng", "--dpi", "250"],
        input=image,
        capture_output=True,
        timeout=45,
        check=True,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return result.stdout.decode("utf-8", errors="replace").strip()
