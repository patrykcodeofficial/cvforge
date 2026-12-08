"""Graceful WeasyPrint PDF export and real A4 page counting.

On Linux/Docker with GTK/Pango installed, renders real A4 PDF bytes and measures exact
rendered pages. On bare Windows without GTK libraries, degrades gracefully without crashing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PdfMeasurement:
    available: bool
    pages: int | None = None


def is_weasyprint_available() -> bool:
    """Return True if WeasyPrint and its native Pango/Cairo libraries can be imported."""
    try:
        import weasyprint  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


def render_pdf_bytes(html: str) -> bytes | None:
    """Render HTML to A4 PDF bytes using WeasyPrint, or return None if unavailable."""
    try:
        import weasyprint

        doc = weasyprint.HTML(string=html).render()
        return doc.write_pdf()
    except (ImportError, OSError):
        return None


def measure_weasyprint_pages(html: str) -> PdfMeasurement:
    """Measure exact rendered page count via WeasyPrint when available."""
    try:
        import weasyprint

        doc = weasyprint.HTML(string=html).render()
        return PdfMeasurement(available=True, pages=len(doc.pages))
    except (ImportError, OSError):
        return PdfMeasurement(available=False, pages=None)
