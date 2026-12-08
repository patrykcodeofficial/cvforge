"""Graceful WeasyPrint PDF export and real A4 page counting with bounded concurrency.

On Linux/Docker with GTK/Pango installed, renders real A4 PDF bytes under an
`asyncio.Semaphore(2)` guard so concurrent requests cannot OOM a 0.5 GiB container.
On bare Windows without GTK libraries, degrades gracefully without crashing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

PDF_RENDER_SEMAPHORE = asyncio.Semaphore(2)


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


async def render_pdf_bytes_async(html: str) -> bytes | None:
    """Bounded-concurrency async wrapper around WeasyPrint for 0.5 GiB containers."""
    async with PDF_RENDER_SEMAPHORE:
        return await asyncio.to_thread(render_pdf_bytes, html)


def measure_weasyprint_pages(html: str) -> PdfMeasurement:
    """Measure exact rendered page count via WeasyPrint when available."""
    try:
        import weasyprint

        doc = weasyprint.HTML(string=html).render()
        return PdfMeasurement(available=True, pages=len(doc.pages))
    except (ImportError, OSError):
        return PdfMeasurement(available=False, pages=None)


async def measure_weasyprint_pages_async(html: str) -> PdfMeasurement:
    """Bounded-concurrency async wrapper around WeasyPrint page counting."""
    async with PDF_RENDER_SEMAPHORE:
        return await asyncio.to_thread(measure_weasyprint_pages, html)
