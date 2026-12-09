"""Graceful WeasyPrint PDF export and real A4 page counting with bounded concurrency.

On Linux/Docker with GTK/Pango installed, renders real A4 PDF bytes under an
`asyncio.Semaphore(1)` guard so concurrent requests cannot OOM a 0.5 GiB container.
On bare Windows without GTK libraries, degrades gracefully without crashing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

# Serialize WeasyPrint renders on 0.25 vCPU / 0.5 GiB containers to prevent OOM spikes
PDF_RENDER_SEMAPHORE = asyncio.Semaphore(1)


def _deny_external_url_fetcher(url: str, **_kwargs: Any) -> dict[str, Any]:
    """Block all external HTTP/file resource fetches during WeasyPrint rendering (SSRF/LFI guard)."""
    raise ValueError(f"External resource fetching is disabled for PDF rendering: {url}")


@dataclass(frozen=True)
class PdfMeasurement:
    available: bool
    pages: int | None = None


@lru_cache(maxsize=1)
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

        doc = weasyprint.HTML(string=html, url_fetcher=_deny_external_url_fetcher).render()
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

        doc = weasyprint.HTML(string=html, url_fetcher=_deny_external_url_fetcher).render()
        return PdfMeasurement(available=True, pages=len(doc.pages))
    except (ImportError, OSError):
        return PdfMeasurement(available=False, pages=None)


async def measure_weasyprint_pages_async(html: str) -> PdfMeasurement:
    """Bounded-concurrency async wrapper around WeasyPrint page counting."""
    async with PDF_RENDER_SEMAPHORE:
        return await asyncio.to_thread(measure_weasyprint_pages, html)
