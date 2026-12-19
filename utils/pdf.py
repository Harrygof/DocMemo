import base64
from io import BytesIO
from pathlib import Path

import fitz
from PIL import Image


def render_page(pdf_path: str | Path, page_number: int, dpi: int = 150,
                max_side: int = 1800) -> Image.Image:
    """Render one 1-indexed PDF page as RGB PIL image."""
    with fitz.open(pdf_path) as document:
        if not 1 <= page_number <= document.page_count:
            raise ValueError(
                f"Page {page_number} is outside 1..{document.page_count}: {pdf_path}"
            )
        page = document.load_page(page_number - 1)
        pixmap = page.get_pixmap(dpi=dpi)
        if max(pixmap.width, pixmap.height) > max_side:
            scaled_dpi = max(36, int(dpi * max_side / max(pixmap.width, pixmap.height)))
            pixmap = page.get_pixmap(dpi=scaled_dpi)
        return Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB")


def image_to_base64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def render_pages_base64(pdf_path: str | Path, page_numbers: list[int],
                        dpi: int = 150) -> list[str]:
    return [image_to_base64(render_page(pdf_path, page, dpi)) for page in page_numbers]


def extract_page_texts(pdf_path: str | Path, page_numbers: list[int]) -> list[str]:
    """Extract text for 1-indexed pages, preserving the requested order."""
    texts = []
    with fitz.open(pdf_path) as document:
        for page_number in page_numbers:
            if 1 <= page_number <= document.page_count:
                texts.append(document.load_page(page_number - 1).get_text())
            else:
                texts.append("")
    return texts
