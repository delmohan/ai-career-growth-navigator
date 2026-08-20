"""
Resume PDF text extraction for AI Career Growth Navigator.

Supports:
1. Normal text-based PDFs using PyMuPDF
2. Scanned/image PDFs using Tesseract OCR
"""

from __future__ import annotations

import fitz
import pytesseract
from PIL import Image
from io import BytesIO


# Windows Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from a PDF using PyMuPDF and OCR fallback."""

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    document = fitz.open(stream=pdf_bytes, filetype="pdf")

    pages_text = []

    # ---------------------------------------------------------
    # STEP 1: Try normal PDF text extraction
    # ---------------------------------------------------------
    for page in document:
        text = page.get_text().strip()

        if text:
            pages_text.append(text)

    extracted_text = "\n\n".join(pages_text).strip()

    # ---------------------------------------------------------
    # STEP 2: If no text was found, use OCR
    # ---------------------------------------------------------
    if not extracted_text:

        ocr_pages = []

        for page_number, page in enumerate(document):

            # Render PDF page as an image
            pix = page.get_pixmap(
                matrix=fitz.Matrix(2, 2),
                alpha=False
            )

            # Convert PDF image to PIL image
            image_bytes = pix.tobytes("png")
            image = Image.open(BytesIO(image_bytes))

            # OCR
            text = pytesseract.image_to_string(
                image,
                config="--psm 6"
            ).strip()

            if text:
                ocr_pages.append(text)

        extracted_text = "\n\n".join(ocr_pages).strip()

    document.close()

    # ---------------------------------------------------------
    # STEP 3: Still nothing? Show useful error
    # ---------------------------------------------------------
    if not extracted_text:
        raise ValueError(
            "No readable text could be extracted from this PDF. "
            "Please upload a clearer PDF resume."
        )

    return extracted_text