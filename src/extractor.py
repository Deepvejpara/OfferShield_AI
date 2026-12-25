"""Document extraction pipeline: PDF text extraction, EML parsing, and OCR."""

from __future__ import annotations

import email
import io
from dataclasses import dataclass, field
from email import policy
from typing import Optional

from PIL import Image


@dataclass
class ExtractedDocument:
    """Normalized representation of an uploaded offer letter, email, or screenshot."""

    source_name: str
    file_type: str  # pdf, image, email, text
    extracted_text: str = ""
    email_headers: dict[str, str] = field(default_factory=dict)
    raw_bytes: Optional[bytes] = None
    mime_type: Optional[str] = None
    ocr_used: bool = False
    ocr_warning: Optional[str] = None
    page_count: int = 1


def _try_ocr_image(image: Image.Image) -> tuple[str, Optional[str]]:
    """Run Tesseract OCR on a PIL Image with graceful fallback if unavailable."""
    try:
        import pytesseract

        text = pytesseract.image_to_string(image)
        return text.strip(), None
    except ImportError:
        return (
            "",
            "pytesseract is not installed. Use Gemini Multimodal mode or install pytesseract + Tesseract OCR.",
        )
    except Exception as exc:
        return (
            "",
            f"Local Tesseract OCR unavailable ({exc}). Gemini Multimodal can still read the image directly.",
        )


def extract_from_pdf(file_bytes: bytes, filename: str) -> ExtractedDocument:
    """Extract text from PDF via pdfplumber/pypdf, falling back to OCR if scanned."""
    text_parts: list[str] = []
    page_count = 0

    # Primary: pdfplumber
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text_parts.append(page_text.strip())
    except Exception:
        pass

    # Fallback: pypdf
    if not text_parts:
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(file_bytes))
            page_count = len(reader.pages)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text_parts.append(page_text.strip())
        except Exception:
            pass

    extracted_text = "\n\n".join(text_parts).strip()
    ocr_used = False
    ocr_warning = None

    # Scanned PDF fallback: render pages and run OCR
    if len(extracted_text) < 40:
        ocr_texts: list[str] = []
        try:
            import pypdfium2 as pdfium

            pdf_doc = pdfium.PdfDocument(file_bytes)
            page_count = max(page_count, len(pdf_doc))
            for idx in range(min(len(pdf_doc), 5)):
                pil_img = pdf_doc[idx].render(scale=2.0).to_pil()
                page_ocr, warn = _try_ocr_image(pil_img)
                if warn and not ocr_warning:
                    ocr_warning = warn
                if page_ocr:
                    ocr_texts.append(page_ocr)
            if ocr_texts:
                extracted_text = "\n\n".join(ocr_texts).strip()
                ocr_used = True
        except Exception as exc:
            ocr_warning = (
                f"Scanned PDF detected; local raster OCR skipped ({exc}). "
                "Gemini Multimodal can analyze the PDF directly."
            )

    return ExtractedDocument(
        source_name=filename,
        file_type="pdf",
        extracted_text=extracted_text,
        raw_bytes=file_bytes,
        mime_type="application/pdf",
        ocr_used=ocr_used,
        ocr_warning=ocr_warning,
        page_count=max(1, page_count),
    )


def extract_from_image(file_bytes: bytes, filename: str, mime_type: str) -> ExtractedDocument:
    """Extract text from screenshot via OCR while preserving raw bytes for multimodal AI."""
    image = Image.open(io.BytesIO(file_bytes))
    ocr_text, ocr_warning = _try_ocr_image(image)
    return ExtractedDocument(
        source_name=filename,
        file_type="image",
        extracted_text=ocr_text,
        raw_bytes=file_bytes,
        mime_type=mime_type,
        ocr_used=bool(ocr_text),
        ocr_warning=ocr_warning,
        page_count=1,
    )


def extract_from_eml(file_bytes: bytes, filename: str) -> ExtractedDocument:
    """Parse .eml file headers (From, Reply-To, Return-Path, Subject) and body text."""
    msg = email.message_from_bytes(file_bytes, policy=policy.default)
    headers = {
        "From": str(msg.get("From", "") or ""),
        "Reply-To": str(msg.get("Reply-To", "") or ""),
        "Return-Path": str(msg.get("Return-Path", "") or ""),
        "Subject": str(msg.get("Subject", "") or ""),
        "Date": str(msg.get("Date", "") or ""),
    }

    body_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition", ""))
            if ctype == "text/plain" and "attachment" not in disp:
                try:
                    body_parts.append(part.get_content())
                except Exception:
                    pass
    else:
        try:
            body_parts.append(msg.get_content())
        except Exception:
            body_parts.append(file_bytes.decode("utf-8", errors="replace"))

    body = "\n".join(p.strip() for p in body_parts if isinstance(p, str) and p.strip())
    return ExtractedDocument(
        source_name=filename,
        file_type="email",
        extracted_text=body,
        email_headers={k: v for k, v in headers.items() if v},
        raw_bytes=file_bytes,
        mime_type="message/rfc822",
        page_count=1,
    )


def extract_from_text(text: str, source_name: str = "Pasted Content") -> ExtractedDocument:
    """Wrap pasted email or offer text in an ExtractedDocument."""
    return ExtractedDocument(
        source_name=source_name,
        file_type="text",
        extracted_text=text.strip(),
        mime_type="text/plain",
        page_count=1,
    )


def extract_uploaded_file(uploaded_file) -> ExtractedDocument:
    """Dispatch Streamlit UploadedFile to the appropriate extractor."""
    filename = uploaded_file.name
    lower_name = filename.lower()
    file_bytes = uploaded_file.getvalue()

    if lower_name.endswith(".pdf"):
        return extract_from_pdf(file_bytes, filename)
    if lower_name.endswith(".eml"):
        return extract_from_eml(file_bytes, filename)
    if lower_name.endswith((".png", ".jpg", ".jpeg", ".webp")):
        ext = lower_name.rsplit(".", 1)[-1]
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        return extract_from_image(file_bytes, filename, mime)
    # Default plain text (.txt, .md, etc.)
    decoded = file_bytes.decode("utf-8", errors="replace")
    return extract_from_text(decoded, source_name=filename)
