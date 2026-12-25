"""Gemini and Groq API integration with structured JSON output and dual-model cross-check."""

from __future__ import annotations

import base64
import json
from typing import Any, Optional

from src.extractor import ExtractedDocument
from src.prompts import SYSTEM_PROMPT, build_user_prompt
from src.schemas import OfferAnalysisReport

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_TEXT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"


def analyze_with_gemini(
    doc: ExtractedDocument,
    heuristics_output: dict[str, Any],
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> OfferAnalysisReport:
    """Analyze text, screenshots, or PDFs using Google Gemini with native structured JSON output."""
    if not api_key:
        raise ValueError("Gemini API key is missing. Set GEMINI_API_KEY in .env or the sidebar.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    user_prompt = build_user_prompt(
        document_name=doc.source_name,
        file_type=doc.file_type,
        extracted_text=doc.extracted_text,
        email_headers=doc.email_headers,
        heuristics_output=heuristics_output,
        include_json_schema_instructions=False,
    )

    contents: list[Any] = [user_prompt]
    # Attach raw image or PDF bytes for true multimodal inspection (logos, layout, scanned text)
    if doc.raw_bytes and doc.mime_type in (
        "image/png",
        "image/jpeg",
        "image/webp",
        "application/pdf",
    ):
        contents.append(
            types.Part.from_bytes(data=doc.raw_bytes, mime_type=doc.mime_type)
        )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=OfferAnalysisReport,
            temperature=0.1,
        ),
    )

    report = OfferAnalysisReport.model_validate_json(response.text)
    report.provider_used = f"Gemini ({model})"
    report.heuristic_signals = heuristics_output.get("hits", [])
    return report


def analyze_with_groq(
    doc: ExtractedDocument,
    heuristics_output: dict[str, Any],
    api_key: str,
    text_model: str = DEFAULT_GROQ_TEXT_MODEL,
    vision_model: str = DEFAULT_GROQ_VISION_MODEL,
) -> OfferAnalysisReport:
    """Analyze extracted text or image screenshots using Groq with JSON mode."""
    if not api_key:
        raise ValueError("Groq API key is missing. Set GROQ_API_KEY in .env or the sidebar.")

    from groq import Groq

    client = Groq(api_key=api_key)

    user_prompt = build_user_prompt(
        document_name=doc.source_name,
        file_type=doc.file_type,
        extracted_text=doc.extracted_text,
        email_headers=doc.email_headers,
        heuristics_output=heuristics_output,
        include_json_schema_instructions=True,
    )

    use_vision = (
        doc.file_type == "image"
        and doc.raw_bytes is not None
        and doc.mime_type in ("image/png", "image/jpeg", "image/webp")
    )

    if use_vision:
        b64_img = base64.b64encode(doc.raw_bytes).decode("utf-8")
        chosen_model = vision_model
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{doc.mime_type};base64,{b64_img}"},
                    },
                ],
            },
        ]
    else:
        if not doc.extracted_text.strip():
            raise ValueError(
                "No text could be extracted for Groq text analysis (likely a scanned PDF without "
                "local Tesseract OCR). Switch to Gemini Multimodal or install Tesseract OCR."
            )
        chosen_model = text_model
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    completion = client.chat.completions.create(
        model=chosen_model,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    raw_json = completion.choices[0].message.content or "{}"
    data = json.loads(raw_json)
    report = OfferAnalysisReport.model_validate(data)
    report.provider_used = f"Groq ({chosen_model})"
    report.heuristic_signals = heuristics_output.get("hits", [])
    return report


def merge_dual_reports(
    gemini_report: OfferAnalysisReport,
    groq_report: OfferAnalysisReport,
) -> tuple[OfferAnalysisReport, dict[str, Any]]:
    """Combine Gemini and Groq analyses conservatively (takes the higher risk score)."""
    combined_score = max(gemini_report.risk_score, groq_report.risk_score)
    score_gap = abs(gemini_report.risk_score - groq_report.risk_score)

    # Deduplicate fraud patterns
    patterns = list(
        dict.fromkeys(
            gemini_report.identified_fraud_patterns + groq_report.identified_fraud_patterns
        )
    )

    # Merge indicators by normalized title
    seen_titles: set[str] = set()
    merged_indicators = []
    for ind in gemini_report.risk_indicators + groq_report.risk_indicators:
        key = ind.title.strip().lower()
        if key not in seen_titles:
            seen_titles.add(key)
            merged_indicators.append(ind)

    # Merge verification steps by normalized title
    seen_steps: set[str] = set()
    merged_steps = []
    for step in gemini_report.verification_steps + groq_report.verification_steps:
        key = step.step_title.strip().lower()
        if key not in seen_steps:
            seen_steps.add(key)
            merged_steps.append(step)

    merged = OfferAnalysisReport(
        document_type=gemini_report.document_type or groq_report.document_type,
        risk_score=combined_score,
        risk_level=gemini_report.risk_level,  # Re-computed by validator from combined_score
        executive_summary=(
            f"Dual-model cross-check completed. Gemini scored {gemini_report.risk_score}/100 "
            f"and Groq scored {groq_report.risk_score}/100 (conservative combined score: "
            f"{combined_score}/100). {gemini_report.executive_summary}"
        ),
        company_details=gemini_report.company_details,
        identified_fraud_patterns=patterns,
        risk_indicators=merged_indicators,
        verification_steps=merged_steps,
        provider_used=f"Dual-Model ({gemini_report.provider_used} + {groq_report.provider_used})",
        heuristic_signals=gemini_report.heuristic_signals,
    )

    comparison = {
        "gemini_score": gemini_report.risk_score,
        "groq_score": groq_report.risk_score,
        "score_difference": score_gap,
        "agreement": "High" if score_gap <= 15 else ("Moderate" if score_gap <= 30 else "Divergent"),
        "gemini_indicators_count": len(gemini_report.risk_indicators),
        "groq_indicators_count": len(groq_report.risk_indicators),
    }
    return merged, comparison
