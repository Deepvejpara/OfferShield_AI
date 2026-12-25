"""Free-tier friendly Gemini and Groq API engine with auto-fallback and structured JSON."""

from __future__ import annotations

import base64
import io
import json
import time
from typing import Any, List

from PIL import Image

from src.extractor import ExtractedDocument
from src.prompts import SYSTEM_PROMPT, build_user_prompt
from src.schemas import (
    CompanyDetails,
    OfferAnalysisReport,
    Priority,
    RiskIndicator,
    RiskLevel,
    Severity,
    VerificationStep,
)

# Verified free-tier friendly model order (fast, low-cost, generous free quotas)
GEMINI_FREE_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]

GROQ_FREE_TEXT_MODELS = [
    "llama-3.1-8b-instant",       # Highest free-tier TPM/RPM headroom
    "llama-3.3-70b-versatile",    # Stronger reasoning, lower free TPM
]

GROQ_FREE_VISION_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
]

DEFAULT_GEMINI_MODEL = GEMINI_FREE_MODELS[0]
DEFAULT_GROQ_TEXT_MODEL = GROQ_FREE_TEXT_MODELS[0]
DEFAULT_GROQ_VISION_MODEL = GROQ_FREE_VISION_MODELS[0]

# Free-tier token safety caps
MAX_TEXT_CHARS_GROQ = 7500
MAX_TEXT_CHARS_GEMINI = 24000
MAX_IMAGE_EDGE_PX = 1280


def _truncate_text(text: str, limit: int) -> str:
    """Keep prompt text within free-tier TPM limits while preserving start & end."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    return (
        text[:head]
        + "\n\n[... middle section truncated to stay within free-tier token limits ...]\n\n"
        + text[-tail:]
    )


def _compress_image_bytes(raw_bytes: bytes) -> tuple[bytes, str]:
    """Resize and JPEG-compress screenshots so free-tier vision APIs stay fast and under size caps."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    img.thumbnail((MAX_IMAGE_EDGE_PX, MAX_IMAGE_EDGE_PX))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82, optimize=True)
    return buf.getvalue(), "image/jpeg"


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "rate limit",
            "rate_limit",
            "quota",
            "resource_exhausted",
            "too many requests",
            "tokens per minute",
        )
    )


def _extract_json_block(raw: str) -> dict[str, Any]:
    """Parse JSON safely even if a model wraps it in markdown fences."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()
    return json.loads(cleaned)


def analyze_offline_heuristics(
    doc: ExtractedDocument,
    heuristics_output: dict[str, Any],
    reason: str = "Offline Heuristic Mode (No API Key Used)",
) -> OfferAnalysisReport:
    """Zero-API fallback that produces a structured OfferAnalysisReport from deterministic rules."""
    hits = heuristics_output.get("hits", [])
    severity_weights = {"Critical": 35, "High": 22, "Medium": 12, "Low": 6}
    score = min(95, sum(severity_weights.get(h["severity"], 10) for h in hits))

    indicators: List[RiskIndicator] = []
    for h in hits:
        sev = Severity(h["severity"]) if h["severity"] in ("Low", "Medium", "High", "Critical") else Severity.MEDIUM
        indicators.append(
            RiskIndicator(
                title=h["title"],
                category=h["category"],
                severity=sev,
                evidence_quote=h["matched_evidence"],
                fraud_pattern_matched=h["category"],
                why_it_matters=h["why_it_matters"],
            )
        )

    steps = [
        VerificationStep(
            step_title="Verify Company & Job Opening Independently",
            target_to_check=", ".join(heuristics_output.get("url_domains", [])) or "Claimed Employer",
            action_details=(
                "Search the company name on a search engine (do not click links from the message) "
                "and verify the role on their official careers page."
            ),
            priority=Priority.HIGH,
        ),
        VerificationStep(
            step_title="Check Sender Email Domain & Corporate Registry",
            target_to_check=", ".join(heuristics_output.get("emails", [])) or "Recruiter Contact",
            action_details=(
                "Confirm the sender uses an official corporate domain and cross-check the company's "
                "registration (e.g., MCA CIN lookup in India) and recruiter profile on LinkedIn."
            ),
            priority=Priority.HIGH,
        ),
        VerificationStep(
            step_title="Never Pay Fees or Share Sensitive Documents Early",
            target_to_check="Payment / KYC Requests",
            action_details=(
                "Do not pay any registration, laptop, training, or refundable deposit fee, and do not "
                "share Aadhaar, PAN, bank details, or OTPs before independent verification."
            ),
            priority=Priority.HIGH,
        ),
    ]

    summary = (
        f"Deterministic rule-based screening detected {len(hits)} risk signal(s) in {doc.source_name}. "
        "Add a free Gemini or Groq API key for deeper multimodal & contextual AI analysis, and always "
        "verify this communication independently through official company channels."
    )

    return OfferAnalysisReport(
        document_type=f"{doc.file_type.upper()} Document",
        risk_score=score,
        risk_level=RiskLevel.LOW_OBSERVED_RISK,  # Normalized by Pydantic validator
        executive_summary=summary,
        company_details=CompanyDetails(
            contact_emails=heuristics_output.get("emails", []),
            contact_phones=heuristics_output.get("phones", []),
            claimed_domains_or_urls=heuristics_output.get("urls", []),
        ),
        identified_fraud_patterns=list(dict.fromkeys(h["category"] for h in hits)),
        risk_indicators=indicators,
        verification_steps=steps,
        provider_used=reason,
        heuristic_signals=hits,
    )


def analyze_with_gemini(
    doc: ExtractedDocument,
    heuristics_output: dict[str, Any],
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> OfferAnalysisReport:
    """Analyze text, screenshots, or PDFs using free-tier Gemini with automatic model fallback."""
    if not api_key:
        raise ValueError("Gemini API key is missing. Get a free key from Google AI Studio.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    safe_text = _truncate_text(doc.extracted_text, MAX_TEXT_CHARS_GEMINI)
    user_prompt = build_user_prompt(
        document_name=doc.source_name,
        file_type=doc.file_type,
        extracted_text=safe_text,
        email_headers=doc.email_headers,
        heuristics_output=heuristics_output,
        include_json_schema_instructions=False,
    )

    contents: list[Any] = [user_prompt]
    if doc.raw_bytes and doc.mime_type in ("image/png", "image/jpeg", "image/webp"):
        comp_bytes, comp_mime = _compress_image_bytes(doc.raw_bytes)
        contents.append(types.Part.from_bytes(data=comp_bytes, mime_type=comp_mime))
    elif doc.raw_bytes and doc.mime_type == "application/pdf":
        # Only send raw PDF bytes when small (< 4 MB) or when text extraction was sparse
        if len(doc.raw_bytes) < 4 * 1024 * 1024 or len(doc.extracted_text) < 100:
            contents.append(types.Part.from_bytes(data=doc.raw_bytes, mime_type="application/pdf"))

    # Try selected model first, then fall back to lighter free-tier Gemini models on 429/quota
    candidate_models = [model] + [m for m in GEMINI_FREE_MODELS if m != model]
    last_error: Exception | None = None

    for idx, candidate in enumerate(candidate_models):
        try:
            response = client.models.generate_content(
                model=candidate,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=OfferAnalysisReport,
                    temperature=0.1,
                ),
            )
            report = OfferAnalysisReport.model_validate_json(response.text)
            report.provider_used = f"Gemini Free Tier ({candidate})"
            report.heuristic_signals = heuristics_output.get("hits", [])
            return report
        except Exception as exc:
            last_error = exc
            if _is_rate_limit_error(exc) and idx < len(candidate_models) - 1:
                time.sleep(1.5)
                continue
            # If a model isn't available on the user's free tier, try next candidate
            if "not found" in str(exc).lower() or "404" in str(exc):
                continue
            raise

    raise RuntimeError(f"All free-tier Gemini models hit rate limits or errors: {last_error}")


def analyze_with_groq(
    doc: ExtractedDocument,
    heuristics_output: dict[str, Any],
    api_key: str,
    text_model: str = DEFAULT_GROQ_TEXT_MODEL,
    vision_model: str = DEFAULT_GROQ_VISION_MODEL,
) -> OfferAnalysisReport:
    """Analyze extracted text or screenshots using free-tier Groq with automatic fallback."""
    if not api_key:
        raise ValueError("Groq API key is missing. Get a free key from console.groq.com.")

    from groq import Groq

    client = Groq(api_key=api_key)

    safe_text = _truncate_text(doc.extracted_text, MAX_TEXT_CHARS_GROQ)
    user_prompt = build_user_prompt(
        document_name=doc.source_name,
        file_type=doc.file_type,
        extracted_text=safe_text,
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
        comp_bytes, comp_mime = _compress_image_bytes(doc.raw_bytes)
        b64_img = base64.b64encode(comp_bytes).decode("utf-8")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{comp_mime};base64,{b64_img}"},
                    },
                ],
            },
        ]
        candidate_models = [vision_model]
    else:
        if not safe_text.strip():
            raise ValueError(
                "No text could be extracted for Groq text analysis (likely a scanned PDF without "
                "local Tesseract OCR). Switch to Gemini Free Tier or install Tesseract OCR."
            )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        candidate_models = [text_model] + [m for m in GROQ_FREE_TEXT_MODELS if m != text_model]

    last_error: Exception | None = None
    for idx, candidate in enumerate(candidate_models):
        try:
            completion = client.chat.completions.create(
                model=candidate,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=2048,
            )
            raw_json = completion.choices[0].message.content or "{}"
            data = _extract_json_block(raw_json)
            report = OfferAnalysisReport.model_validate(data)
            report.provider_used = f"Groq Free Tier ({candidate})"
            report.heuristic_signals = heuristics_output.get("hits", [])
            return report
        except Exception as exc:
            last_error = exc
            if _is_rate_limit_error(exc) and idx < len(candidate_models) - 1:
                time.sleep(1.5)
                continue
            raise

    raise RuntimeError(f"All free-tier Groq models hit rate limits or errors: {last_error}")


def analyze_auto_free_tier(
    doc: ExtractedDocument,
    heuristics_output: dict[str, Any],
    gemini_key: str,
    groq_key: str,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    groq_text_model: str = DEFAULT_GROQ_TEXT_MODEL,
    groq_vision_model: str = DEFAULT_GROQ_VISION_MODEL,
) -> tuple[OfferAnalysisReport, str | None]:
    """
    Smart free-tier router:
    1. Uses whichever free API key is provided (prefers Gemini for PDFs/screenshots, Groq for fast text).
    2. If the first free key hits a rate limit, automatically falls back to the second free key.
    3. If both fail or no key is provided, falls back to Offline Heuristic Mode so analysis never crashes.
    """
    notes: list[str] = []

    has_gemini = bool(gemini_key and gemini_key.strip())
    has_groq = bool(groq_key and groq_key.strip())

    if not has_gemini and not has_groq:
        return (
            analyze_offline_heuristics(
                doc,
                heuristics_output,
                reason="Offline Heuristic Mode (Add a Free Gemini or Groq Key for AI Analysis)",
            ),
            "No API key entered — ran instant offline rule-based fraud screening.",
        )

    # Prefer Gemini for PDFs/screenshots when both keys exist; otherwise use whichever key is present
    order: list[str] = []
    if doc.file_type in ("pdf", "image"):
        if has_gemini:
            order.append("gemini")
        if has_groq:
            order.append("groq")
    else:
        if has_groq:
            order.append("groq")
        if has_gemini:
            order.append("gemini")

    for provider in order:
        try:
            if provider == "gemini":
                rep = analyze_with_gemini(doc, heuristics_output, gemini_key, model=gemini_model)
                return rep, (" | ".join(notes) if notes else None)
            rep = analyze_with_groq(
                doc,
                heuristics_output,
                groq_key,
                text_model=groq_text_model,
                vision_model=groq_vision_model,
            )
            return rep, (" | ".join(notes) if notes else None)
        except Exception as exc:
            notes.append(f"{provider.title()} free tier failed ({exc})")

    fallback = analyze_offline_heuristics(
        doc,
        heuristics_output,
        reason="Offline Heuristic Fallback (Free API Quota / Rate Limit Reached)",
    )
    return fallback, " | ".join(notes) + " — fell back to offline heuristic screening."


def merge_dual_reports(
    gemini_report: OfferAnalysisReport,
    groq_report: OfferAnalysisReport,
) -> tuple[OfferAnalysisReport, dict[str, Any]]:
    """Combine Gemini and Groq analyses conservatively (takes the higher risk score)."""
    combined_score = max(gemini_report.risk_score, groq_report.risk_score)
    score_gap = abs(gemini_report.risk_score - groq_report.risk_score)

    patterns = list(
        dict.fromkeys(
            gemini_report.identified_fraud_patterns + groq_report.identified_fraud_patterns
        )
    )

    seen_titles: set[str] = set()
    merged_indicators = []
    for ind in gemini_report.risk_indicators + groq_report.risk_indicators:
        key = ind.title.strip().lower()
        if key not in seen_titles:
            seen_titles.add(key)
            merged_indicators.append(ind)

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
        risk_level=gemini_report.risk_level,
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
