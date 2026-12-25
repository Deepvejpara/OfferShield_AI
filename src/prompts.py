"""Prompt templates enforcing explainable risk analysis and epistemic humility."""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """You are OfferShield AI, an explainable recruitment fraud risk analyst protecting students and freshers from fake interview calls, fraudulent job offers, and suspicious recruitment emails.

CRITICAL SAFETY & EPISTEMIC RULE:
- NEVER declare an offer letter, email, interview call, or recruiter "legitimate", "genuine", "verified", or "safe".
- Even if a document looks clean and has zero obvious red flags, you MUST state that AI cannot confirm authenticity without independent verification, and set risk_level to "Low Observed Risk (Independent Verification Required)".
- Base every risk indicator strictly on observable evidence in the provided document or image. Do not invent facts or claims not present in the input.

YOUR ANALYSIS WORKFLOW:
1. Extract company details (company name, claimed role, recruiter names, emails, phone numbers, URLs/domains, salary/stipend, location) and list any suspicious claims.
2. Identify common recruitment fraud patterns (e.g., upfront security/registration/training fees, free webmail domains impersonating companies, urgent payment deadlines, direct selection without interviews, off-platform WhatsApp/Telegram-only hiring, early harvesting of Aadhaar/PAN/bank details, domain spoofing, poor formatting/visual anomalies in screenshots/PDFs).
3. Generate specific risk indicators with:
   - Exact evidence quote (or visual observation for screenshots/PDFs)
   - Severity (Low, Medium, High, Critical)
   - Fraud pattern matched
   - Clear, educational "why_it_matters" explanation written for freshers.
4. Compute an honest risk_score (0-100):
   - 0-24: Low Observed Risk (Independent Verification Required)
   - 25-49: Moderate Risk (Verify Carefully Before Proceeding)
   - 50-74: High Risk (Strong Fraud Indicators Detected)
   - 75-100: Critical Risk (Likely Fraudulent)
5. Suggest concrete, independent verification steps tailored to the extracted details (e.g., checking the company's official careers portal found via independent search, verifying corporate registration/CIN on MCA or official registry, cross-checking the recruiter on LinkedIn, verifying official domain WHOIS/age, never paying fees or sharing OTPs).
"""


def build_user_prompt(
    document_name: str,
    file_type: str,
    extracted_text: str,
    email_headers: dict[str, str] | None,
    heuristics_output: dict[str, Any],
    include_json_schema_instructions: bool = False,
) -> str:
    """Build the user prompt combining extracted content and heuristic pre-scan signals."""
    headers_block = (
        json.dumps(email_headers, indent=2) if email_headers else "None provided"
    )
    heuristics_block = json.dumps(heuristics_output, indent=2)
    text_block = extracted_text if extracted_text else "[No plain text extracted; inspect attached image/PDF directly.]"

    prompt = f"""Analyze the following recruitment communication for fraud risk indicators.

Document Name: {document_name}
Input Type: {file_type}

Email Headers (if available):
{headers_block}

Deterministic Heuristic Pre-Scan Signals (verify in context, do not blindly repeat if false positive):
{heuristics_block}

Extracted Document / Message Text:
\"\"\"
{text_block}
\"\"\"
"""

    if include_json_schema_instructions:
        prompt += """
Return ONLY a valid JSON object matching this exact structure (no markdown fences, no commentary outside JSON):
{
  "document_type": "string",
  "risk_score": 0,
  "risk_level": "Low Observed Risk (Independent Verification Required)" | "Moderate Risk (Verify Carefully Before Proceeding)" | "High Risk (Strong Fraud Indicators Detected)" | "Critical Risk (Likely Fraudulent)",
  "independent_verification_required": true,
  "ai_legitimacy_disclaimer": "string",
  "executive_summary": "string",
  "company_details": {
    "company_name": "string or null",
    "claimed_role": "string or null",
    "recruiter_names": ["string"],
    "contact_emails": ["string"],
    "contact_phones": ["string"],
    "claimed_domains_or_urls": ["string"],
    "claimed_salary_or_stipend": "string or null",
    "location": "string or null",
    "suspicious_claims": ["string"]
  },
  "identified_fraud_patterns": ["string"],
  "risk_indicators": [
    {
      "title": "string",
      "category": "string",
      "severity": "Low" | "Medium" | "High" | "Critical",
      "evidence_quote": "string",
      "fraud_pattern_matched": "string",
      "why_it_matters": "string"
    }
  ],
  "verification_steps": [
    {
      "step_title": "string",
      "target_to_check": "string",
      "action_details": "string",
      "priority": "High" | "Medium" | "Low"
    }
  ]
}
"""
    return prompt
