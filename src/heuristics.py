"""Deterministic rule-based recruitment fraud heuristics."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, List

FREE_EMAIL_DOMAINS = {
    "gmail.com",
    "yahoo.com",
    "yahoo.co.in",
    "hotmail.com",
    "outlook.com",
    "live.com",
    "rediffmail.com",
    "proton.me",
    "protonmail.com",
    "icloud.com",
    "aol.com",
    "zoho.com",
    "gmx.com",
    "yandex.com",
}

SHORTENER_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "cutt.ly",
    "rb.gy",
    "shorturl.at",
    "wa.me",
    "t.me",
}

PATTERN_RULES: list[dict[str, Any]] = [
    {
        "id": "upfront_fee",
        "title": "Upfront Payment or Security Deposit Request",
        "category": "Upfront Payment / Fee",
        "severity": "Critical",
        "pattern": re.compile(
            r"\b(registration\s+fee|security\s+deposit|refundable\s+deposit|training\s+fee|"
            r"processing\s+fee|documentation\s+fee|laptop\s+deposit|kit\s+fee|joining\s+fee|"
            r"verification\s+fee|pay\s+(?:rs\.?|inr|₹|\$)\s*\d+|upi\s*id|gpay|phonepe|paytm)\b",
            re.IGNORECASE,
        ),
        "why_it_matters": (
            "Legitimate employers do not ask candidates to pay registration, training, "
            "laptop, or refundable security fees to receive or confirm a job offer."
        ),
    },
    {
        "id": "urgency_pressure",
        "title": "Artificial Urgency or Pressure Tactics",
        "category": "Urgency / Pressure Tactics",
        "severity": "High",
        "pattern": re.compile(
            r"\b(within\s+(?:\d+|two|four|six|twelve|twenty[- ]?four)\s+hours?|"
            r"today\s+only|immediate\s+payment|offer\s+will\s+expire|slot\s+will\s+be\s+cancelled|"
            r"urgent\s+confirmation|pay\s+immediately|act\s+now|last\s+chance)\b",
            re.IGNORECASE,
        ),
        "why_it_matters": (
            "Scammers create tight deadlines to stop freshers from researching the company "
            "or consulting mentors and family before acting."
        ),
    },
    {
        "id": "no_interview_claim",
        "title": "Direct Selection Without Formal Interview",
        "category": "Document / Process Anomaly",
        "severity": "High",
        "pattern": re.compile(
            r"\b(direct\s+selection|without\s+(?:any\s+)?interview|no\s+interview\s+required|"
            r"100%\s+job\s+guarantee|guaranteed\s+placement|shortlisted\s+directly|"
            r"selected\s+based\s+on\s+your\s+resume\s+only)\b",
            re.IGNORECASE,
        ),
        "why_it_matters": (
            "Reputable companies evaluate candidates through structured interviews before "
            "issuing an offer letter; instant selection is a classic advance-fee scam hook."
        ),
    },
    {
        "id": "unofficial_messaging",
        "title": "Off-Platform Messaging (WhatsApp / Telegram)",
        "category": "Unofficial Communication Channel",
        "severity": "Medium",
        "pattern": re.compile(
            r"\b(whatsapp|telegram|t\.me/|wa\.me/|signal\s+app|text\s+on\s+whatsapp)\b",
            re.IGNORECASE,
        ),
        "why_it_matters": (
            "While some recruiters use WhatsApp for quick scheduling, conducting interviews, "
            "collecting documents, or issuing offers solely on encrypted chat apps makes "
            "impersonation easy and leaves no official corporate audit trail."
        ),
    },
    {
        "id": "sensitive_data_harvesting",
        "title": "Early Request for Sensitive Identity or Banking Details",
        "category": "Sensitive Data Harvesting",
        "severity": "High",
        "pattern": re.compile(
            r"\b(aadhaar|aadhar|pan\s+card|bank\s+account\s+(?:number|details)|"
            r"ifsc|otp|cvv|debit\s+card|credit\s+card|upi\s+pin|net\s+banking|"
            r"cancelled\s+cheque|passbook)\b",
            re.IGNORECASE,
        ),
        "why_it_matters": (
            "Sharing Aadhaar, PAN, bank details, or OTPs before verifying the employer "
            "exposes candidates to identity theft and financial fraud."
        ),
    },
]

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})")
URL_REGEX = re.compile(r"https?://([a-zA-Z0-9.-]+)(?:/[^\s]*)?", re.IGNORECASE)
PHONE_REGEX = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4,5}")


@dataclass
class HeuristicHit:
    rule_id: str
    title: str
    category: str
    severity: str
    matched_evidence: str
    why_it_matters: str


def run_heuristics(text: str, email_headers: dict[str, str] | None = None) -> dict[str, Any]:
    """Run deterministic fraud pattern checks and extract raw contact artifacts."""
    combined = text or ""
    if email_headers:
        header_blob = "\n".join(f"{k}: {v}" for k, v in email_headers.items() if v)
        combined = f"{header_blob}\n{combined}"

    hits: List[HeuristicHit] = []
    emails = sorted(set(m.group(0).lower() for m in EMAIL_REGEX.finditer(combined)))
    email_domains = sorted(set(m.group(1).lower() for m in EMAIL_REGEX.finditer(combined)))
    urls = sorted(set(m.group(0) for m in URL_REGEX.finditer(combined)))
    url_domains = sorted(
        set(m.group(1).lower().removeprefix("www.") for m in URL_REGEX.finditer(combined))
    )
    phones = sorted(set(m.group(0).strip() for m in PHONE_REGEX.finditer(combined) if len(re.sub(r"\D", "", m.group(0))) >= 10))

    # 1. Regex pattern checks
    for rule in PATTERN_RULES:
        match = rule["pattern"].search(combined)
        if match:
            start = max(0, match.start() - 40)
            end = min(len(combined), match.end() + 40)
            snippet = combined[start:end].replace("\n", " ").strip()
            hits.append(
                HeuristicHit(
                    rule_id=rule["id"],
                    title=rule["title"],
                    category=rule["category"],
                    severity=rule["severity"],
                    matched_evidence=f"...{snippet}...",
                    why_it_matters=rule["why_it_matters"],
                )
            )

    # 2. Free email provider check
    free_emails = [e for e in emails if e.split("@", 1)[1] in FREE_EMAIL_DOMAINS]
    if free_emails:
        hits.append(
            HeuristicHit(
                rule_id="free_email_domain",
                title="Free / Personal Email Domain Used for Recruitment",
                category="Domain / Identity Mismatch",
                severity="High",
                matched_evidence=", ".join(free_emails[:3]),
                why_it_matters=(
                    "Established companies send official interview invites and offer letters "
                    "from their own corporate domain (e.g., @company.com), not free webmail "
                    "accounts like Gmail or Yahoo."
                ),
            )
        )

    # 3. URL shortener check
    short_links = [
        u for u in urls if any(short in u.lower() for short in SHORTENER_DOMAINS)
    ]
    if short_links:
        hits.append(
            HeuristicHit(
                rule_id="shortened_url",
                title="Shortened or Obfuscated Links Detected",
                category="Domain / Identity Mismatch",
                severity="Medium",
                matched_evidence=", ".join(short_links[:3]),
                why_it_matters=(
                    "Shortened links hide the true destination website and are commonly used "
                    "to route candidates to phishing forms or fake payment portals."
                ),
            )
        )

    # 4. Email header Reply-To / From mismatch
    if email_headers:
        from_val = email_headers.get("From", "")
        reply_val = email_headers.get("Reply-To", "")
        from_match = EMAIL_REGEX.search(from_val)
        reply_match = EMAIL_REGEX.search(reply_val)
        if from_match and reply_match:
            if from_match.group(1).lower() != reply_match.group(1).lower():
                hits.append(
                    HeuristicHit(
                        rule_id="reply_to_mismatch",
                        title="Email 'From' and 'Reply-To' Domains Do Not Match",
                        category="Domain / Identity Mismatch",
                        severity="High",
                        matched_evidence=f"From: {from_match.group(0)} | Reply-To: {reply_match.group(0)}",
                        why_it_matters=(
                            "Scammers sometimes spoof a legitimate company's From address while "
                            "routing replies to an attacker-controlled inbox."
                        ),
                    )
                )

    return {
        "emails": emails,
        "email_domains": email_domains,
        "urls": urls,
        "url_domains": url_domains,
        "phones": phones,
        "hits": [asdict(h) for h in hits],
    }
