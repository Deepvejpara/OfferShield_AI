"""Pydantic v2 schemas and epistemic safety guardrails for OfferShield AI."""

from __future__ import annotations

from enum import Enum
from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

MANDATORY_DISCLAIMER = (
    "AI analysis only flags observable risk indicators and cannot confirm that an "
    "offer, email, or interview call is legitimate. Always complete independent "
    "verification through official company channels before sharing personal data "
    "or making any decision."
)


class RiskLevel(str, Enum):
    """Risk bands intentionally exclude any 'Legitimate' or 'Safe' classification."""

    LOW_OBSERVED_RISK = "Low Observed Risk (Independent Verification Required)"
    MODERATE_RISK = "Moderate Risk (Verify Carefully Before Proceeding)"
    HIGH_RISK = "High Risk (Strong Fraud Indicators Detected)"
    CRITICAL_RISK = "Critical Risk (Likely Fraudulent)"


class Severity(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


class Priority(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class CompanyDetails(BaseModel):
    company_name: Optional[str] = Field(
        default=None, description="Name of the company or organization claimed in the message."
    )
    claimed_role: Optional[str] = Field(
        default=None, description="Job title, internship role, or position offered."
    )
    recruiter_names: List[str] = Field(
        default_factory=list, description="Names of recruiters, HR staff, or signatories mentioned."
    )
    contact_emails: List[str] = Field(
        default_factory=list, description="All email addresses found in headers or body."
    )
    contact_phones: List[str] = Field(
        default_factory=list, description="All phone or WhatsApp numbers found."
    )
    claimed_domains_or_urls: List[str] = Field(
        default_factory=list, description="Websites, portals, or links mentioned."
    )
    claimed_salary_or_stipend: Optional[str] = Field(
        default=None, description="Compensation, CTC, stipend, or joining bonus mentioned."
    )
    location: Optional[str] = Field(
        default=None, description="Claimed office address, city, or remote work arrangement."
    )
    suspicious_claims: List[str] = Field(
        default_factory=list,
        description="Specific claims that appear unusual, exaggerated, or require verification.",
    )


class RiskIndicator(BaseModel):
    title: str = Field(..., description="Short, clear title of the risk indicator.")
    category: str = Field(
        ...,
        description=(
            "Category such as Upfront Payment / Fee, Unofficial Communication Channel, "
            "Domain / Identity Mismatch, Urgency / Pressure Tactics, Unrealistic Compensation, "
            "Sensitive Data Harvesting, or Document / Process Anomaly."
        ),
    )
    severity: Severity = Field(..., description="Severity level: Low, Medium, High, or Critical.")
    evidence_quote: str = Field(
        ..., description="Exact quote or visual observation from the uploaded document."
    )
    fraud_pattern_matched: str = Field(
        ..., description="Common recruitment scam pattern this indicator resembles."
    )
    why_it_matters: str = Field(
        ...,
        description=(
            "Plain-language explanation for freshers on why this indicator is risky and "
            "how scammers exploit it."
        ),
    )


class VerificationStep(BaseModel):
    step_title: str = Field(..., description="Actionable title for the verification step.")
    target_to_check: str = Field(
        ..., description="Specific detail to verify (e.g., domain, CIN, recruiter profile, fee claim)."
    )
    action_details: str = Field(
        ..., description="Step-by-step instructions on how to independently verify this detail."
    )
    priority: Priority = Field(default=Priority.HIGH, description="Priority: High, Medium, or Low.")


class OfferAnalysisReport(BaseModel):
    """Structured JSON output schema for OfferShield AI."""

    document_type: str = Field(
        default="Unknown Recruitment Document",
        description="Type of input analyzed (e.g., Offer Letter PDF, Recruitment Email, Chat Screenshot).",
    )
    risk_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Overall observed risk score from 0 (no obvious red flags observed) to 100 (severe fraud indicators).",
    )
    risk_level: RiskLevel = Field(
        ...,
        description="Risk classification band; never claims legitimacy without independent verification.",
    )
    independent_verification_required: bool = Field(
        default=True,
        description="Always True. AI cannot declare a job offer legitimate without independent verification.",
    )
    ai_legitimacy_disclaimer: str = Field(
        default=MANDATORY_DISCLAIMER,
        description="Mandatory disclaimer clarifying AI limitations.",
    )
    executive_summary: str = Field(
        ...,
        description="Concise 2-4 sentence explanation of observed risk signals and why verification is needed.",
    )
    company_details: CompanyDetails = Field(default_factory=CompanyDetails)
    identified_fraud_patterns: List[str] = Field(
        default_factory=list,
        description="High-level list of common recruitment fraud patterns detected.",
    )
    risk_indicators: List[RiskIndicator] = Field(
        default_factory=list,
        description="Detailed list of risk indicators with evidence and plain-language explanations.",
    )
    verification_steps: List[VerificationStep] = Field(
        default_factory=list,
        description="Concrete independent verification steps the candidate should take.",
    )
    provider_used: str = Field(default="", description="AI provider/model used to produce this report.")
    heuristic_signals: List[dict[str, Any]] = Field(
        default_factory=list,
        description="Deterministic rule-based signals extracted before LLM analysis.",
    )

    @field_validator("risk_score", mode="before")
    @classmethod
    def clamp_risk_score(cls, value: Any) -> int:
        try:
            score = int(round(float(value)))
        except (TypeError, ValueError):
            return 50
        return max(0, min(100, score))

    @model_validator(mode="after")
    def enforce_epistemic_guardrails(self) -> "OfferAnalysisReport":
        """Enforce that AI never declares an offer legitimate without independent verification."""
        self.independent_verification_required = True
        self.ai_legitimacy_disclaimer = MANDATORY_DISCLAIMER

        # Align risk_level consistently with risk_score if needed
        if self.risk_score >= 75:
            self.risk_level = RiskLevel.CRITICAL_RISK
        elif self.risk_score >= 50:
            self.risk_level = RiskLevel.HIGH_RISK
        elif self.risk_score >= 25:
            self.risk_level = RiskLevel.MODERATE_RISK
        else:
            self.risk_level = RiskLevel.LOW_OBSERVED_RISK

        # Ensure at least one baseline verification step is always present
        if not self.verification_steps:
            self.verification_steps = [
                VerificationStep(
                    step_title="Verify via Official Company Careers Portal",
                    target_to_check=self.company_details.company_name or "Claimed Employer",
                    action_details=(
                        "Locate the company's official website independently through a search engine "
                        "(do not click links inside the message) and confirm the job opening and "
                        "official HR contact domain."
                    ),
                    priority=Priority.HIGH,
                )
            ]
        return self
