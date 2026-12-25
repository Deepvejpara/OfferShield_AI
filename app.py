"""OfferShield AI — Recruitment Fraud Risk & Document Intelligence App."""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.extractor import ExtractedDocument, extract_from_text, extract_uploaded_file
from src.heuristics import run_heuristics
from src.llm_engine import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_TEXT_MODEL,
    DEFAULT_GROQ_VISION_MODEL,
    analyze_with_gemini,
    analyze_with_groq,
    merge_dual_reports,
)
from src.schemas import MANDATORY_DISCLAIMER, OfferAnalysisReport, RiskLevel, Severity

load_dotenv()

SAMPLES_DIR = Path(__file__).parent / "samples"

st.set_page_config(
    page_title="OfferShield AI — Job Offer Risk Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.risk-banner {
    padding: 1rem 1.25rem;
    border-radius: 0.65rem;
    margin-bottom: 1rem;
    border-left: 6px solid;
}
.risk-critical { background-color: rgba(220, 38, 38, 0.12); border-color: #dc2626; }
.risk-high     { background-color: rgba(234, 88, 12, 0.12); border-color: #ea580c; }
.risk-moderate { background-color: rgba(202, 138, 4, 0.12); border-color: #ca8a04; }
.risk-low      { background-color: rgba(37, 99, 235, 0.10); border-color: #2563eb; }
.guardrail-box {
    background-color: rgba(15, 23, 42, 0.06);
    border: 1px solid rgba(100, 116, 139, 0.35);
    border-radius: 0.6rem;
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.92rem;
}
.badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.35rem;
}
.badge-critical { background: #fee2e2; color: #991b1b; }
.badge-high     { background: #ffedd5; color: #9a3412; }
.badge-medium   { background: #fef9c3; color: #854d0e; }
.badge-low      { background: #dbeafe; color: #1e40af; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _severity_badge(sev: Severity | str) -> str:
    val = sev.value if isinstance(sev, Severity) else str(sev)
    cls = {
        "Critical": "badge-critical",
        "High": "badge-high",
        "Medium": "badge-medium",
        "Low": "badge-low",
    }.get(val, "badge-low")
    return f'<span class="badge {cls}">{val}</span>'


def _risk_banner_class(level: RiskLevel) -> str:
    return {
        RiskLevel.CRITICAL_RISK: "risk-critical",
        RiskLevel.HIGH_RISK: "risk-high",
        RiskLevel.MODERATE_RISK: "risk-moderate",
        RiskLevel.LOW_OBSERVED_RISK: "risk-low",
    }.get(level, "risk-moderate")


def _report_to_markdown(report: OfferAnalysisReport) -> str:
    lines = [
        "# OfferShield AI — Risk Analysis Report",
        "",
        f"> **Mandatory Disclaimer:** {report.ai_legitimacy_disclaimer}",
        "",
        f"- **Document Type:** {report.document_type}",
        f"- **Observed Risk Score:** {report.risk_score}/100",
        f"- **Risk Classification:** {report.risk_level.value}",
        f"- **Independent Verification Required:** Yes",
        f"- **Engine:** {report.provider_used}",
        "",
        "## Executive Summary",
        report.executive_summary,
        "",
        "## Extracted Company & Claim Details",
        f"- **Company Name:** {report.company_details.company_name or 'Not detected'}",
        f"- **Claimed Role:** {report.company_details.claimed_role or 'Not detected'}",
        f"- **Salary / Stipend:** {report.company_details.claimed_salary_or_stipend or 'Not detected'}",
        f"- **Location:** {report.company_details.location or 'Not detected'}",
        f"- **Emails:** {', '.join(report.company_details.contact_emails) or 'None'}",
        f"- **Phones:** {', '.join(report.company_details.contact_phones) or 'None'}",
        f"- **URLs / Domains:** {', '.join(report.company_details.claimed_domains_or_urls) or 'None'}",
        "",
        "## Risk Indicators & Why They Matter",
    ]
    if not report.risk_indicators:
        lines.append("- No specific fraud indicators were extracted, but independent verification is still required.")
    for idx, ind in enumerate(report.risk_indicators, start=1):
        lines.extend(
            [
                f"### {idx}. {ind.title} ({ind.severity.value} — {ind.category})",
                f"- **Evidence:** `{ind.evidence_quote}`",
                f"- **Fraud Pattern:** {ind.fraud_pattern_matched}",
                f"- **Why It Matters:** {ind.why_it_matters}",
                "",
            ]
        )

    lines.append("## Independent Verification Checklist")
    for step in report.verification_steps:
        lines.append(
            f"- [ ] **[{step.priority.value}] {step.step_title}** ({step.target_to_check}): {step.action_details}"
        )
    return "\n".join(lines)


def _load_sample(filename: str) -> str:
    path = SAMPLES_DIR / filename
    return path.read_text(encoding="utf-8") if path.exists() else ""


# ---------- Sidebar Configuration ----------
with st.sidebar:
    st.title("🛡️ OfferShield AI")
    st.caption("Explainable Recruitment Fraud Risk Screening for Freshers")

    provider = st.radio(
        "AI Analysis Engine",
        options=[
            "Gemini (Multimodal + Structured JSON)",
            "Groq (Ultra-Fast LLM + OCR)",
            "Dual-Model Cross-Check (Gemini + Groq)",
        ],
        index=0,
        help="Gemini inspects PDFs & screenshots directly; Groq runs ultra-fast Llama analysis; Dual-Model cross-checks both.",
    )

    st.subheader("API Keys")
    gemini_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Loaded from GEMINI_API_KEY in .env if set.",
    )
    groq_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Loaded from GROQ_API_KEY in .env if set.",
    )

    with st.expander("Model Settings", expanded=False):
        gemini_model = st.text_input("Gemini Model", value=DEFAULT_GEMINI_MODEL)
        groq_text_model = st.text_input("Groq Text Model", value=DEFAULT_GROQ_TEXT_MODEL)
        groq_vision_model = st.text_input("Groq Vision Model", value=DEFAULT_GROQ_VISION_MODEL)

    st.subheader("Quick Demo Samples")
    col_s1, col_s2 = st.columns(2)
    if col_s1.button("🚨 Suspicious Offer", use_container_width=True):
        st.session_state["pasted_text"] = _load_sample("sample_suspicious_offer.txt")
        st.session_state["sample_loaded"] = "Suspicious Offer Letter"
    if col_s2.button("📄 Neutral Offer", use_container_width=True):
        st.session_state["pasted_text"] = _load_sample("sample_cautious_offer.txt")
        st.session_state["sample_loaded"] = "Low-Indicator Offer Letter"

    st.markdown("---")
    st.info(
        "**Core Principle:** OfferShield AI never declares an offer *legitimate*. "
        "It surfaces risk indicators and guides independent human verification."
    )


# ---------- Main Header ----------
st.title("🛡️ OfferShield AI")
st.markdown(
    "Upload a job offer letter, recruitment email, or chat/call screenshot to extract company details, "
    "detect common fresher recruitment scam patterns, understand **why each red flag matters**, and "
    "get an actionable independent verification checklist."
)

st.markdown(
    f'<div class="guardrail-box"><strong>⚠️ Epistemic Safety Guardrail:</strong> {MANDATORY_DISCLAIMER}</div>',
    unsafe_allow_html=True,
)

# ---------- Input Section ----------
tab_upload, tab_paste = st.tabs(["📎 Upload File (PDF / Screenshot / EML / TXT)", "📋 Paste Email or Message"])

extracted_doc: ExtractedDocument | None = None

with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload offer letter, email (.eml/.txt), or screenshot (.png/.jpg/.webp)",
        type=["pdf", "png", "jpg", "jpeg", "webp", "eml", "txt"],
    )
    if uploaded_file is not None:
        extracted_doc = extract_uploaded_file(uploaded_file)
        if extracted_doc.file_type == "image" and extracted_doc.raw_bytes:
            st.image(extracted_doc.raw_bytes, caption=extracted_doc.source_name, width=420)
        if extracted_doc.ocr_warning:
            st.warning(extracted_doc.ocr_warning)

with tab_paste:
    pasted_text = st.text_area(
        "Paste recruitment email, WhatsApp/Telegram message, or offer letter text",
        value=st.session_state.get("pasted_text", ""),
        height=220,
        placeholder="Paste the full email text, headers, or offer details here...",
    )
    if pasted_text.strip() and extracted_doc is None:
        label = st.session_state.get("sample_loaded", "Pasted Recruitment Message")
        extracted_doc = extract_from_text(pasted_text, source_name=label)

analyze_clicked = st.button("🔍 Analyze Recruitment Risk", type="primary", use_container_width=True)

if analyze_clicked:
    if extracted_doc is None or (not extracted_doc.extracted_text and not extracted_doc.raw_bytes):
        st.error("Please upload a file or paste recruitment text before running the analysis.")
    else:
        heuristics_out = run_heuristics(
            extracted_doc.extracted_text, extracted_doc.email_headers
        )
        try:
            with st.spinner("Running hybrid heuristic + AI document risk analysis..."):
                dual_comparison = None
                if provider.startswith("Gemini"):
                    report = analyze_with_gemini(
                        extracted_doc, heuristics_out, gemini_key, model=gemini_model
                    )
                elif provider.startswith("Groq"):
                    report = analyze_with_groq(
                        extracted_doc,
                        heuristics_out,
                        groq_key,
                        text_model=groq_text_model,
                        vision_model=groq_vision_model,
                    )
                else:
                    g_rep = analyze_with_gemini(
                        extracted_doc, heuristics_out, gemini_key, model=gemini_model
                    )
                    q_rep = analyze_with_groq(
                        extracted_doc,
                        heuristics_out,
                        groq_key,
                        text_model=groq_text_model,
                        vision_model=groq_vision_model,
                    )
                    report, dual_comparison = merge_dual_reports(g_rep, q_rep)

                st.session_state["latest_report"] = report
                st.session_state["latest_doc"] = extracted_doc
                st.session_state["latest_heuristics"] = heuristics_out
                st.session_state["dual_comparison"] = dual_comparison
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

# ---------- Results Dashboard ----------
if "latest_report" in st.session_state:
    report: OfferAnalysisReport = st.session_state["latest_report"]
    doc_used: ExtractedDocument = st.session_state["latest_doc"]
    dual_comp = st.session_state.get("dual_comparison")

    banner_cls = _risk_banner_class(report.risk_level)
    st.markdown(
        f"""
        <div class="risk-banner {banner_cls}">
            <h3 style="margin:0 0 0.35rem 0;">{report.risk_level.value}</h3>
            <p style="margin:0;">{report.executive_summary}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observed Risk Score", f"{report.risk_score} / 100")
    m2.metric("Risk Indicators Found", len(report.risk_indicators))
    m3.metric("Heuristic Pre-Scan Hits", len(report.heuristic_signals))
    m4.metric("Verification Steps", len(report.verification_steps))

    if dual_comp:
        st.caption(
            f"Dual-Model Cross-Check — Gemini: **{dual_comp['gemini_score']}/100** | "
            f"Groq: **{dual_comp['groq_score']}/100** | "
            f"Agreement: **{dual_comp['agreement']}** (Δ {dual_comp['score_difference']} pts)"
        )

    r_tab1, r_tab2, r_tab3, r_tab4 = st.tabs(
        [
            "🚩 Risk Indicators & Explanations",
            "🏢 Extracted Company & Claims",
            "✅ Independent Verification Checklist",
            "📦 Structured JSON & Export",
        ]
    )

    with r_tab1:
        if report.identified_fraud_patterns:
            st.markdown("**Common Fraud Patterns Identified:**")
            st.write(" • ".join(f"`{p}`" for p in report.identified_fraud_patterns))

        if not report.risk_indicators:
            st.info(
                "No explicit red flags were detected in the supplied text/image. "
                "**This does NOT prove the offer is legitimate** — complete the verification checklist."
            )
        else:
            for idx, ind in enumerate(report.risk_indicators, start=1):
                with st.expander(
                    f"{idx}. [{ind.severity.value}] {ind.title} — {ind.category}",
                    expanded=(ind.severity in (Severity.CRITICAL, Severity.HIGH)),
                ):
                    st.markdown(
                        f"{_severity_badge(ind.severity)} **{ind.category}** · Pattern: *{ind.fraud_pattern_matched}*",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**Observed Evidence:**\n> {ind.evidence_quote}")
                    st.markdown(f"**Why This Indicator Matters:**\n{ind.why_it_matters}")

    with r_tab2:
        cd = report.company_details
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Organization & Offer Metadata")
            st.write(f"**Company Name:** {cd.company_name or 'Not stated'}")
            st.write(f"**Claimed Role:** {cd.claimed_role or 'Not stated'}")
            st.write(f"**Salary / Stipend:** {cd.claimed_salary_or_stipend or 'Not stated'}")
            st.write(f"**Location:** {cd.location or 'Not stated'}")
            st.write(f"**Recruiter / Signatories:** {', '.join(cd.recruiter_names) or 'Not stated'}")
        with c2:
            st.markdown("#### Contact Channels & Domains")
            st.write(f"**Emails:** {', '.join(cd.contact_emails) or 'None found'}")
            st.write(f"**Phones:** {', '.join(cd.contact_phones) or 'None found'}")
            st.write(f"**Domains / URLs:** {', '.join(cd.claimed_domains_or_urls) or 'None found'}")

        if cd.suspicious_claims:
            st.markdown("#### Suspicious Claims Extracted")
            for claim in cd.suspicious_claims:
                st.markdown(f"- {claim}")

        if report.heuristic_signals:
            with st.expander("Rule-Based Heuristic Pre-Scan Signals", expanded=False):
                for h in report.heuristic_signals:
                    st.markdown(
                        f"- **[{h['severity']}] {h['title']}**: `{h['matched_evidence']}` — {h['why_it_matters']}"
                    )

        with st.expander("Raw Extracted Text & Email Headers", expanded=False):
            if doc_used.email_headers:
                st.json(doc_used.email_headers)
            st.text(doc_used.extracted_text or "(Multimodal image/PDF analyzed directly)")

    with r_tab3:
        st.markdown(
            "Complete these independent checks **outside** the links and phone numbers given in the offer:"
        )
        for idx, step in enumerate(report.verification_steps, start=1):
            st.checkbox(
                f"**[{step.priority.value}] {step.step_title}** — Check: *{step.target_to_check}*\n\n{step.action_details}",
                key=f"verify_step_{idx}",
            )

    with r_tab4:
        json_str = report.model_dump_json(indent=2)
        md_str = _report_to_markdown(report)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇️ Download Structured JSON Report",
            data=json_str,
            file_name="offershield_report.json",
            mime="application/json",
            use_container_width=True,
        )
        dl2.download_button(
            "⬇️ Download Markdown Verification Report",
            data=md_str,
            file_name="offershield_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.json(json.loads(json_str))
