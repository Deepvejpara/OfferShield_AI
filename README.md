# 🛡️ OfferShield_AI

**Explainable Recruitment Fraud Risk & Document Intelligence for Freshers**

OfferShield_AI helps students and job seekers screen suspicious interview calls, fraudulent job offers, and recruitment emails using a hybrid **Deterministic Heuristics + Multimodal AI (Gemini & Groq)** pipeline with strict **structured JSON output**.

> ⚠️ **Core Safety Principle:** OfferShield_AI **never** declares a job offer, email, or recruiter *legitimate* without independent verification. Even a low-risk score explicitly requires human verification through official company channels.

---

## ✨ Key Capabilities

- 📎 **Multi-Format Ingestion:** Upload offer letters (`.pdf`), recruitment emails (`.eml`, `.txt`), or chat/email screenshots (`.png`, `.jpg`, `.webp`), or paste raw text directly.
- 🔍 **PDF Extraction + OCR + Multimodal Vision:** Extracts text via `pdfplumber` / `pypdf`, falls back to `pypdfium2` + `pytesseract` OCR for scanned documents, and passes raw images/PDFs to **Gemini 2.5 Flash** or **Groq Vision** to catch visual anomalies.
- ⚡ **Dual-Provider AI Architecture:**
  - **Gemini (`google-genai`)**: Native multimodal inspection + Pydantic-enforced structured JSON output.
  - **Groq (`groq`)**: Ultra-fast Llama 3.3 70B text & Llama 4 Scout vision analysis in JSON mode.
  - **Dual-Model Cross-Check**: Runs both Gemini and Groq and conservatively reconciles risk scores and indicators.
- 🚩 **Explainable Risk Indicators:** Quotes exact evidence from the document, maps it to common fresher recruitment scam patterns, and explains **why each indicator matters** in plain language.
- ✅ **Interactive Verification Checklist:** Generates tailored independent verification steps (official careers portal, MCA/company registry, LinkedIn recruiter cross-check, domain WHOIS).
- 📦 **Structured JSON & Markdown Export:** Download validated Pydantic JSON reports or printable Markdown checklists.

---

## 🏗️ Project Architecture

```text
OfferShield_AI/
├── app.py                           # Streamlit UI & interactive verification dashboard
├── requirements.txt                 # Python dependencies
├── .env.example                     # API key template
├── .gitignore
├── README.md
├── src/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic v2 JSON schema & non-legitimacy guardrails
│   ├── extractor.py                 # PDF, EML, text & Tesseract OCR pipeline
│   ├── heuristics.py                # Deterministic scam pattern detector
│   ├── prompts.py                   # Epistemic-humility system & user prompts
│   └── llm_engine.py                # Gemini + Groq clients & dual-model merger
└── samples/
    ├── sample_suspicious_offer.txt  # Demo fraudulent offer letter
    └── sample_cautious_offer.txt    # Demo low-indicator offer (still requires verification)
```

---

## 🚀 Quick Start

```bash
# 1. Clone and enter the repository
git clone https://github.com/<your-username>/OfferShield_AI.git
cd OfferShield_AI

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure API keys
cp .env.example .env
# Edit .env and add GEMINI_API_KEY and/or GROQ_API_KEY

# 4. Run the Streamlit app
streamlit run app.py
```

*(Optional)* For local offline OCR on screenshots/scanned PDFs when using Groq text mode, install the **Tesseract OCR** system binary (`brew install tesseract` on macOS, `sudo apt install tesseract-ocr` on Ubuntu, or the UB Mannheim installer on Windows). Gemini Multimodal mode works directly on screenshots and PDFs even without local Tesseract.
