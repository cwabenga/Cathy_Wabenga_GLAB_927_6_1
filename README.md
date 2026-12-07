# GLAB 927.6.1: Mastering LangChain for Advanced Language Model Applications

**Author:** Cathy Wabenga  
**Course:** Per Scholas — AI Prompt Engineering (2026-CAX-255)  
**Model & Platform:** `openai/gpt-oss-20b` via Groq (`temperature=0.0`)  

An official Per Scholas assignment demonstrating secure Groq API configuration, controlled FAQ grounding, a three-stage sequential order-support workflow (`Extract -> Python Retrieve -> Grounded Response`), prompt optimization, and comparative evaluation inside a `uv`-managed Python package.

---

## Repository Structure

* `src/glab_927_6_1/__init__.py` — Package entry point (`glab-927-6-1`) invoking `run_all_tasks()`.
* `src/glab_927_6_1/langchain_workflows.py` — Complete implementation of Tasks 1–4, Pydantic schema validation (`OrderQueryExtraction`), deterministic Python database lookup (`retrieve_order`), latency logging, and structured JSON export.
* `results/glab_927_6_1_evaluation.json` — Timestamped execution record containing all verbatim prompts, extracted order identifiers, lookup statuses, latencies, and model responses.
* `tests/test_workflows.py` — Offline automated unit tests verifying order retrieval (`FOUND`, `NOT_FOUND`, `MISSING_ORDER_NUMBER`) and Pydantic extraction.
* `.env.example` — Safe environment template (`GROQ_API_KEY=your_groq_api_key_here`).

---

## Setup & Execution Instructions

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/cwabenga/Cathy_Wabenga_GLAB_927_6_1.git
   cd Cathy_Wabenga_GLAB_927_6_1
   uv sync --dev
   ```

2. **Configure environment variables locally (never commit `.env`):**
   ```bash
   cp .env.example .env
   # Edit .env and add your real GROQ_API_KEY
   ```

3. **Run unit tests and the full LangChain evaluation pipeline:**
   ```bash
   uv run pytest
   uv run glab-927-6-1
   ```

---

## Architecture: Three-Stage Sequential Order Support Workflow (Tasks 3 & 4)

To prevent ungrounded responses and ensure accurate order lookups, customer inquiries pass through three stages in `process_order_query()`:

1. **Stage 1 — Structured Information Extraction:** An LCEL extraction chain (`extract_prompt | llm | StrOutputParser()`) extracts the numeric `order_number` and `customer_intent`, validated against the `OrderQueryExtraction` Pydantic model (with a regex fallback).
2. **Stage 2 — Deterministic Python Database Retrieval:** `retrieve_order()` queries `SAMPLE_ORDERS` (`#4092`, `#4093`, `#5120`) in Python and returns an explicit status (`FOUND`, `NOT_FOUND`, or `MISSING_ORDER_NUMBER`) without relying on LLM memory.
3. **Stage 3 — Guardrailed Response Generation:** A policy-grounded LCEL response chain generates a concise customer support message strictly from the retrieved record and verified store policies, refusing to invent tracking URLs, delivery dates, or fake live agent transfers.

---

## Comparative Evaluation Results (`openai/gpt-oss-20b`, `temperature=0.0`)

### Task 2: Controlled FAQ Comparison (Identical Questions)

| Customer Query | Original Ungrounded Output | Grounded Policy Output | Observed Improvement |
| :--- | :--- | :--- | :--- |
| *"What are your standard business hours?"* | Fabricated *"Monday–Friday, 9:00 AM – 5:00 PM (your local time)"* and fake live chat. | Stated exact verified policy: *"Monday through Friday, 9:00 AM to 6:00 PM CST. We are closed on weekends."* | Eliminated fabricated hours and nonexistent chat channels. |
| *"Can I return a laptop I opened two weeks ago?"* | Produced a 400-word generic retail guide guessing 30–90 days and 10–15% fees. | Confirmed 30-day eligibility with receipt and exact 15% opened-item restocking fee in 3 sentences. | Enforced unambiguous policy rules and concise formatting. |
| *"Do you offer international shipping to Mars?"* | Answered playfully (*"only covers Earth"*) without stating actual geographic limits. | Clarified company scope (*"We don't ship outside North America"*) and gave support email. | Grounded out-of-scope refusal in real shipping boundaries. |

### Tasks 3 & 4: Original vs. Optimized 3-Stage Order Support Workflow (Identical Queries)

All 5 benchmark queries achieved **5/5 (100%) accurate Stage 1 extraction and Stage 2 database lookup** (`results/glab_927_6_1_evaluation.json`). Optimizing Stage 3 eliminated hallucinations observed in the original workflow:

| Customer Query | Lookup Status | Original Workflow Weaknesses | Optimized Workflow Result |
| :--- | :--- | :--- | :--- |
| *"Where is my order #4092?"* | `FOUND` (`#4092`) | Invented fake tracking URL (`fastshipexpress.com/track/4092`), fake phone (`1-800-555-1234`), and promised to file a carrier claim. | Reported delayed status and Friday 5:00 PM estimate accurately in 2 sentences with verified support email. |
| *"What is happening with order #4093?"* | `FOUND` (`#4093`) | Added unverified promise to personally monitor shipment and send email alerts. | Accurately reported `Processing` status with unassigned carrier and standard 3–5 business day shipping policy. |
| *"Where is order #9999?"* | `NOT_FOUND` (`#9999`) | Verbose generic apology lacking clear verification steps. | Clearly stated order `#9999` was not found without leaking data from `#4092`, and asked customer to verify the ID. |
| *"Where is my package?"* | `MISSING_ORDER_NUMBER` | Generic response without structured missing-ID handling. | Politely requested the customer's 4-digit order number before attempting lookup. |
| *"Can you guarantee delivery tomorrow?"* | `MISSING_ORDER_NUMBER` | Risk of hedging or implying expedited options without policy grounding. | Explicitly declined next-day guarantee per verified shipping policy (3–5 business days only). |

---

## Technical Limitations & Future Safeguards

1. **Authentication & Authorization:** `SAMPLE_ORDERS` is an in-memory dictionary used for demonstration; a production system must verify customer identity (session token or email/ZIP match) before returning order records.
2. **No Live Escalation Backend:** Because this CLI application cannot open tickets or transfer live chats, Stage 3 prompts explicitly prohibit claiming that an agent transfer has occurred.
3. **LLM Extraction Variance:** Stage 1 uses `temperature=0.0` and Pydantic validation with a regex fallback to guard against malformed JSON on ambiguous inputs.
