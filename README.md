# ticket-triage-pipeline

A clean, robust, and replayable AI-powered customer support ticket triage pipeline built with Python 3.11+, [google-genai](https://github.com/googleapis/python-genai), [Pydantic](https://docs.pydantic.dev/), and [python-dotenv](https://github.com/theskumar/python-dotenv).

The pipeline classifies support tickets into dynamic categories and urgency levels, deterministically routes low-confidence and malformed tickets to human review, generates safe draft replies for auto-triaged tickets, saves all execution artifacts, computes evaluation metrics, and verifies outputs with a dedicated validator.

---

## Features

- **Dynamic Schema Ingestion**: Never hardcodes categories or urgency levels; dynamically loads and validates against any schema fixture.
- **Explicit State Transitions**: 11-stage logged state machine tracking every phase of the pipeline.
- **Resilient Recovery**: Two-tier model output parsing (fence/brace extraction + single retry with strict formatting prompt) preventing unexpected crashes.
- **Deterministic Routing**: Clear thresholding (default `0.65`) routing low-confidence or model-flagged requests to `human_review`.
- **Safe Draft Responses**: Strict safety guardrails preventing hallucinations, promises, resolution claims, credential requests, or financial advice.
- **Evaluation & Metrics**: Automatically computes category and urgency accuracy, auto vs. human triage counts, and handles missing ground-truth labels gracefully.
- **Privacy & Security First**: Zero secrets committed; prompts are audited via SHA-256 hashes in `llm_calls.jsonl`.
- **Offline Dry-Run Mode**: Full testability and artifact generation without making external LLM calls.

---

## Prerequisites

- **Python 3.11+**
- (Optional for live runs) **Google Gemini API Key** from [Google AI Studio](https://aistudio.google.com/)

---

## Installation

1. **Clone the repository and enter the directory**:
   ```bash
   cd ticket-triage-pipeline
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Configuration (`.env`)

1. Copy the `.env.example` file to create your `.env`:
   ```bash
   cp .env.example .env
   ```

2. Open `.env` and paste your Gemini API key:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

> **Note**: For local unit testing and dry-run execution, an API key is **not required**.

---

## Usage

### 1. Running the Pipeline

Run the pipeline using the default fixtures (`tickets.json` and `label_schema.json`):

```bash
python main.py --tickets tickets.json --schema label_schema.json --output-dir artifacts
```

#### CLI Options:
| Flag | Default | Description |
|---|---|---|
| `--tickets` | `tickets.json` | Path to customer tickets JSON fixture |
| `--schema` | `label_schema.json` | Path to label schema JSON fixture |
| `--output-dir` | `artifacts` | Directory where output artifacts will be saved |
| `--model` | `gemini-2.5-flash` | Gemini model name |
| `--confidence-threshold` | `0.65` | Minimum confidence score required for auto-triage |
| `--dry-run` | `False` | Execute offline without calling the LLM; routes to human review with valid artifacts |

#### Dry-Run Example:
```bash
python main.py --tickets tickets.json --schema label_schema.json --output-dir artifacts --dry-run
```

---

### 2. Validating Artifacts

Verify that all output artifacts exist, are valid JSON/JSONL, comply with the schema, and maintain internal consistency:

```bash
python validate.py --tickets tickets.json --schema label_schema.json --output-dir artifacts
```

Exit code is `0` on success and non-zero (`1`) on any schema, routing, or data mismatch.

---

### 3. Running Unit Tests

Run the comprehensive unit test suite using standard Python `unittest` (no pytest required):

```bash
python -m unittest discover -s tests -v
```

---

## Generated Artifacts

Running the pipeline populates the `--output-dir` (default `artifacts/`) with 7 artifacts:

1. **`artifacts/preprocessed_tickets.json`**:
   JSON array of cleaned tickets containing `ticket_id`, `original_text`, `cleaned_text`, `char_count`, and `word_count`.
2. **`artifacts/routing_decisions.json`**:
   JSON array of routing decisions for each ticket:
   ```json
   {
     "ticket_id": "TICK-101",
     "route": "auto_triage",
     "confidence": 0.92,
     "routing_reason": "High confidence (0.92 >= threshold 0.65) with valid label assignments"
   }
   ```
3. **`artifacts/triage_results.json`**:
   Complete triage results with predicted labels, customer replies (for `auto_triage`), or internal escalation notes (for `human_review`):
   ```json
   {
     "ticket_id": "TICK-101",
     "predicted_category": "billing_inquiry",
     "predicted_urgency": "high",
     "confidence": 0.92,
     "route": "auto_triage",
     "customer_reply": "Thank you for contacting us regarding your invoice. We acknowledge the billing discrepancy and have flagged this for immediate investigation.",
     "internal_note": null
   }
   ```
4. **`artifacts/prediction_comparison.json`**:
   Per-ticket comparison between expected ground-truth labels and predicted labels, including correctness booleans.
5. **`artifacts/evaluation_report.json`**:
   Aggregate performance metrics:
   ```json
   {
     "total_tickets": 5,
     "auto_triage_count": 4,
     "human_review_count": 1,
     "parse_or_validation_failure_count": 0,
     "category_accuracy": 1.0,
     "urgency_accuracy": 1.0,
     "metadata": {
       "expected_labels_present": true,
       "category_evaluable_count": 5,
       "urgency_evaluable_count": 5,
       "category_omitted_count": 0,
       "urgency_omitted_count": 0,
       "notes": "Metrics computed against records where both expected label and usable prediction are available."
     }
   }
   ```
6. **`artifacts/confusion_summary.json`**:
   Category confusion matrix and actual mismatches list comparing expected and predicted categories.
7. **`artifacts/llm_calls.jsonl`**:
   Audit log of LLM calls with SHA-256 prompt hashes, timestamps, model identifiers, and output artifact paths (zero PII / customer message exposure).

---

## Security Note

- **No Secrets Committed**: `.env`, `.env.*`, and private credentials are excluded via `.gitignore`.
- **Privacy in Logs**: Raw prompts and customer messages are never written to `llm_calls.jsonl`. Only SHA-256 hashes of the prompts are recorded.
- **Safe Guardrails**: Generated customer replies are prohibited from asking for credentials (passwords, PINs, OTPs) or providing financial/legal commitments.
