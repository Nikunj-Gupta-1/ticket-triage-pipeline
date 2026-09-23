# Design Note: AI-Powered Support-Ticket Triage Pipeline

## 1. Architecture Overview

`ticket-triage-pipeline` is a deterministic, replayable customer support triage system built on Python 3.11+, Pydantic, and Google GenAI (`google-genai`). The system is architected as an explicit multi-stage pipeline that ingests raw tickets, cleans text, queries an LLM with dynamic schema constraints, enforces strict deterministic routing, produces guarded draft responses, logs prompt hashes, computes evaluation metrics, and verifies artifact integrity.

```
                           +----------------------+
                           |     tickets.json     |
                           |  label_schema.json   |
                           +----------+-----------+
                                      |
                                      v
                           +----------------------+
                           |   Text Preprocessing |
                           |  (whitespace/punct)  |
                           +----------+-----------+
                                      |
                                      v
                           +----------------------+
                           |  LLM Classification  |
                           |  (Dynamic Prompting) |
                           +----------+-----------+
                                      |
                        +-------------+-------------+
                        |                           |
                 (JSON / Model Fail)           (Valid JSON)
                        |                           |
                        v                           v
              +-------------------+       +-------------------+
              | Recovery Strategy |       | Pydantic & Schema |
              | (Regex -> Retry)  |       |    Validation     |
              +---------+---------+       +---------+---------+
                        |                           |
                        +-------------+-------------+
                                      |
                                      v
                        +---------------------------+
                        |   Deterministic Routing   |
                        |   Threshold: conf >= 0.65 |
                        +-------------+-------------+
                                      |
                     +----------------+----------------+
                     |                                 |
           [route == auto_triage]            [route == human_review]
                     |                                 |
                     v                                 v
        +-------------------------+       +-------------------------+
        | Draft Customer Reply    |       | Internal Note           |
        | (2-4 sentences, guarded)|       | (Escalation rationale)  |
        +------------+------------+       +------------+------------+
                     |                                 |
                     +----------------+----------------+
                                      |
                                      v
                        +---------------------------+
                        |      Save Artifacts       |
                        | (Results, Logs, Eval)     |
                        +---------------------------+
```

---

## 2. Pipeline State Flow

The lifecycle of every run transitions through 11 explicit states, logged at each step:

1. **`INIT`**: Parses CLI options, configures logging, initializes target output directory, loads environment variables, and validates API client availability.
2. **`INPUTS_LOADED`**: Reads `tickets.json` and `label_schema.json`. Verifies ticket schema and ensures categories and urgency levels are non-empty.
3. **`TEXT_PREPROCESSED`**: Normalizes repeated punctuation (`!{2,}` -> `!`, `\?{2,}` -> `?`, `\.{4,}` -> `...`), collapses multi-space sequences, strips whitespace, computes `char_count` and `word_count`, and writes `artifacts/preprocessed_tickets.json`.
4. **`MODEL_PROMPTED`**: Dynamically compiles the prompt containing allowed categories and urgency levels, hashes the prompt with SHA-256, and dispatches the classification request.
5. **`STRUCTURED_OUTPUT_PARSED`**: Extracts JSON via primary parsing or fallback recovery, parses with Pydantic (`ClassificationOutput`), and validates against dynamic schema labels.
6. **`CONFIDENCE_CHECKED`**: Evaluates model confidence score against the configured threshold (`0.65` by default) and inspects the model's `needs_human_review` recommendation.
7. **`ROUTED`**: Emits a deterministic routing decision: `auto_triage` or `human_review` with an explicit reason.
8. **`RESPONSE_GENERATED`**:
   - For `auto_triage`: Executes a second LLM call to synthesize a 2–4 sentence customer-facing draft adhering to safety guardrails. Validates sentence length and screens for prohibited content (credentials, financial advice, false completion, promises). Violations trigger a safe fallback to `human_review`.
   - For `human_review`: Drafts an internal triage note detailing escalation reasons, leaving `customer_reply` as `null`.
9. **`RESULTS_SAVED`**: Persists `routing_decisions.json`, `triage_results.json`, and `llm_calls.jsonl`.
10. **`EVALUATION_COMPUTED`**: Calculates accuracy, ticket distributions, failure counts, and category confusion matrices against expected labels (or marks null with metadata if labels are absent). Writes `prediction_comparison.json`, `evaluation_report.json`, and `confusion_summary.json`.
11. **`VALIDATION_COMPLETED`**: Artifact validation check confirms files are compliant, exiting cleanly.

---

## 3. Failure & Recovery Strategy

LLM outputs are inherently non-deterministic. To prevent pipeline crashes:

- **Layer 1 (Direct Parse & Sequential Decoder)**: First attempts `json.loads` and Markdown code fence extraction (```` ```json ... ``` ````). If prose wraps the JSON, scans sequentially with `json.JSONDecoder().raw_decode` to extract the first valid JSON dictionary object.
- **Layer 2 (Model Retry with Stricter Prompt)**: If Layer 1 fails to yield a valid dictionary or fails Pydantic schema validation, the pipeline invokes the model a second time with a strict JSON-only schema prompt.
- **Layer 3 (Strict Validation & Graceful Escalation)**: Parsed output is validated against `ClassificationOutput` with `ConfigDict(extra="forbid", strict=True)` to prevent type coercion (rejecting string floats, extra keys, non-finite values). If Layer 2 fails or validation fails, confidence is set to `null` and the ticket is safely routed to `human_review`.
- **Zero-Crash Invariant**: Unhandled API exceptions during classification or reply generation immediately fall back to `human_review` rather than failing the execution batch.

---

## 4. Deterministic Routing Policy

Human review routing is deterministic and independent of model bias:

| Condition | Route | Confidence Recorded | Rationale |
|---|---|---|---|
| Parse or LLM failure | `human_review` | `null` | Unparseable or crashed response |
| Schema label mismatch | `human_review` | Model float | Predicted category/urgency outside schema |
| Confidence out of bounds | `human_review` | Model float | Invalid probability value |
| Confidence < 0.65 (e.g. 0.64) | `human_review` | Model float | Insufficient model certainty |
| `needs_human_review == True` | `human_review` | Model float | Model self-flagged ambiguity |
| Confidence >= 0.65 & valid | `auto_triage` | Model float | Valid label with high confidence |

---

## 5. Safety Decisions & Guardrails

1. **Two-Stage Generation**: Classification is decoupled from response generation. Draft responses are generated exclusively for tickets that have successfully passed all validation checks and routing thresholds.
2. **Strict Generation Guardrails**:
   - Length bounded to 2–4 sentences.
   - Grounded strictly in predicted category and urgency.
   - Explicit prohibitions against:
     - Inventing account details, reference numbers, or transaction data.
     - Promising refunds, timelines, or unilateral actions.
     - Claiming the issue is already resolved.
     - Requesting passwords, PINs, card numbers, or OTPs.
     - Offering financial, trading, or legal advice.
3. **Escalation Confidentiality**: Escalated tickets produce internal notes for agents and never send an automated response to the customer.
4. **Privacy & Audit Logging (`llm_calls.jsonl`)**:
   - Raw prompt text and customer messages are never written to execution logs.
   - SHA-256 hashes of prompts are logged alongside ISO-8601 timestamps, provider, and model name.
   - API keys are excluded from code, commits, and logs.

---

## 6. Engineering Trade-offs

- **Two LLM Calls vs. One Unified Call**:
  - *Trade-off*: Making two calls increases latency and token count for auto-triaged tickets.
  - *Decision*: Decoupling classification from reply generation prevents generating draft replies for tickets that should never be auto-triaged, enforcing security and deterministic safety.
- **Dynamic Schema vs. Hardcoded Enums**:
  - *Trade-off*: Dynamic validation against loaded fixtures requires runtime checks instead of compile-time static Enums.
  - *Decision*: Supports evaluator fixtures and arbitrary category/urgency sets seamlessly without modifying code.
- **Minimal Dependencies**:
  - *Trade-off*: Avoiding heavy agent frameworks (LangChain, CrewAI) requires writing custom extraction and state orchestration.
  - *Decision*: Eliminates dependency bloat, reduces vulnerabilities, ensures deterministic execution, and keeps the code lightweight and transparent.
