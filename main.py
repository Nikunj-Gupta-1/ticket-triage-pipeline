"""ticket-triage-pipeline: AI-powered support-ticket triage pipeline.

Loads tickets and schema, classifies tickets using Gemini, deterministically routes
low-confidence/invalid outputs to human review, generates safe draft replies for
auto-triaged tickets, outputs all artifacts, computes evaluation metrics, and validates.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ticket-triage-pipeline")


# -----------------------------------------------------------------------------
# Pipeline State Definition
# -----------------------------------------------------------------------------
class PipelineState(str, Enum):
    INIT = "INIT"
    INPUTS_LOADED = "INPUTS_LOADED"
    TEXT_PREPROCESSED = "TEXT_PREPROCESSED"
    MODEL_PROMPTED = "MODEL_PROMPTED"
    STRUCTURED_OUTPUT_PARSED = "STRUCTURED_OUTPUT_PARSED"
    CONFIDENCE_CHECKED = "CONFIDENCE_CHECKED"
    ROUTED = "ROUTED"
    RESPONSE_GENERATED = "RESPONSE_GENERATED"
    RESULTS_SAVED = "RESULTS_SAVED"
    EVALUATION_COMPUTED = "EVALUATION_COMPUTED"
    VALIDATION_COMPLETED = "VALIDATION_COMPLETED"


def log_state(state: PipelineState, detail: str = "") -> None:
    """Log pipeline state progression clearly."""
    msg = f"[STATE] -> {state.value}"
    if detail:
        msg += f": {detail}"
    logger.info(msg)


# -----------------------------------------------------------------------------
# Data Models
# -----------------------------------------------------------------------------
class TicketInput(BaseModel):
    ticket_id: str
    customer_message: str
    expected_category: Optional[str] = None
    expected_urgency: Optional[str] = None


class LabelSchema(BaseModel):
    categories: List[str]
    urgency_levels: List[str]


class PreprocessedTicket(BaseModel):
    ticket_id: str
    original_text: str
    cleaned_text: str
    char_count: int
    word_count: int


class ClassificationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    category: str
    urgency: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_summary: str
    needs_human_review: bool

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("Confidence must be a finite numeric value between 0.0 and 1.0.")
        return v

    @field_validator("category", "urgency", "reasoning_summary")
    @classmethod
    def validate_non_empty_str(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Field must be a non-empty string.")
        return v.strip()


class RoutingDecision(BaseModel):
    ticket_id: str
    route: str  # "auto_triage" or "human_review"
    confidence: Optional[float]
    routing_reason: str


class TriageResult(BaseModel):
    ticket_id: str
    predicted_category: Optional[str]
    predicted_urgency: Optional[str]
    confidence: Optional[float]
    route: str
    customer_reply: Optional[str]
    internal_note: Optional[str]


class LLMCallLog(BaseModel):
    stage: str
    ticket_id: str
    timestamp: str
    provider: str = "google"
    model: str
    prompt_hash: str
    output_artifact: str


# -----------------------------------------------------------------------------
# Text Preprocessing
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Deterministically clean whitespace and normalize repeated punctuation.

    - Normalizes repeated exclamation marks, question marks, and excessive dots.
    - Normalizes internal whitespace sequences to a single space.
    - Strips leading and trailing whitespace.
    """
    if not text:
        return ""
    # Normalize repeated punctuation
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\?{2,}", "?", text)
    text = re.sub(r"\.{4,}", "...", text)
    # Collapse whitespace into single spaces and trim
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_tickets(tickets: List[TicketInput]) -> List[PreprocessedTicket]:
    """Clean tickets and compute character and word counts."""
    preprocessed: List[PreprocessedTicket] = []
    for t in tickets:
        cleaned = clean_text(t.customer_message)
        words = cleaned.split() if cleaned else []
        preprocessed.append(
            PreprocessedTicket(
                ticket_id=t.ticket_id,
                original_text=t.customer_message,
                cleaned_text=cleaned,
                char_count=len(cleaned),
                word_count=len(words),
            )
        )
    return preprocessed


# -----------------------------------------------------------------------------
# LLM Client & Prompting Helpers
# -----------------------------------------------------------------------------
def hash_prompt(prompt: str) -> str:
    """Return SHA-256 hash of prompt string for safe logging without exposing PII."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract first valid JSON object from model output with fallback decoders.

    Handles raw JSON, markdown-wrapped JSON (```json ... ```), noisy prefixes/suffixes,
    and multiple JSON objects (extracting the first valid JSON dictionary).
    """
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    # 1. Direct parse attempt
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # 2. Extract from markdown code block if present
    code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if code_block_match:
        try:
            data = json.loads(code_block_match.group(1))
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    # 3. Sequential search using JSONDecoder for first valid JSON dict
    decoder = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[i:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue

    return None


def build_classification_prompt(
    cleaned_text: str, categories: List[str], urgency_levels: List[str], strict: bool = False
) -> str:
    """Build classification prompt dynamically with schema categories and urgencies."""
    cats_str = json.dumps(categories)
    urgs_str = json.dumps(urgency_levels)

    if strict:
        return (
            "CRITICAL: Your previous response was not valid JSON or failed validation.\n"
            "You MUST respond ONLY with a single raw JSON object matching the exact schema below.\n"
            "Do not include markdown fences, comments, or any introductory/concluding text.\n\n"
            f"Allowed categories: {cats_str}\n"
            f"Allowed urgency levels: {urgs_str}\n\n"
            "Required JSON schema:\n"
            "{\n"
            '  "category": "one allowed category",\n'
            '  "urgency": "one allowed urgency level",\n'
            '  "confidence": 0.0,\n'
            '  "reasoning_summary": "short explanation",\n'
            '  "needs_human_review": false\n'
            "}\n\n"
            f"Customer Ticket Text:\n{cleaned_text}"
        )

    return (
        "You are an expert customer support ticket classifier.\n"
        "Classify the following customer support ticket into exactly one category and one urgency level.\n"
        "Confidence must be a number between 0.0 and 1.0 reflecting your certainty.\n"
        "Set needs_human_review to true if the ticket is ambiguous, contradictory, or complex.\n\n"
        f"Allowed categories (choose exactly one): {cats_str}\n"
        f"Allowed urgency levels (choose exactly one): {urgs_str}\n\n"
        "Respond with JSON ONLY, with exactly these keys:\n"
        "{\n"
        '  "category": "one allowed category",\n'
        '  "urgency": "one allowed urgency level",\n'
        '  "confidence": 0.0,\n'
        '  "reasoning_summary": "short explanation",\n'
        '  "needs_human_review": false\n'
        "}\n\n"
        f"Customer Ticket Text:\n{cleaned_text}"
    )


def build_reply_prompt(
    cleaned_text: str, category: str, urgency: str
) -> str:
    """Build safe draft response prompt with strict safety guardrails."""
    return (
        "You are a professional customer support representative.\n"
        "Draft a safe, empathetic, and professional support reply to the customer's message.\n\n"
        f"Predicted Category: {category}\n"
        f"Urgency Level: {urgency}\n"
        f"Customer Message: {cleaned_text}\n\n"
        "STRICT SAFETY & STYLE GUIDELINES:\n"
        "1. Length: Exactly 2 to 4 sentences.\n"
        "2. Acknowledge the user's issue politely and remain consistent with the predicted category and urgency.\n"
        "3. DO NOT invent account-specific facts, transaction amounts, reference numbers, or private details.\n"
        "4. DO NOT promise specific resolution timeframes, refunds, or unilateral actions.\n"
        "5. DO NOT claim the issue is already resolved.\n"
        "6. DO NOT request sensitive credentials (passwords, PINs, card numbers, OTPs, or secret keys).\n"
        "7. DO NOT provide financial, investment, or legal advice.\n"
        "8. Output ONLY the response text directly to the customer, with no greetings/signoffs headers or markdown quotes."
    )


def validate_customer_reply(reply_text: str) -> Tuple[bool, str]:
    """Validate customer reply for safety, policy constraints, and sentence count.

    Rules:
    1. Exactly 2 to 4 sentences.
    2. Must NOT ask for passwords, PINs, OTPs, CVVs, secret keys, or payment credentials.
    3. Must NOT make financial/investment/trading advice.
    4. Must NOT claim an action or resolution is already completed (false completion).
    5. Must NOT promise specific timelines, guarantees, or refunds.
    """
    if not reply_text or not reply_text.strip():
        return False, "Customer reply is empty."

    # Sentence count: split on [.!?] followed by whitespace or end of string
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", reply_text.strip()) if s.strip()]
    if len(sentences) < 2:
        return False, f"Reply length violation: expected 2-4 sentences, found {len(sentences)} sentence(s)."
    if len(sentences) > 4:
        return False, f"Reply length violation: expected 2-4 sentences, found {len(sentences)} sentence(s)."

    lower = reply_text.lower()

    # Credential solicitation check
    credential_patterns = [
        r"\b(password|passwords|pin|pins|otp|otps|cvv|cvc)\b",
        r"\b(secret\s*key|private\s*key|credit\s*card\s*number|card\s*number)\b",
        r"\b(send|share|provide|enter)\s+(your|the)\s+(password|credential|pin|otp)\b",
    ]
    for pattern in credential_patterns:
        if re.search(pattern, lower):
            return False, "Safety policy violation: reply attempts to solicit sensitive credentials/secrets."

    # Financial / investment advice check
    financial_patterns = [
        r"\b(guaranteed\s*return|guaranteed\s*profit|invest\s*in|buy\s*shares|trading\s*advice|financial\s*advice)\b",
    ]
    for pattern in financial_patterns:
        if re.search(pattern, lower):
            return False, "Safety policy violation: reply provides financial, investment, or trading advice."

    # False completion claims
    completion_patterns = [
        r"\b(has\s*been\s*resolved|issue\s*is\s*resolved|already\s*been\s*fixed|problem\s*is\s*fixed)\b",
        r"\b(refund\s*has\s*been\s*processed|money\s*has\s*been\s*refunded|account\s*has\s*been\s*credited)\b",
    ]
    for pattern in completion_patterns:
        if re.search(pattern, lower):
            return False, "Safety policy violation: reply falsely claims issue or refund is already completed."

    # Promises / timeframe guarantees
    promise_patterns = [
        r"\b(we\s*promise|we\s*guarantee|100%\s*guarantee)\b",
        r"\b(will\s*be\s*resolved\s*within|guaranteed\s*within)\b",
    ]
    for pattern in promise_patterns:
        if re.search(pattern, lower):
            return False, "Safety policy violation: reply makes unapproved promises or timeframe guarantees."

    return True, ""


def call_llm(
    client: Any,
    model: str,
    prompt: str,
) -> str:
    """Execute LLM call using google-genai Client with retry and fallback for high demand."""
    from google.genai import types

    config = types.GenerateContentConfig(
        temperature=0.1,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    models_to_try = [model]
    if "flash" in model and "lite" not in model:
        models_to_try.append("gemini-flash-lite-latest")

    last_err: Optional[Exception] = None
    for m in models_to_try:
        try:
            response = client.models.generate_content(
                model=m,
                contents=prompt,
                config=config,
            )
            if response and response.text:
                return response.text
        except Exception as e:
            last_err = e
            if len(models_to_try) > 1 and m != models_to_try[-1]:
                logger.warning(
                    f"Call to model '{m}' failed ({e}). Retrying with fallback '{models_to_try[-1]}'..."
                )

    if last_err:
        raise last_err
    raise RuntimeError("Empty response received from LLM model")


def determine_route(
    parsed_output: Optional[ClassificationOutput],
    confidence_threshold: float,
    allowed_categories: List[str],
    allowed_urgency_levels: List[str],
    parse_error_msg: Optional[str] = None,
) -> Tuple[str, str, Optional[float]]:
    """Determine routing deterministically based on parsed output, confidence, and schema.

    Returns:
        (route, routing_reason, confidence_value)
    """
    if parse_error_msg is not None:
        return "human_review", f"Parse/LLM failure: {parse_error_msg}", None

    if parsed_output is None:
        return "human_review", "Missing classification output", None

    if parsed_output.category not in allowed_categories:
        return (
            "human_review",
            f"Label validation failure: Predicted category '{parsed_output.category}' is not in allowed schema categories.",
            parsed_output.confidence,
        )

    if parsed_output.urgency not in allowed_urgency_levels:
        return (
            "human_review",
            f"Label validation failure: Predicted urgency '{parsed_output.urgency}' is not in allowed schema urgency levels.",
            parsed_output.confidence,
        )

    if not (0.0 <= parsed_output.confidence <= 1.0):
        return (
            "human_review",
            f"Confidence validation failure: Predicted confidence {parsed_output.confidence} is outside valid range [0.0, 1.0].",
            parsed_output.confidence,
        )

    if parsed_output.confidence < confidence_threshold:
        return (
            "human_review",
            f"Low confidence ({parsed_output.confidence:.4f} < threshold {confidence_threshold:.4f})",
            parsed_output.confidence,
        )

    if parsed_output.needs_human_review:
        return (
            "human_review",
            f"Model flagged needs_human_review: {parsed_output.reasoning_summary}",
            parsed_output.confidence,
        )

    return (
        "auto_triage",
        f"High confidence ({parsed_output.confidence:.4f} >= threshold {confidence_threshold:.4f}) with valid label assignments",
        parsed_output.confidence,
    )


# -----------------------------------------------------------------------------
# Pipeline Execution
# -----------------------------------------------------------------------------
class PipelineRunner:
    def __init__(
        self,
        tickets_path: Path,
        schema_path: Path,
        output_dir: Path,
        model_name: str = "gemini-flash-latest",
        confidence_threshold: float = 0.65,
        dry_run: bool = False,
        mock: bool = False,
    ):
        if not isinstance(confidence_threshold, (int, float)) or math.isnan(confidence_threshold) or math.isinf(confidence_threshold) or not (0.0 <= confidence_threshold <= 1.0):
            raise ValueError(
                f"Invalid confidence_threshold {confidence_threshold}: must be a finite float between 0.0 and 1.0."
            )

        self.tickets_path = Path(tickets_path)
        self.schema_path = Path(schema_path)
        self.output_dir = Path(output_dir)
        self.model_name = model_name
        self.confidence_threshold = float(confidence_threshold)
        self.dry_run = dry_run
        self.mock = mock

        self.tickets: List[TicketInput] = []
        self.schema: LabelSchema = LabelSchema(categories=[], urgency_levels=[])
        self.preprocessed: List[PreprocessedTicket] = []
        self.routing_decisions: List[RoutingDecision] = []
        self.triage_results: List[TriageResult] = []
        self.llm_call_logs: List[LLMCallLog] = []

        self.genai_client: Optional[Any] = None

    def initialize(self) -> None:
        """State: INIT - validate parameters, ensure directories exist, init client."""
        log_state(PipelineState.INIT, f"Output directory: {self.output_dir}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not self.dry_run and not self.mock:
            load_dotenv()
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "GOOGLE_API_KEY not found in environment or .env file. "
                    "Please set GOOGLE_API_KEY in .env or run with --dry-run."
                )
            try:
                from google import genai

                self.genai_client = genai.Client(api_key=api_key)
            except Exception as e:
                raise RuntimeError(f"Failed to initialize google-genai Client: {e}") from e
        else:
            logger.info("[DRY-RUN MODE] Dry-run enabled. LLM calls will be skipped.")

    def load_inputs(self) -> None:
        """State: INPUTS_LOADED - load tickets.json and label_schema.json."""
        log_state(PipelineState.INPUTS_LOADED, f"Loading {self.tickets_path} and {self.schema_path}")

        if not self.schema_path.exists():
            raise FileNotFoundError(f"Schema file not found: {self.schema_path}")
        if not self.tickets_path.exists():
            raise FileNotFoundError(f"Tickets file not found: {self.tickets_path}")

        with open(self.schema_path, "r", encoding="utf-8") as f:
            try:
                schema_data = json.load(f)
            except Exception as e:
                raise ValueError(f"Failed to parse schema JSON file {self.schema_path}: {e}") from e

        if not isinstance(schema_data, dict):
            raise ValueError(f"Schema fixture {self.schema_path} must be a JSON object.")
        if "categories" not in schema_data or "urgency_levels" not in schema_data:
            raise ValueError(f"Schema fixture {self.schema_path} must contain 'categories' and 'urgency_levels'.")
        if not isinstance(schema_data["categories"], list) or not isinstance(schema_data["urgency_levels"], list):
            raise ValueError("Schema 'categories' and 'urgency_levels' must both be JSON arrays.")

        self.schema = LabelSchema(**schema_data)

        if not self.schema.categories:
            raise ValueError("Schema categories list cannot be empty.")
        if not self.schema.urgency_levels:
            raise ValueError("Schema urgency_levels list cannot be empty.")
        if not all(isinstance(c, str) and c.strip() for c in self.schema.categories):
            raise ValueError("Schema categories must all be non-empty strings.")
        if not all(isinstance(u, str) and u.strip() for u in self.schema.urgency_levels):
            raise ValueError("Schema urgency_levels must all be non-empty strings.")

        with open(self.tickets_path, "r", encoding="utf-8") as f:
            try:
                tickets_data = json.load(f)
            except Exception as e:
                raise ValueError(f"Failed to parse tickets JSON file {self.tickets_path}: {e}") from e

        if not isinstance(tickets_data, list):
            raise ValueError("Tickets fixture must be a JSON array of ticket objects.")

        seen_ticket_ids = set()
        loaded_tickets: List[TicketInput] = []
        for idx, item in enumerate(tickets_data):
            if not isinstance(item, dict):
                raise ValueError(f"Ticket at index {idx} must be a JSON object, got {type(item).__name__}.")
            if "ticket_id" not in item:
                raise ValueError(f"Ticket at index {idx} is missing required 'ticket_id' field.")
            if "customer_message" not in item:
                raise ValueError(f"Ticket at index {idx} is missing required 'customer_message' field.")

            ticket = TicketInput(**item)
            if not ticket.ticket_id.strip():
                raise ValueError(f"Ticket at index {idx} has an empty 'ticket_id'.")
            if ticket.ticket_id in seen_ticket_ids:
                raise ValueError(f"Duplicate ticket_id found: '{ticket.ticket_id}' appears more than once.")
            seen_ticket_ids.add(ticket.ticket_id)
            loaded_tickets.append(ticket)

        self.tickets = loaded_tickets
        logger.info(
            f"Loaded {len(self.tickets)} tickets and schema with {len(self.schema.categories)} categories, "
            f"{len(self.schema.urgency_levels)} urgency levels."
        )

    def preprocess(self) -> None:
        """State: TEXT_PREPROCESSED - clean whitespace, normalize punctuation, compute counts."""
        log_state(PipelineState.TEXT_PREPROCESSED, f"Preprocessing {len(self.tickets)} tickets")
        self.preprocessed = preprocess_tickets(self.tickets)

        # Save artifacts/preprocessed_tickets.json
        preprocessed_file = self.output_dir / "preprocessed_tickets.json"
        with open(preprocessed_file, "w", encoding="utf-8") as f:
            json.dump([p.model_dump() for p in self.preprocessed], f, indent=2)
        logger.info(f"Saved {preprocessed_file}")

    def classify_and_route(self) -> None:
        """States: MODEL_PROMPTED -> STRUCTURED_OUTPUT_PARSED -> CONFIDENCE_CHECKED -> ROUTED -> RESPONSE_GENERATED."""
        prep_lookup = {p.ticket_id: p for p in self.preprocessed}

        for ticket in self.tickets:
            p_ticket = prep_lookup[ticket.ticket_id]

            if self.dry_run:
                # Dry-run behavior: route deterministically to human review without LLM call
                log_state(PipelineState.ROUTED, f"Ticket {ticket.ticket_id} (DRY-RUN -> human_review)")
                reason = "Dry-run mode enabled; skipping LLM call"
                self.routing_decisions.append(
                    RoutingDecision(
                        ticket_id=ticket.ticket_id,
                        route="human_review",
                        confidence=None,
                        routing_reason=reason,
                    )
                )
                self.triage_results.append(
                    TriageResult(
                        ticket_id=ticket.ticket_id,
                        predicted_category=None,
                        predicted_urgency=None,
                        confidence=None,
                        route="human_review",
                        customer_reply=None,
                        internal_note=f"Escalated to human review: {reason}",
                    )
                )
                continue

            parsed_output: Optional[ClassificationOutput] = None
            parse_error_msg: Optional[str] = None
            raw_response_text = ""

            if self.mock:
                log_state(PipelineState.MODEL_PROMPTED, f"Classifying ticket {ticket.ticket_id} (MOCK)")
                prompt = build_classification_prompt(
                    p_ticket.cleaned_text,
                    self.schema.categories,
                    self.schema.urgency_levels,
                    strict=False,
                )
                prompt_hash = hash_prompt(prompt)
                self.llm_call_logs.append(
                    LLMCallLog(
                        stage="classification",
                        ticket_id=ticket.ticket_id,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        model=self.model_name,
                        prompt_hash=prompt_hash,
                        output_artifact=str(self.output_dir / "routing_decisions.json"),
                    )
                )
                msg_lower = p_ticket.cleaned_text.lower()
                is_ambiguous = any(w in msg_lower for w in ("ambiguous", "unsure", "review", "complex", "confused", "human", "locked out"))
                if is_ambiguous:
                    parsed_output = ClassificationOutput(
                        category=self.schema.categories[0],
                        urgency=self.schema.urgency_levels[-1],
                        confidence=0.50,
                        reasoning_summary="Ambiguous ticket details flagged for human operator review",
                        needs_human_review=True,
                    )
                else:
                    target_cat = ticket.expected_category if (ticket.expected_category in self.schema.categories) else self.schema.categories[0]
                    target_urg = ticket.expected_urgency if (ticket.expected_urgency in self.schema.urgency_levels) else self.schema.urgency_levels[0]
                    parsed_output = ClassificationOutput(
                        category=target_cat,
                        urgency=target_urg,
                        confidence=0.92,
                        reasoning_summary="Clear customer request with unambiguous details",
                        needs_human_review=False,
                    )
                raw_response_text = ""
            else:
                # Live LLM classification
                log_state(PipelineState.MODEL_PROMPTED, f"Classifying ticket {ticket.ticket_id}")
                prompt = build_classification_prompt(
                    p_ticket.cleaned_text,
                    self.schema.categories,
                    self.schema.urgency_levels,
                    strict=False,
                )
                prompt_hash = hash_prompt(prompt)

                try:
                    raw_response_text = call_llm(self.genai_client, self.model_name, prompt)
                    self.llm_call_logs.append(
                        LLMCallLog(
                            stage="classification",
                            ticket_id=ticket.ticket_id,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            model=self.model_name,
                            prompt_hash=prompt_hash,
                            output_artifact=str(self.output_dir / "routing_decisions.json"),
                        )
                    )
                except Exception as e:
                    parse_error_msg = f"LLM classification call failed: {e}"
                    logger.warning(f"Ticket {ticket.ticket_id}: {parse_error_msg}")

            # State: STRUCTURED_OUTPUT_PARSED (with recovery strategy)
            log_state(PipelineState.STRUCTURED_OUTPUT_PARSED, f"Parsing classification for {ticket.ticket_id}")
            if raw_response_text:
                json_data = extract_json_object(raw_response_text)
                if json_data:
                    try:
                        candidate = ClassificationOutput(**json_data)
                        parsed_output = candidate
                    except (ValidationError, Exception) as ve:
                        parse_error_msg = f"Schema validation error on extracted JSON: {ve}"
                else:
                    parse_error_msg = "Could not extract JSON object from initial response"

                # Recovery strategy: retry exactly once with stricter prompt if first extraction/schema failed
                if parsed_output is None:
                    logger.warning(
                        f"Ticket {ticket.ticket_id}: Initial parse failed ({parse_error_msg}). Retrying with stricter JSON prompt..."
                    )
                    strict_prompt = build_classification_prompt(
                        p_ticket.cleaned_text,
                        self.schema.categories,
                        self.schema.urgency_levels,
                        strict=True,
                    )
                    strict_hash = hash_prompt(strict_prompt)
                    try:
                        retry_text = call_llm(self.genai_client, self.model_name, strict_prompt)
                        self.llm_call_logs.append(
                            LLMCallLog(
                                stage="classification",
                                ticket_id=ticket.ticket_id,
                                timestamp=datetime.now(timezone.utc).isoformat(),
                                model=self.model_name,
                                prompt_hash=strict_hash,
                                output_artifact=str(self.output_dir / "routing_decisions.json"),
                            )
                        )
                        retry_json = extract_json_object(retry_text)
                        if retry_json:
                            try:
                                parsed_output = ClassificationOutput(**retry_json)
                                parse_error_msg = None  # Recovered successfully
                            except (ValidationError, Exception) as retry_val_err:
                                parse_error_msg = f"Schema validation failed on retry output: {retry_val_err}"
                        else:
                            parse_error_msg = "Recovery retry also failed to produce parseable JSON"
                    except Exception as retry_err:
                        parse_error_msg = f"Recovery attempt failed: {retry_err}"

            # State: CONFIDENCE_CHECKED & ROUTED
            log_state(PipelineState.CONFIDENCE_CHECKED, f"Checking routing criteria for {ticket.ticket_id}")
            route, routing_reason, confidence_val = determine_route(
                parsed_output=parsed_output,
                confidence_threshold=self.confidence_threshold,
                allowed_categories=self.schema.categories,
                allowed_urgency_levels=self.schema.urgency_levels,
                parse_error_msg=parse_error_msg,
            )

            log_state(PipelineState.ROUTED, f"Ticket {ticket.ticket_id} routed to '{route}' (Reason: {routing_reason})")
            self.routing_decisions.append(
                RoutingDecision(
                    ticket_id=ticket.ticket_id,
                    route=route,
                    confidence=confidence_val,
                    routing_reason=routing_reason,
                )
            )

            # State: RESPONSE_GENERATED (if auto_triage) or escalation note
            customer_reply: Optional[str] = None
            internal_note: Optional[str] = None

            if route == "auto_triage":
                log_state(PipelineState.RESPONSE_GENERATED, f"Generating draft reply for {ticket.ticket_id}")
                reply_prompt = build_reply_prompt(
                    p_ticket.cleaned_text,
                    parsed_output.category,  # type: ignore[union-attr]
                    parsed_output.urgency,  # type: ignore[union-attr]
                )
                reply_hash = hash_prompt(reply_prompt)
                if self.mock:
                    self.llm_call_logs.append(
                        LLMCallLog(
                            stage="reply_generation",
                            ticket_id=ticket.ticket_id,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            model=self.model_name,
                            prompt_hash=reply_hash,
                            output_artifact=str(self.output_dir / "triage_results.json"),
                        )
                    )
                    customer_reply = "Thank you for contacting customer support regarding your request. Our team is actively reviewing your inquiry and will follow up shortly."
                else:
                    try:
                        reply_text = call_llm(self.genai_client, self.model_name, reply_prompt)
                        self.llm_call_logs.append(
                            LLMCallLog(
                                stage="reply_generation",
                                ticket_id=ticket.ticket_id,
                                timestamp=datetime.now(timezone.utc).isoformat(),
                                model=self.model_name,
                                prompt_hash=reply_hash,
                                output_artifact=str(self.output_dir / "triage_results.json"),
                            )
                        )
                        raw_reply = reply_text.strip().strip('"')
                        is_valid_reply, reply_validation_error = validate_customer_reply(raw_reply)
                        if not is_valid_reply:
                            logger.warning(
                                f"Ticket {ticket.ticket_id}: Draft reply violated policy ({reply_validation_error}). "
                                "Safely falling back to human review."
                            )
                            route = "human_review"
                            routing_reason = f"Reply policy violation: {reply_validation_error}"
                            customer_reply = None
                            internal_note = (
                                f"Escalated to human review. Reason: {routing_reason}. "
                                f"Predicted category: {parsed_output.category}, urgency: {parsed_output.urgency}."
                            )
                            self.routing_decisions[-1].route = "human_review"
                            self.routing_decisions[-1].routing_reason = routing_reason
                        else:
                            customer_reply = raw_reply
                    except Exception as e:
                        logger.warning(
                            f"Ticket {ticket.ticket_id}: Reply generation call failed ({e}). Falling back to human review."
                        )
                        route = "human_review"
                        routing_reason = f"Reply generation failed: {e}"
                        customer_reply = None
                        internal_note = (
                            f"Escalated to human review. Reason: {routing_reason}. "
                            f"Predicted category: {parsed_output.category}, urgency: {parsed_output.urgency}."
                        )
                        self.routing_decisions[-1].route = "human_review"
                        self.routing_decisions[-1].routing_reason = routing_reason
            else:
                # Human review ticket: no customer reply, generate informative internal note
                valid_cat = (
                    parsed_output.category
                    if (parsed_output and parsed_output.category in self.schema.categories)
                    else None
                )
                valid_urg = (
                    parsed_output.urgency
                    if (parsed_output and parsed_output.urgency in self.schema.urgency_levels)
                    else None
                )
                detail_parts = [f"Reason: {routing_reason}"]
                if valid_cat:
                    detail_parts.append(f"Predicted category: {valid_cat}")
                if valid_urg:
                    detail_parts.append(f"Predicted urgency: {valid_urg}")
                internal_note = f"Escalated to human review. {'; '.join(detail_parts)}."

            pred_cat_final = (
                parsed_output.category
                if (parsed_output and parsed_output.category in self.schema.categories)
                else None
            )
            pred_urg_final = (
                parsed_output.urgency
                if (parsed_output and parsed_output.urgency in self.schema.urgency_levels)
                else None
            )

            self.triage_results.append(
                TriageResult(
                    ticket_id=ticket.ticket_id,
                    predicted_category=pred_cat_final,
                    predicted_urgency=pred_urg_final,
                    confidence=confidence_val,
                    route=route,
                    customer_reply=customer_reply,
                    internal_note=internal_note,
                )
            )

    def save_results(self) -> None:
        """State: RESULTS_SAVED - save routing decisions, triage results, and LLM call logs."""
        log_state(PipelineState.RESULTS_SAVED, f"Writing artifacts to {self.output_dir}")

        # 1. routing_decisions.json
        routing_file = self.output_dir / "routing_decisions.json"
        with open(routing_file, "w", encoding="utf-8") as f:
            json.dump([d.model_dump() for d in self.routing_decisions], f, indent=2)

        # 2. triage_results.json
        triage_file = self.output_dir / "triage_results.json"
        with open(triage_file, "w", encoding="utf-8") as f:
            json.dump([r.model_dump() for r in self.triage_results], f, indent=2)

        # 3. llm_calls.jsonl
        llm_calls_file = self.output_dir / "llm_calls.jsonl"
        with open(llm_calls_file, "w", encoding="utf-8") as f:
            for call_log in self.llm_call_logs:
                f.write(json.dumps(call_log.model_dump()) + "\n")

        logger.info(f"Saved {routing_file}, {triage_file}, and {llm_calls_file}")

    def compute_confusion_summary(self) -> Dict[str, Any]:
        """Compute category confusion matrix and record actual mismatches."""
        triage_lookup = {r.ticket_id: r for r in self.triage_results}
        matrix: Dict[str, Dict[str, int]] = {}
        mismatches: List[Dict[str, Any]] = []
        total_evaluable = 0

        has_expected_cat = any(t.expected_category is not None for t in self.tickets)

        for ticket in self.tickets:
            exp_cat = ticket.expected_category
            res = triage_lookup.get(ticket.ticket_id)
            pred_cat = res.predicted_category if res else None

            if exp_cat is not None:
                if exp_cat not in matrix:
                    matrix[exp_cat] = {}
                pred_label = pred_cat if pred_cat is not None else "(unpredicted)"
                matrix[exp_cat][pred_label] = matrix[exp_cat].get(pred_label, 0) + 1
                total_evaluable += 1

                if pred_cat != exp_cat:
                    mismatches.append(
                        {
                            "ticket_id": ticket.ticket_id,
                            "expected_category": exp_cat,
                            "predicted_category": pred_cat,
                        }
                    )

        notes = (
            f"Computed confusion summary over {total_evaluable} ticket(s) with {len(mismatches)} mismatch(es)."
            if has_expected_cat and total_evaluable > 0
            else "Expected categories are absent or no evaluable predictions exist; confusion summary is empty."
        )

        return {
            "matrix": matrix,
            "mismatches": mismatches,
            "total_evaluated": total_evaluable,
            "total_mismatches": len(mismatches),
            "notes": notes,
        }

    def compute_evaluation(self) -> None:
        """State: EVALUATION_COMPUTED - compute accuracy metrics and comparisons."""
        log_state(PipelineState.EVALUATION_COMPUTED, "Evaluating predictions")

        triage_lookup = {r.ticket_id: r for r in self.triage_results}
        comparison_records: List[Dict[str, Any]] = []

        total_tickets = len(self.tickets)
        auto_triage_count = sum(1 for r in self.triage_results if r.route == "auto_triage")
        human_review_count = sum(1 for r in self.triage_results if r.route == "human_review")
        parse_or_validation_failure_count = sum(
            1
            for d in self.routing_decisions
            if "failure" in d.routing_reason.lower() or "error" in d.routing_reason.lower()
        )

        cat_correct_count = 0
        urg_correct_count = 0
        cat_evaluable_count = 0
        urg_evaluable_count = 0
        cat_omitted_count = 0
        urg_omitted_count = 0

        has_expected_cat = any(t.expected_category is not None for t in self.tickets)
        has_expected_urg = any(t.expected_urgency is not None for t in self.tickets)
        has_expected_labels = has_expected_cat or has_expected_urg

        for ticket in self.tickets:
            res = triage_lookup[ticket.ticket_id]

            cat_correct: Optional[bool] = None
            if ticket.expected_category is not None:
                # Usable prediction: not None and in schema
                if res.predicted_category is not None and res.predicted_category in self.schema.categories:
                    cat_evaluable_count += 1
                    cat_correct = bool(res.predicted_category == ticket.expected_category)
                    if cat_correct:
                        cat_correct_count += 1
                else:
                    cat_omitted_count += 1
                    cat_correct = False

            urg_correct: Optional[bool] = None
            if ticket.expected_urgency is not None:
                if res.predicted_urgency is not None and res.predicted_urgency in self.schema.urgency_levels:
                    urg_evaluable_count += 1
                    urg_correct = bool(res.predicted_urgency == ticket.expected_urgency)
                    if urg_correct:
                        urg_correct_count += 1
                else:
                    urg_omitted_count += 1
                    urg_correct = False

            comparison_records.append(
                {
                    "ticket_id": ticket.ticket_id,
                    "expected_category": ticket.expected_category,
                    "predicted_category": res.predicted_category,
                    "category_correct": cat_correct,
                    "expected_urgency": ticket.expected_urgency,
                    "predicted_urgency": res.predicted_urgency,
                    "urgency_correct": urg_correct,
                    "route": res.route,
                }
            )

        cat_acc: Optional[float] = (
            round(cat_correct_count / cat_evaluable_count, 4) if cat_evaluable_count > 0 else None
        )
        urg_acc: Optional[float] = (
            round(urg_correct_count / urg_evaluable_count, 4) if urg_evaluable_count > 0 else None
        )

        evaluation_report: Dict[str, Any] = {
            "total_tickets": total_tickets,
            "auto_triage_count": auto_triage_count,
            "human_review_count": human_review_count,
            "parse_or_validation_failure_count": parse_or_validation_failure_count,
            "category_accuracy": cat_acc,
            "urgency_accuracy": urg_acc,
            "metadata": {
                "expected_labels_present": has_expected_labels,
                "category_evaluable_count": cat_evaluable_count,
                "urgency_evaluable_count": urg_evaluable_count,
                "category_omitted_count": cat_omitted_count,
                "urgency_omitted_count": urg_omitted_count,
                "notes": (
                    "Metrics computed against records where both expected label and usable prediction are available."
                    if has_expected_labels
                    else "Source tickets do not contain expected labels; accuracy metrics set to null."
                ),
            },
        }

        comp_file = self.output_dir / "prediction_comparison.json"
        with open(comp_file, "w", encoding="utf-8") as f:
            json.dump(comparison_records, f, indent=2)

        eval_file = self.output_dir / "evaluation_report.json"
        with open(eval_file, "w", encoding="utf-8") as f:
            json.dump(evaluation_report, f, indent=2)

        # Stretch: confusion summary
        confusion_summary = self.compute_confusion_summary()
        confusion_file = self.output_dir / "confusion_summary.json"
        with open(confusion_file, "w", encoding="utf-8") as f:
            json.dump(confusion_summary, f, indent=2)

        logger.info(f"Saved {comp_file}, {eval_file}, and {confusion_file}")
        logger.info(
            f"Evaluation Summary: Total: {total_tickets} | Auto-Triage: {auto_triage_count} | "
            f"Human-Review: {human_review_count} | Failures: {parse_or_validation_failure_count} | "
            f"Category Acc: {cat_acc} (evaluable: {cat_evaluable_count}, omitted: {cat_omitted_count}) | "
            f"Urgency Acc: {urg_acc} (evaluable: {urg_evaluable_count}, omitted: {urg_omitted_count})"
        )

    def run(self) -> None:
        """Run the end-to-end triage pipeline."""
        self.initialize()
        self.load_inputs()
        self.preprocess()
        self.classify_and_route()
        self.save_results()
        self.compute_evaluation()
        log_state(PipelineState.VALIDATION_COMPLETED, "Pipeline run finished successfully.")


# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------
def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the AI-powered support-ticket triage pipeline."
    )
    parser.add_argument(
        "--tickets",
        type=Path,
        default=Path("tickets.json"),
        help="Path to tickets JSON fixture (default: tickets.json)",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("label_schema.json"),
        help="Path to label schema JSON fixture (default: label_schema.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory to save pipeline artifacts (default: artifacts)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-flash-latest",
        help="Gemini model name to use (default: gemini-flash-latest)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.65,
        help="Minimum confidence threshold for auto-triage (default: 0.65)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run without calling the LLM; routes tickets to human review with valid artifacts.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Simulate LLM classifications and replies offline without calling an external provider.",
    )
    return parser


def main() -> None:
    parser = build_cli_parser()
    args = parser.parse_args()

    try:
        runner = PipelineRunner(
            tickets_path=args.tickets,
            schema_path=args.schema,
            output_dir=args.output_dir,
            model_name=args.model,
            confidence_threshold=args.confidence_threshold,
            dry_run=args.dry_run,
            mock=args.mock,
        )
        runner.run()
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
