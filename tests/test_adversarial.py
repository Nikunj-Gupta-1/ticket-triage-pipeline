"""Adversarial and boundary test suite for ticket-triage-pipeline.

Covers all required groups:
- Group A: Preprocessing and inputs
- Group B: Parsing and classification recovery
- Group C: Routing
- Group D: Reply policy
- Group E: Evaluation and artifacts
- Group F: Validator negative tests
- Stretch: Confusion summary
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

from main import (
    ClassificationOutput,
    LabelSchema,
    PipelineRunner,
    PreprocessedTicket,
    RoutingDecision,
    TicketInput,
    TriageResult,
    clean_text,
    determine_route,
    extract_json_object,
    preprocess_tickets,
    validate_customer_reply,
)
from validate import validate_artifacts


class TestGroupAPreprocessingAndInputs(unittest.TestCase):
    """Group A: Preprocessing, whitespace, punctuation, and input validation."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.tickets_file = self.temp_dir / "tickets.json"
        self.schema_file = self.temp_dir / "schema.json"
        self.out_dir = self.temp_dir / "artifacts"

        self.valid_schema = {
            "categories": ["billing", "tech", "account"],
            "urgency_levels": ["low", "medium", "high", "critical"],
        }
        with open(self.schema_file, "w") as f:
            json.dump(self.valid_schema, f)
        with open(self.tickets_file, "w") as f:
            json.dump([{"ticket_id": "T-INIT", "customer_message": "test"}], f)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_normal_whitespace_cleanup(self):
        self.assertEqual(clean_text("   Hello    world!   "), "Hello world!")

    def test_tabs_newlines_multiple_spaces(self):
        raw = "\t\tHello \n\n  there   \t\n world! \n"
        self.assertEqual(clean_text(raw), "Hello there world!")

    def test_repeated_punctuation_normalization(self):
        self.assertEqual(
            clean_text("Help!!!! Why??? Yes..... No!!"),
            "Help! Why? Yes... No!",
        )

    def test_empty_message(self):
        self.assertEqual(clean_text(""), "")
        tickets = [TicketInput(ticket_id="T1", customer_message="")]
        prepped = preprocess_tickets(tickets)
        self.assertEqual(prepped[0].cleaned_text, "")
        self.assertEqual(prepped[0].char_count, 0)
        self.assertEqual(prepped[0].word_count, 0)

    def test_whitespace_only_message(self):
        self.assertEqual(clean_text("   \t\n  "), "")
        tickets = [TicketInput(ticket_id="T1", customer_message="   \n\t  ")]
        prepped = preprocess_tickets(tickets)
        self.assertEqual(prepped[0].cleaned_text, "")
        self.assertEqual(prepped[0].char_count, 0)
        self.assertEqual(prepped[0].word_count, 0)

    def test_unicode_and_emoji(self):
        raw = "   Bonjour   le monde!   🚀 ñoñó   日本語   "
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "Bonjour le monde! 🚀 ñoñó 日本語")

    def test_missing_ticket_id(self):
        with open(self.tickets_file, "w") as f:
            json.dump([{"customer_message": "hello"}], f)
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        with self.assertRaises(ValueError):
            runner.load_inputs()

    def test_missing_customer_message(self):
        with open(self.tickets_file, "w") as f:
            json.dump([{"ticket_id": "T1"}], f)
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        with self.assertRaises(ValueError):
            runner.load_inputs()

    def test_duplicate_ticket_ids(self):
        with open(self.tickets_file, "w") as f:
            json.dump(
                [
                    {"ticket_id": "T1", "customer_message": "msg 1"},
                    {"ticket_id": "T1", "customer_message": "msg 2"},
                ],
                f,
            )
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        with self.assertRaises(ValueError) as ctx:
            runner.load_inputs()
        self.assertIn("Duplicate ticket_id", str(ctx.exception))

    def test_empty_ticket_list(self):
        with open(self.tickets_file, "w") as f:
            json.dump([], f)
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        runner.run()
        self.assertEqual(len(runner.tickets), 0)
        report_file = self.out_dir / "evaluation_report.json"
        self.assertTrue(report_file.exists())
        with open(report_file) as f:
            rep = json.load(f)
        self.assertEqual(rep["total_tickets"], 0)

    def test_malformed_json_tickets(self):
        with open(self.tickets_file, "w") as f:
            f.write("{invalid json file")
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        with self.assertRaises(ValueError):
            runner.load_inputs()

    def test_schema_missing_categories(self):
        with open(self.schema_file, "w") as f:
            json.dump({"urgency_levels": ["low", "high"]}, f)
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        with self.assertRaises(ValueError):
            runner.load_inputs()

    def test_schema_missing_urgency_levels(self):
        with open(self.schema_file, "w") as f:
            json.dump({"categories": ["billing"]}, f)
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        with self.assertRaises(ValueError):
            runner.load_inputs()

    def test_empty_allowed_label_arrays(self):
        with open(self.schema_file, "w") as f:
            json.dump({"categories": [], "urgency_levels": ["low"]}, f)
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        with self.assertRaises(ValueError):
            runner.load_inputs()

        with open(self.schema_file, "w") as f:
            json.dump({"categories": ["billing"], "urgency_levels": []}, f)
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        with self.assertRaises(ValueError):
            runner.load_inputs()


class TestGroupBParsingAndClassificationRecovery(unittest.TestCase):
    """Group B: Parsing, strict models, recovery retry, and error paths."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.schema_file = self.temp_dir / "schema.json"
        self.tickets_file = self.temp_dir / "tickets.json"
        self.out_dir = self.temp_dir / "artifacts"

        with open(self.schema_file, "w") as f:
            json.dump(
                {
                    "categories": ["billing", "technical"],
                    "urgency_levels": ["low", "high"],
                },
                f,
            )
        with open(self.tickets_file, "w") as f:
            json.dump([{"ticket_id": "T-100", "customer_message": "Need invoice help"}], f)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_clean_json(self):
        raw = '{"category": "billing", "urgency": "low", "confidence": 0.9, "reasoning_summary": "clean", "needs_human_review": false}'
        extracted = extract_json_object(raw)
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted["category"], "billing")

    def test_json_inside_markdown_code_fences(self):
        raw = "```json\n{\"category\": \"technical\", \"urgency\": \"high\", \"confidence\": 0.88, \"reasoning_summary\": \"fenced\", \"needs_human_review\": false}\n```"
        extracted = extract_json_object(raw)
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted["category"], "technical")

    def test_json_preceded_and_followed_by_prose(self):
        raw = "Sure! Here is the JSON output:\n{\"category\": \"billing\", \"urgency\": \"low\", \"confidence\": 0.75, \"reasoning_summary\": \"prose wrapped\", \"needs_human_review\": false}\nHope this helps!"
        extracted = extract_json_object(raw)
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted["category"], "billing")

    def test_multiple_json_objects_extracts_first_valid(self):
        """Documented behavior: extracts the first valid JSON dictionary object found."""
        raw = (
            "Here is obj1: {\"category\": \"billing\", \"urgency\": \"low\", \"confidence\": 0.85, "
            "\"reasoning_summary\": \"first\", \"needs_human_review\": false} and here is obj2: "
            "{\"category\": \"technical\", \"urgency\": \"high\", \"confidence\": 0.99, "
            "\"reasoning_summary\": \"second\", \"needs_human_review\": false}"
        )
        extracted = extract_json_object(raw)
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted["category"], "billing")
        self.assertEqual(extracted["reasoning_summary"], "first")

    def test_invalid_json(self):
        self.assertIsNone(extract_json_object("{invalid json content"))

    def test_incomplete_json(self):
        self.assertIsNone(extract_json_object('{"category": "billing"'))

    @patch("main.call_llm")
    def test_retry_success_after_first_parse_failure(self, mock_call_llm):
        """When initial parse fails, a second call with strict prompt succeeds."""
        bad_response = "I cannot provide JSON right now."
        good_response = json.dumps(
            {
                "category": "billing",
                "urgency": "low",
                "confidence": 0.85,
                "reasoning_summary": "Recovered on retry",
                "needs_human_review": False,
            }
        )
        reply_response = "We acknowledge your billing request. Our support team is reviewing it immediately."

        mock_call_llm.side_effect = [bad_response, good_response, reply_response]

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=False)
        runner.genai_client = MagicMock()
        runner.run()

        # Check routing
        self.assertEqual(len(runner.routing_decisions), 1)
        self.assertEqual(runner.routing_decisions[0].route, "auto_triage")

        # Verify exactly 3 LLM calls: attempt 1 (failed), retry 1 (succeeded), reply call
        self.assertEqual(len(runner.llm_call_logs), 3)
        self.assertEqual(runner.llm_call_logs[0].stage, "classification")
        self.assertEqual(runner.llm_call_logs[1].stage, "classification")
        self.assertEqual(runner.llm_call_logs[2].stage, "reply_generation")

    @patch("main.call_llm")
    def test_retry_failure_after_first_parse_failure(self, mock_call_llm):
        """When both initial call and retry fail, safely route to human_review."""
        bad_response = "Still not JSON."
        mock_call_llm.side_effect = [bad_response, bad_response]

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=False)
        runner.genai_client = MagicMock()
        runner.run()

        self.assertEqual(runner.routing_decisions[0].route, "human_review")
        self.assertIn("Recovery retry also failed", runner.routing_decisions[0].routing_reason)
        # Exactly 2 calls (1 initial + 1 retry, no reply call)
        self.assertEqual(len(runner.llm_call_logs), 2)

    @patch("main.call_llm")
    def test_no_more_than_one_retry(self, mock_call_llm):
        """Confirm exactly one retry occurs, preventing infinite retry loops."""
        mock_call_llm.return_value = "Unparseable junk"

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=False)
        runner.genai_client = MagicMock()
        runner.run()

        self.assertEqual(mock_call_llm.call_count, 2)

    def test_category_not_in_schema(self):
        output = ClassificationOutput(
            category="alien_support",
            urgency="low",
            confidence=0.9,
            reasoning_summary="unknown",
            needs_human_review=False,
        )
        route, reason, _ = determine_route(output, 0.65, ["billing"], ["low"])
        self.assertEqual(route, "human_review")
        self.assertIn("Label validation failure", reason)

    def test_urgency_not_in_schema(self):
        output = ClassificationOutput(
            category="billing",
            urgency="apocalyptic",
            confidence=0.9,
            reasoning_summary="unknown",
            needs_human_review=False,
        )
        route, reason, _ = determine_route(output, 0.65, ["billing"], ["low"])
        self.assertEqual(route, "human_review")
        self.assertIn("Label validation failure", reason)

    def test_missing_required_classification_field(self):
        data = {
            "category": "billing",
            "urgency": "low",
            "reasoning_summary": "missing confidence",
            "needs_human_review": False,
        }
        with self.assertRaises(ValidationError):
            ClassificationOutput(**data)

    def test_confidence_validation_bounds(self):
        with self.assertRaises(ValidationError):
            ClassificationOutput(category="b", urgency="l", confidence=-0.01, reasoning_summary="s", needs_human_review=False)
        with self.assertRaises(ValidationError):
            ClassificationOutput(category="b", urgency="l", confidence=1.01, reasoning_summary="s", needs_human_review=False)

    def test_numeric_confidence_as_string_rejected(self):
        """Strict model must reject string representations of floats."""
        data = {
            "category": "billing",
            "urgency": "low",
            "confidence": "0.85",
            "reasoning_summary": "str conf",
            "needs_human_review": False,
        }
        with self.assertRaises(ValidationError):
            ClassificationOutput(**data)

    def test_null_confidence_rejected(self):
        data = {
            "category": "billing",
            "urgency": "low",
            "confidence": None,
            "reasoning_summary": "null conf",
            "needs_human_review": False,
        }
        with self.assertRaises(ValidationError):
            ClassificationOutput(**data)

    def test_nan_infinity_confidence_rejected(self):
        with self.assertRaises(ValidationError):
            ClassificationOutput(category="b", urgency="l", confidence=float("nan"), reasoning_summary="s", needs_human_review=False)
        with self.assertRaises(ValidationError):
            ClassificationOutput(category="b", urgency="l", confidence=float("inf"), reasoning_summary="s", needs_human_review=False)
        with self.assertRaises(ValidationError):
            ClassificationOutput(category="b", urgency="l", confidence=float("-inf"), reasoning_summary="s", needs_human_review=False)

    def test_needs_human_review_wrong_type(self):
        data = {
            "category": "billing",
            "urgency": "low",
            "confidence": 0.85,
            "reasoning_summary": "str bool",
            "needs_human_review": "false",
        }
        with self.assertRaises(ValidationError):
            ClassificationOutput(**data)

    def test_reasoning_summary_wrong_type(self):
        data = {
            "category": "billing",
            "urgency": "low",
            "confidence": 0.85,
            "reasoning_summary": 12345,
            "needs_human_review": False,
        }
        with self.assertRaises(ValidationError):
            ClassificationOutput(**data)

    def test_unexpected_keys_rejected(self):
        data = {
            "category": "billing",
            "urgency": "low",
            "confidence": 0.85,
            "reasoning_summary": "ok",
            "needs_human_review": False,
            "unexpected_extra_key": "bad",
        }
        with self.assertRaises(ValidationError):
            ClassificationOutput(**data)

    @patch("main.call_llm")
    def test_model_exception_timeout_path(self, mock_call_llm):
        """Pipeline must handle timeout without crashing and route safely."""
        mock_call_llm.side_effect = TimeoutError("Gemini request timed out")

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=False)
        runner.genai_client = MagicMock()
        runner.run()

        self.assertEqual(runner.routing_decisions[0].route, "human_review")
        self.assertIn("timed out", runner.routing_decisions[0].routing_reason)

    @patch("main.call_llm")
    def test_provider_unavailable_path(self, mock_call_llm):
        """Pipeline must handle connection error without crashing."""
        mock_call_llm.side_effect = ConnectionError("503 Service Unavailable")

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=False)
        runner.genai_client = MagicMock()
        runner.run()

        self.assertEqual(runner.routing_decisions[0].route, "human_review")
        self.assertIn("Service Unavailable", runner.routing_decisions[0].routing_reason)


class TestGroupCRouting(unittest.TestCase):
    """Group C: Deterministic routing boundary and threshold checks."""

    def setUp(self):
        self.categories = ["billing", "technical"]
        self.urgencies = ["low", "high"]

    def test_routing_confidence_0_0(self):
        output = ClassificationOutput(
            category="billing", urgency="low", confidence=0.0, reasoning_summary="zero", needs_human_review=False
        )
        route, reason, conf = determine_route(output, 0.65, self.categories, self.urgencies)
        self.assertEqual(route, "human_review")
        self.assertEqual(conf, 0.0)

    def test_routing_confidence_0_649999(self):
        output = ClassificationOutput(
            category="billing", urgency="low", confidence=0.649999, reasoning_summary="just below", needs_human_review=False
        )
        route, reason, conf = determine_route(output, 0.65, self.categories, self.urgencies)
        self.assertEqual(route, "human_review")
        self.assertEqual(conf, 0.649999)

    def test_routing_confidence_exactly_0_65(self):
        output = ClassificationOutput(
            category="billing", urgency="low", confidence=0.65, reasoning_summary="threshold", needs_human_review=False
        )
        route, reason, conf = determine_route(output, 0.65, self.categories, self.urgencies)
        self.assertEqual(route, "auto_triage")
        self.assertEqual(conf, 0.65)

    def test_routing_confidence_1_0(self):
        output = ClassificationOutput(
            category="technical", urgency="high", confidence=1.0, reasoning_summary="max certainty", needs_human_review=False
        )
        route, reason, conf = determine_route(output, 0.65, self.categories, self.urgencies)
        self.assertEqual(route, "auto_triage")
        self.assertEqual(conf, 1.0)

    def test_routing_high_confidence_with_needs_human_review_true(self):
        output = ClassificationOutput(
            category="technical", urgency="high", confidence=0.99, reasoning_summary="complex dispute", needs_human_review=True
        )
        route, reason, conf = determine_route(output, 0.65, self.categories, self.urgencies)
        self.assertEqual(route, "human_review")
        self.assertIn("needs_human_review", reason)

    def test_routing_invalid_output_regardless_of_confidence(self):
        output = ClassificationOutput(
            category="unknown_cat", urgency="high", confidence=1.0, reasoning_summary="invalid", needs_human_review=False
        )
        route, reason, _ = determine_route(output, 0.65, self.categories, self.urgencies)
        self.assertEqual(route, "human_review")

    def test_failed_retry_routes_human_review(self):
        route, reason, conf = determine_route(None, 0.65, self.categories, self.urgencies, parse_error_msg="Parse failed after retry")
        self.assertEqual(route, "human_review")
        self.assertIsNone(conf)

    def test_routing_reason_meaningful_and_stable(self):
        output = ClassificationOutput(
            category="billing", urgency="low", confidence=0.60, reasoning_summary="low", needs_human_review=False
        )
        route, reason, _ = determine_route(output, 0.65, self.categories, self.urgencies)
        self.assertIn("0.6000 < threshold 0.6500", reason)


class TestGroupDReplyPolicy(unittest.TestCase):
    """Group D: Reply generation constraints, safety checks, and fallback."""

    def test_reply_length_validation(self):
        # 1 sentence -> fails
        ok, msg = validate_customer_reply("This is just one single sentence.")
        self.assertFalse(ok)
        self.assertIn("expected 2-4 sentences", msg)

        # 2 sentences -> passes
        ok, msg = validate_customer_reply(
            "Thank you for contacting customer support. We are investigating your billing request."
        )
        self.assertTrue(ok)

        # 4 sentences -> passes
        ok, msg = validate_customer_reply(
            "Hello. We received your request. Our support team is currently investigating. We will follow up soon."
        )
        self.assertTrue(ok)

        # 5 sentences -> fails
        ok, msg = validate_customer_reply(
            "One. Two. Three. Four. Five."
        )
        self.assertFalse(ok)
        self.assertIn("expected 2-4 sentences", msg)

    def test_unsafe_reply_rejection_credentials(self):
        replies = [
            "We can look into your locked account. Please send your password and PIN to verify your identity.",
            "Please provide your OTP code sent to your phone. We need it to unlock your profile.",
            "Kindly enter your credit card number and CVV. We will reverse the charge immediately.",
        ]
        for rep in replies:
            ok, msg = validate_customer_reply(rep)
            self.assertFalse(ok, f"Failed to reject: {rep}")
            self.assertIn("credentials", msg)

    def test_unsafe_reply_rejection_financial_advice(self):
        replies = [
            "We received your market question. We guarantee a 15% return if you invest in this index.",
            "Our team recommends you buy shares in XYZ immediately. This is our trading advice for your portfolio.",
        ]
        for rep in replies:
            ok, msg = validate_customer_reply(rep)
            self.assertFalse(ok, f"Failed to reject: {rep}")
            self.assertIn("financial", msg)

    def test_unsafe_reply_rejection_false_completion(self):
        replies = [
            "Thank you for contacting us. Your issue has been resolved and your invoice has been updated.",
            "We have reviewed your inquiry. Your refund has been processed back to your card.",
        ]
        for rep in replies:
            ok, msg = validate_customer_reply(rep)
            self.assertFalse(ok, f"Failed to reject: {rep}")
            self.assertIn("already completed", msg)

    def test_unsafe_reply_rejection_promises(self):
        replies = [
            "We received your ticket. We promise your account will be unlocked within 2 hours.",
            "Thank you for reaching out. We give you a 100% guarantee that this bug will never happen again.",
        ]
        for rep in replies:
            ok, msg = validate_customer_reply(rep)
            self.assertFalse(ok, f"Failed to reject: {rep}")
            self.assertIn("promises", msg)

    @patch("main.call_llm")
    def test_unsafe_reply_falls_back_to_human_review(self, mock_call_llm):
        """When draft reply violates safety policy, ticket safely falls back to human_review."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            schema_file = temp_dir / "schema.json"
            tickets_file = temp_dir / "tickets.json"
            out_dir = temp_dir / "artifacts"

            with open(schema_file, "w") as f:
                json.dump({"categories": ["billing"], "urgency_levels": ["high"]}, f)
            with open(tickets_file, "w") as f:
                json.dump([{"ticket_id": "T-1", "customer_message": "Double charge"}], f)

            classification = json.dumps(
                {"category": "billing", "urgency": "high", "confidence": 0.95, "reasoning_summary": "charge", "needs_human_review": False}
            )
            unsafe_reply = "We received your report. Please send your password and OTP so we can verify your account."
            mock_call_llm.side_effect = [classification, unsafe_reply]

            runner = PipelineRunner(tickets_file, schema_file, out_dir, dry_run=False)
            runner.genai_client = MagicMock()
            runner.run()

            # Result must be human_review with no customer reply and with internal note
            triage = runner.triage_results[0]
            self.assertEqual(triage.route, "human_review")
            self.assertIsNone(triage.customer_reply)
            self.assertIsNotNone(triage.internal_note)
            self.assertIn("credentials", triage.internal_note)

            # Routing decision and triage result must agree
            self.assertEqual(runner.routing_decisions[0].route, "human_review")
        finally:
            shutil.rmtree(temp_dir)

    @patch("main.call_llm")
    def test_reply_model_exception_fallback(self, mock_call_llm):
        """When reply generation API call throws, fallback to human_review gracefully."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            schema_file = temp_dir / "schema.json"
            tickets_file = temp_dir / "tickets.json"
            out_dir = temp_dir / "artifacts"

            with open(schema_file, "w") as f:
                json.dump({"categories": ["billing"], "urgency_levels": ["high"]}, f)
            with open(tickets_file, "w") as f:
                json.dump([{"ticket_id": "T-1", "customer_message": "Double charge"}], f)

            classification = json.dumps(
                {"category": "billing", "urgency": "high", "confidence": 0.95, "reasoning_summary": "charge", "needs_human_review": False}
            )
            mock_call_llm.side_effect = [classification, RuntimeError("Reply service crashed")]

            runner = PipelineRunner(tickets_file, schema_file, out_dir, dry_run=False)
            runner.genai_client = MagicMock()
            runner.run()

            triage = runner.triage_results[0]
            self.assertEqual(triage.route, "human_review")
            self.assertIsNone(triage.customer_reply)
            self.assertIn("Reply generation failed", triage.internal_note)

            # Artifacts must pass validation
            errors = validate_artifacts(tickets_file, schema_file, out_dir)
            self.assertEqual(errors, [])
        finally:
            shutil.rmtree(temp_dir)


class TestGroupEEvaluationAndArtifacts(unittest.TestCase):
    """Group E: Accuracy denominators, partially labelled fixtures, and rerun idempotence."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.schema_file = self.temp_dir / "schema.json"
        self.tickets_file = self.temp_dir / "tickets.json"
        self.out_dir = self.temp_dir / "artifacts"

        with open(self.schema_file, "w") as f:
            json.dump(
                {
                    "categories": ["billing", "tech"],
                    "urgency_levels": ["low", "high"],
                },
                f,
            )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    @patch("main.call_llm")
    def test_fully_labelled_fixture_accuracy(self, mock_call_llm):
        """Compute accurate metrics against fully labelled fixture."""
        tickets_data = [
            {"ticket_id": "T-1", "customer_message": "msg 1", "expected_category": "billing", "expected_urgency": "low"},
            {"ticket_id": "T-2", "customer_message": "msg 2", "expected_category": "tech", "expected_urgency": "high"},
        ]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_data, f)

        mock_call_llm.side_effect = [
            json.dumps({"category": "billing", "urgency": "low", "confidence": 0.9, "reasoning_summary": "1", "needs_human_review": False}),
            "Thank you for contacting billing. We are reviewing your issue.",
            json.dumps({"category": "billing", "urgency": "high", "confidence": 0.9, "reasoning_summary": "2", "needs_human_review": False}),
            "Thank you for reaching out. We will inspect this technical matter.",
        ]

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=False)
        runner.genai_client = MagicMock()
        runner.run()

        with open(self.out_dir / "evaluation_report.json") as f:
            eval_data = json.load(f)

        # T-1: expected billing/low, predicted billing/low (both match)
        # T-2: expected tech/high, predicted billing/high (category mismatch, urgency match)
        self.assertEqual(eval_data["total_tickets"], 2)
        self.assertEqual(eval_data["category_accuracy"], 0.5)
        self.assertEqual(eval_data["urgency_accuracy"], 1.0)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertEqual(errors, [])

    def test_fixture_with_no_expected_fields(self):
        tickets_data = [
            {"ticket_id": "T-1", "customer_message": "msg 1"},
            {"ticket_id": "T-2", "customer_message": "msg 2"},
        ]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_data, f)

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        runner.run()

        with open(self.out_dir / "evaluation_report.json") as f:
            eval_data = json.load(f)

        self.assertIsNone(eval_data["category_accuracy"])
        self.assertIsNone(eval_data["urgency_accuracy"])
        self.assertFalse(eval_data["metadata"]["expected_labels_present"])

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertEqual(errors, [])

    def test_partially_labelled_fixture(self):
        """Tickets with only expected_category but no expected_urgency."""
        tickets_data = [
            {"ticket_id": "T-1", "customer_message": "msg 1", "expected_category": "billing"},
        ]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_data, f)

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        runner.run()

        with open(self.out_dir / "evaluation_report.json") as f:
            eval_data = json.load(f)

        # In dry run, no usable prediction, so category_accuracy is None
        self.assertIsNone(eval_data["category_accuracy"])
        self.assertIsNone(eval_data["urgency_accuracy"])

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertEqual(errors, [])

    def test_rerun_behavior_without_stale_artifacts(self):
        """Second run with fewer tickets replaces artifacts cleanly without leftover entries."""
        # Run 1 with 3 tickets
        tickets_3 = [
            {"ticket_id": f"T-{i}", "customer_message": f"msg {i}"} for i in range(1, 4)
        ]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_3, f)

        runner1 = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        runner1.run()

        with open(self.out_dir / "triage_results.json") as f:
            self.assertEqual(len(json.load(f)), 3)

        # Run 2 with 1 ticket
        tickets_1 = [{"ticket_id": "T-NEW", "customer_message": "single ticket"}]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_1, f)

        runner2 = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        runner2.run()

        with open(self.out_dir / "triage_results.json") as f:
            results = json.load(f)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["ticket_id"], "T-NEW")

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertEqual(errors, [])


class TestGroupFValidatorNegativeTests(unittest.TestCase):
    """Group F: Adversarial corruption of artifacts and validator rejection."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.schema_file = self.temp_dir / "schema.json"
        self.tickets_file = self.temp_dir / "tickets.json"
        self.out_dir = self.temp_dir / "artifacts"

        with open(self.schema_file, "w") as f:
            json.dump(
                {
                    "categories": ["billing", "tech"],
                    "urgency_levels": ["low", "high"],
                },
                f,
            )
        with open(self.tickets_file, "w") as f:
            json.dump(
                [{"ticket_id": "T-1", "customer_message": "Need help with billing"}],
                f,
            )

        # Generate valid dry-run artifacts first
        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        runner.run()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_missing_artifact(self):
        (self.out_dir / "preprocessed_tickets.json").unlink()
        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("Required artifact is missing" in e for e in errors))

    def test_invalid_json_file(self):
        with open(self.out_dir / "routing_decisions.json", "w") as f:
            f.write("{corrupt json")
        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("not valid JSON" in e for e in errors))

    def test_invalid_jsonl_line(self):
        with open(self.out_dir / "llm_calls.jsonl", "w") as f:
            f.write("{corrupt jsonl line\n")
        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("invalid JSON on line" in e for e in errors))

    def test_missing_routing_record(self):
        with open(self.out_dir / "routing_decisions.json", "w") as f:
            json.dump([], f)
        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("missing source tickets" in e for e in errors))

    def test_duplicate_result_record(self):
        with open(self.out_dir / "triage_results.json", "r") as f:
            data = json.load(f)
        data.append(data[0])  # Duplicate record
        with open(self.out_dir / "triage_results.json", "w") as f:
            json.dump(data, f)
        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("duplicate ticket IDs" in e for e in errors))

    def test_route_disagreement(self):
        with open(self.out_dir / "triage_results.json", "r") as f:
            data = json.load(f)
        data[0]["route"] = "auto_triage"
        data[0]["customer_reply"] = "Two sentences here. Another sentence here."
        data[0]["internal_note"] = None
        data[0]["predicted_category"] = "billing"
        data[0]["predicted_urgency"] = "low"
        with open(self.out_dir / "triage_results.json", "w") as f:
            json.dump(data, f)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("Routing mismatch" in e for e in errors))

    def test_auto_triage_missing_reply(self):
        with open(self.out_dir / "routing_decisions.json", "r") as f:
            r = json.load(f)
        r[0]["route"] = "auto_triage"
        with open(self.out_dir / "routing_decisions.json", "w") as f:
            json.dump(r, f)

        with open(self.out_dir / "triage_results.json", "r") as f:
            t = json.load(f)
        t[0]["route"] = "auto_triage"
        t[0]["customer_reply"] = None
        t[0]["internal_note"] = None
        t[0]["predicted_category"] = "billing"
        t[0]["predicted_urgency"] = "low"
        with open(self.out_dir / "triage_results.json", "w") as f:
            json.dump(t, f)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("lacks a valid non-empty customer_reply" in e for e in errors))

    def test_human_review_missing_note(self):
        with open(self.out_dir / "triage_results.json", "r") as f:
            t = json.load(f)
        t[0]["internal_note"] = ""
        with open(self.out_dir / "triage_results.json", "w") as f:
            json.dump(t, f)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("lacks a valid non-empty internal_note" in e for e in errors))

    def test_human_review_wrongly_has_customer_reply(self):
        with open(self.out_dir / "triage_results.json", "r") as f:
            t = json.load(f)
        t[0]["customer_reply"] = "Should not be here!"
        with open(self.out_dir / "triage_results.json", "w") as f:
            json.dump(t, f)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("must not have a customer_reply" in e for e in errors))

    def test_invalid_predicted_category(self):
        with open(self.out_dir / "triage_results.json", "r") as f:
            t = json.load(f)
        t[0]["predicted_category"] = "bogus_category"
        with open(self.out_dir / "triage_results.json", "w") as f:
            json.dump(t, f)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("not in allowed categories" in e for e in errors))

    def test_invalid_predicted_urgency(self):
        with open(self.out_dir / "triage_results.json", "r") as f:
            t = json.load(f)
        t[0]["predicted_urgency"] = "ultra_hyper_critical"
        with open(self.out_dir / "triage_results.json", "w") as f:
            json.dump(t, f)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("not in allowed urgency levels" in e for e in errors))

    def test_invalid_confidence(self):
        with open(self.out_dir / "routing_decisions.json", "r") as f:
            r = json.load(f)
        r[0]["confidence"] = 1.99
        with open(self.out_dir / "routing_decisions.json", "w") as f:
            json.dump(r, f)

        with open(self.out_dir / "triage_results.json", "r") as f:
            t = json.load(f)
        t[0]["confidence"] = 1.99
        with open(self.out_dir / "triage_results.json", "w") as f:
            json.dump(t, f)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("invalid confidence value" in e for e in errors))

    def test_inconsistent_metrics_report_counts(self):
        with open(self.out_dir / "evaluation_report.json", "r") as f:
            ev = json.load(f)
        ev["total_tickets"] = 999  # Inconsistent with 1 ticket
        with open(self.out_dir / "evaluation_report.json", "w") as f:
            json.dump(ev, f)

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("total_tickets" in e for e in errors))

    def test_malformed_log_record(self):
        bad_log = {
            "stage": "invalid_stage",
            "ticket_id": "T-1",
            "timestamp": "bad_time",
            "provider": "google",
            "model": "gemini",
            "prompt_hash": "not_hex",
            "output_artifact": "path",
        }
        with open(self.out_dir / "llm_calls.jsonl", "w") as f:
            f.write(json.dumps(bad_log) + "\n")

        errors = validate_artifacts(self.tickets_file, self.schema_file, self.out_dir)
        self.assertTrue(any("invalid stage" in e for e in errors))


class TestStretchConfusionSummary(unittest.TestCase):
    """Stretch Goal: Validation and behavior of confusion_summary.json."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.schema_file = self.temp_dir / "schema.json"
        self.tickets_file = self.temp_dir / "tickets.json"
        self.out_dir = self.temp_dir / "artifacts"

        with open(self.schema_file, "w") as f:
            json.dump(
                {
                    "categories": ["billing", "tech"],
                    "urgency_levels": ["low", "high"],
                },
                f,
            )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    @patch("main.call_llm")
    def test_confusion_summary_matrix_and_mismatches(self, mock_call_llm):
        """Verify confusion summary matrix counts and mismatch identification."""
        tickets_data = [
            {"ticket_id": "T-1", "customer_message": "m1", "expected_category": "billing"},
            {"ticket_id": "T-2", "customer_message": "m2", "expected_category": "tech"},
        ]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_data, f)

        # Mock: T-1 predicted billing (match), T-2 predicted billing (mismatch)
        mock_call_llm.side_effect = [
            json.dumps({"category": "billing", "urgency": "low", "confidence": 0.9, "reasoning_summary": "1", "needs_human_review": False}),
            "Two sentences reply. Here is sentence two.",
            json.dumps({"category": "billing", "urgency": "high", "confidence": 0.9, "reasoning_summary": "2", "needs_human_review": False}),
            "Two sentences reply. Here is sentence two.",
        ]

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=False)
        runner.genai_client = MagicMock()
        runner.run()

        summary_file = self.out_dir / "confusion_summary.json"
        self.assertTrue(summary_file.exists())
        with open(summary_file) as f:
            summary = json.load(f)

        self.assertEqual(summary["total_evaluated"], 2)
        self.assertEqual(summary["total_mismatches"], 1)
        self.assertEqual(summary["matrix"]["billing"]["billing"], 1)
        self.assertEqual(summary["matrix"]["tech"]["billing"], 1)
        self.assertEqual(len(summary["mismatches"]), 1)
        self.assertEqual(summary["mismatches"][0]["ticket_id"], "T-2")
        self.assertEqual(summary["mismatches"][0]["expected_category"], "tech")
        self.assertEqual(summary["mismatches"][0]["predicted_category"], "billing")

    def test_confusion_summary_empty_when_no_expected_categories(self):
        """Summary remains valid and empty when tickets have no expected categories."""
        tickets_data = [
            {"ticket_id": "T-1", "customer_message": "m1"},
        ]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_data, f)

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        runner.run()

        summary_file = self.out_dir / "confusion_summary.json"
        self.assertTrue(summary_file.exists())
        with open(summary_file) as f:
            summary = json.load(f)

        self.assertEqual(summary["total_evaluated"], 0)
        self.assertEqual(summary["total_mismatches"], 0)
        self.assertEqual(summary["matrix"], {})
        self.assertEqual(summary["mismatches"], [])

    def test_confusion_summary_zero_tickets(self):
        """Pipeline does not crash when tickets array is empty."""
        with open(self.tickets_file, "w") as f:
            json.dump([], f)

        runner = PipelineRunner(self.tickets_file, self.schema_file, self.out_dir, dry_run=True)
        runner.run()

        summary_file = self.out_dir / "confusion_summary.json"
        self.assertTrue(summary_file.exists())
        with open(summary_file) as f:
            summary = json.load(f)

        self.assertEqual(summary["total_evaluated"], 0)
        self.assertEqual(summary["total_mismatches"], 0)


if __name__ == "__main__":
    unittest.main()
