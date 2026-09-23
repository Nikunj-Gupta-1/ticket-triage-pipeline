"""Unit tests for ticket-triage-pipeline using Python's standard unittest.

Covers:
- Label/schema validation
- Deterministic routing thresholds (0.64 -> human_review, 0.65 -> auto_triage)
- Invalid model output / parse error routing to human_review
- Evaluation calculation (with and without expected labels)
- Text preprocessing and punctuation normalization
- JSON extraction and recovery strategies
- Dry-run end-to-end execution and artifact validation
"""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from pydantic import ValidationError

from main import (
    ClassificationOutput,
    LabelSchema,
    PipelineRunner,
    PreprocessedTicket,
    TicketInput,
    clean_text,
    determine_route,
    extract_json_object,
    preprocess_tickets,
)
from validate import validate_artifacts


class TestTicketPreprocessing(unittest.TestCase):
    def test_clean_text_whitespace(self):
        raw = "  Hello   world!  \n\t How are you?  "
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "Hello world! How are you?")

    def test_clean_text_punctuation(self):
        raw = "Urgent help needed!!!! Why did this happen??? Please check....."
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "Urgent help needed! Why did this happen? Please check...")

    def test_preprocess_tickets_counts(self):
        tickets = [
            TicketInput(ticket_id="T-1", customer_message="  One two   three!  "),
            TicketInput(ticket_id="T-2", customer_message=""),
        ]
        prepped = preprocess_tickets(tickets)
        self.assertEqual(len(prepped), 2)
        self.assertEqual(prepped[0].cleaned_text, "One two three!")
        self.assertEqual(prepped[0].char_count, 14)
        self.assertEqual(prepped[0].word_count, 3)

        self.assertEqual(prepped[1].cleaned_text, "")
        self.assertEqual(prepped[1].char_count, 0)
        self.assertEqual(prepped[1].word_count, 0)


class TestSchemaAndParsing(unittest.TestCase):
    def setUp(self):
        self.schema = LabelSchema(
            categories=["billing", "tech_support", "account"],
            urgency_levels=["low", "medium", "high", "critical"],
        )

    def test_valid_pydantic_classification(self):
        data = {
            "category": "billing",
            "urgency": "high",
            "confidence": 0.85,
            "reasoning_summary": "Customer has billing dispute",
            "needs_human_review": False,
        }
        output = ClassificationOutput(**data)
        self.assertEqual(output.category, "billing")
        self.assertEqual(output.confidence, 0.85)

    def test_confidence_out_of_bounds(self):
        with self.assertRaises(ValidationError):
            ClassificationOutput(
                category="billing",
                urgency="high",
                confidence=1.5,  # Invalid: > 1.0
                reasoning_summary="Too confident",
                needs_human_review=False,
            )

        with self.assertRaises(ValidationError):
            ClassificationOutput(
                category="billing",
                urgency="high",
                confidence=-0.1,  # Invalid: < 0.0
                reasoning_summary="Negative",
                needs_human_review=False,
            )

    def test_extract_json_markdown_fences(self):
        raw = """Here is your output:
```json
{
  "category": "billing",
  "urgency": "medium",
  "confidence": 0.92,
  "reasoning_summary": "Extracted properly",
  "needs_human_review": false
}
```
Hope this helps!"""
        extracted = extract_json_object(raw)
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted["category"], "billing")
        self.assertEqual(extracted["confidence"], 0.92)

    def test_extract_json_noisy_text(self):
        raw = "Some preamble text { \"category\": \"account\", \"urgency\": \"low\", \"confidence\": 0.70, \"reasoning_summary\": \"ok\", \"needs_human_review\": false } some trailing text"
        extracted = extract_json_object(raw)
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted["category"], "account")


class TestDeterministicRouting(unittest.TestCase):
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

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_threshold_routing_064_vs_065(self):
        """Verify: 0.64 routes to human_review, and 0.65 routes to auto_triage."""
        categories = ["billing", "technical"]
        urgencies = ["low", "high"]

        # Case 0.64: Below default threshold 0.65 -> human_review
        output_64 = ClassificationOutput(
            category="billing",
            urgency="low",
            confidence=0.64,
            reasoning_summary="Marginal confidence",
            needs_human_review=False,
        )
        route_64, reason_64, conf_64 = determine_route(
            parsed_output=output_64,
            confidence_threshold=0.65,
            allowed_categories=categories,
            allowed_urgency_levels=urgencies,
        )
        self.assertEqual(route_64, "human_review")
        self.assertIn("0.64", reason_64)
        self.assertEqual(conf_64, 0.64)

        # Case 0.65: At default threshold 0.65 -> auto_triage
        output_65 = ClassificationOutput(
            category="technical",
            urgency="high",
            confidence=0.65,
            reasoning_summary="Threshold confidence",
            needs_human_review=False,
        )
        route_65, reason_65, conf_65 = determine_route(
            parsed_output=output_65,
            confidence_threshold=0.65,
            allowed_categories=categories,
            allowed_urgency_levels=urgencies,
        )
        self.assertEqual(route_65, "auto_triage")
        self.assertIn("0.65", reason_65)
        self.assertEqual(conf_65, 0.65)

    def test_invalid_model_result_routes_human_review(self):
        """Verify invalid label or unparseable output routes to human_review."""
        categories = ["billing", "technical"]
        urgencies = ["low", "high"]

        # Case 1: Category outside schema
        bad_cat_output = ClassificationOutput(
            category="unknown_category",
            urgency="low",
            confidence=0.99,
            reasoning_summary="Bad label",
            needs_human_review=False,
        )
        route, reason, _ = determine_route(
            parsed_output=bad_cat_output,
            confidence_threshold=0.65,
            allowed_categories=categories,
            allowed_urgency_levels=urgencies,
        )
        self.assertEqual(route, "human_review")
        self.assertIn("Label validation failure", reason)

        # Case 2: Urgency outside schema
        bad_urg_output = ClassificationOutput(
            category="billing",
            urgency="extreme_emergency",
            confidence=0.99,
            reasoning_summary="Bad urgency",
            needs_human_review=False,
        )
        route, reason, _ = determine_route(
            parsed_output=bad_urg_output,
            confidence_threshold=0.65,
            allowed_categories=categories,
            allowed_urgency_levels=urgencies,
        )
        self.assertEqual(route, "human_review")
        self.assertIn("Label validation failure", reason)

        # Case 3: Parse error
        route, reason, conf = determine_route(
            parsed_output=None,
            confidence_threshold=0.65,
            allowed_categories=categories,
            allowed_urgency_levels=urgencies,
            parse_error_msg="Invalid JSON response",
        )
        self.assertEqual(route, "human_review")
        self.assertIsNone(conf)
        self.assertIn("Parse/LLM failure", reason)

        # Case 4: Explicit needs_human_review flag from model
        flagged_output = ClassificationOutput(
            category="billing",
            urgency="low",
            confidence=0.95,
            reasoning_summary="Ambiguous request needing human attention",
            needs_human_review=True,
        )
        route, reason, _ = determine_route(
            parsed_output=flagged_output,
            confidence_threshold=0.65,
            allowed_categories=categories,
            allowed_urgency_levels=urgencies,
        )
        self.assertEqual(route, "human_review")
        self.assertIn("needs_human_review", reason)


class TestEvaluationCalculation(unittest.TestCase):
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

    def test_evaluation_with_expected_labels(self):
        tickets_data = [
            {
                "ticket_id": "T-1",
                "customer_message": "msg 1",
                "expected_category": "billing",
                "expected_urgency": "low",
            },
            {
                "ticket_id": "T-2",
                "customer_message": "msg 2",
                "expected_category": "tech",
                "expected_urgency": "high",
            },
        ]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_data, f)

        runner = PipelineRunner(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
            dry_run=True,
        )
        runner.run()

        report_file = self.out_dir / "evaluation_report.json"
        self.assertTrue(report_file.exists())
        with open(report_file) as f:
            report = json.load(f)

        self.assertEqual(report["total_tickets"], 2)
        self.assertEqual(report["auto_triage_count"], 0)
        self.assertEqual(report["human_review_count"], 2)
        self.assertIn("category_accuracy", report)
        self.assertIn("urgency_accuracy", report)
        self.assertTrue(report["metadata"]["expected_labels_present"])

    def test_evaluation_without_expected_labels(self):
        tickets_data = [
            {"ticket_id": "T-1", "customer_message": "msg 1"},
            {"ticket_id": "T-2", "customer_message": "msg 2"},
        ]
        with open(self.tickets_file, "w") as f:
            json.dump(tickets_data, f)

        runner = PipelineRunner(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
            dry_run=True,
        )
        runner.run()

        report_file = self.out_dir / "evaluation_report.json"
        self.assertTrue(report_file.exists())
        with open(report_file) as f:
            report = json.load(f)

        self.assertEqual(report["total_tickets"], 2)
        self.assertIsNone(report["category_accuracy"])
        self.assertIsNone(report["urgency_accuracy"])
        self.assertFalse(report["metadata"]["expected_labels_present"])


class TestEndToEndDryRunAndValidation(unittest.TestCase):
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
            json.dump(
                [
                    {
                        "ticket_id": "TCK-1",
                        "customer_message": "Cannot login to app",
                        "expected_category": "technical",
                        "expected_urgency": "high",
                    }
                ],
                f,
            )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_dry_run_passes_validation(self):
        runner = PipelineRunner(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
            dry_run=True,
        )
        runner.run()

        errors = validate_artifacts(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
        )
        self.assertEqual(errors, [])

    def test_validation_detects_route_mismatch(self):
        runner = PipelineRunner(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
            dry_run=True,
        )
        runner.run()

        # Tamper with triage_results.json to cause route mismatch
        triage_file = self.out_dir / "triage_results.json"
        with open(triage_file, "r") as f:
            triage_data = json.load(f)
        triage_data[0]["route"] = "auto_triage"
        triage_data[0]["customer_reply"] = "Here is a reply."
        with open(triage_file, "w") as f:
            json.dump(triage_data, f)

        errors = validate_artifacts(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
        )
        self.assertTrue(any("Routing mismatch" in e for e in errors))

    def test_validation_detects_missing_artifact(self):
        runner = PipelineRunner(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
            dry_run=True,
        )
        runner.run()

        # Delete one required file
        (self.out_dir / "routing_decisions.json").unlink()

        errors = validate_artifacts(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
        )
        self.assertTrue(any("Required artifact is missing" in e for e in errors))

    def test_validation_detects_auto_triage_missing_reply(self):
        runner = PipelineRunner(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
            dry_run=True,
        )
        runner.run()

        # Modify both to auto_triage, but leave customer_reply None
        routing_file = self.out_dir / "routing_decisions.json"
        triage_file = self.out_dir / "triage_results.json"
        with open(routing_file, "r") as f:
            r_data = json.load(f)
        r_data[0]["route"] = "auto_triage"
        with open(routing_file, "w") as f:
            json.dump(r_data, f)

        with open(triage_file, "r") as f:
            t_data = json.load(f)
        t_data[0]["route"] = "auto_triage"
        t_data[0]["customer_reply"] = None
        t_data[0]["predicted_category"] = "billing"
        t_data[0]["predicted_urgency"] = "low"
        with open(triage_file, "w") as f:
            json.dump(t_data, f)

        errors = validate_artifacts(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
        )
        self.assertTrue(any("lacks a valid non-empty customer_reply" in e for e in errors))

    def test_validation_detects_label_outside_schema(self):
        runner = PipelineRunner(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
            dry_run=True,
        )
        runner.run()

        triage_file = self.out_dir / "triage_results.json"
        with open(triage_file, "r") as f:
            t_data = json.load(f)
        t_data[0]["predicted_category"] = "non_existent_category"
        with open(triage_file, "w") as f:
            json.dump(t_data, f)

        errors = validate_artifacts(
            tickets_path=self.tickets_file,
            schema_path=self.schema_file,
            output_dir=self.out_dir,
        )
        self.assertTrue(any("not in allowed categories" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
