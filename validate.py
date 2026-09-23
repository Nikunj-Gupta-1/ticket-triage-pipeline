"""Validation script for ticket-triage-pipeline artifacts.

Validates that all pipeline artifacts exist, are valid JSON/JSONL, satisfy schema constraints,
maintain routing consistency, adhere to field-level requirements, and correctly compute evaluation metrics.

Usage:
    python validate.py --tickets tickets.json --schema label_schema.json --output-dir artifacts
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Set


def validate_artifacts(
    tickets_path: Path,
    schema_path: Path,
    output_dir: Path,
) -> List[str]:
    """Validate pipeline artifacts and return a list of error strings (empty if valid)."""
    errors: List[str] = []

    tickets_path = Path(tickets_path)
    schema_path = Path(schema_path)
    output_dir = Path(output_dir)

    # 1. Verify source inputs exist and parse
    if not tickets_path.exists():
        errors.append(f"Source tickets file does not exist: {tickets_path}")
        return errors
    if not schema_path.exists():
        errors.append(f"Schema file does not exist: {schema_path}")
        return errors

    try:
        with open(tickets_path, "r", encoding="utf-8") as f:
            source_tickets = json.load(f)
        if not isinstance(source_tickets, list):
            errors.append(f"Source tickets file {tickets_path} must be a JSON array.")
            return errors
    except Exception as e:
        errors.append(f"Failed to parse source tickets file {tickets_path}: {e}")
        return errors

    try:
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        if not isinstance(schema, dict) or "categories" not in schema or "urgency_levels" not in schema:
            errors.append(f"Schema file {schema_path} must contain 'categories' and 'urgency_levels' arrays.")
            return errors
        if not isinstance(schema["categories"], list) or not isinstance(schema["urgency_levels"], list):
            errors.append("Schema 'categories' and 'urgency_levels' must both be JSON arrays.")
            return errors
        allowed_categories = set(schema["categories"])
        allowed_urgency_levels = set(schema["urgency_levels"])
    except Exception as e:
        errors.append(f"Failed to parse schema file {schema_path}: {e}")
        return errors

    source_ticket_ids: List[str] = []
    seen_ids: Set[str] = set()
    for idx, t in enumerate(source_tickets):
        if not isinstance(t, dict):
            errors.append(f"Source ticket at index {idx} is not a JSON object.")
            continue
        tid = t.get("ticket_id")
        if not tid or not isinstance(tid, str) or not tid.strip():
            errors.append(f"Source ticket at index {idx} has missing or invalid 'ticket_id'.")
            continue
        if tid in seen_ids:
            errors.append(f"Duplicate 'ticket_id' found in source tickets: '{tid}'.")
        seen_ids.add(tid)
        source_ticket_ids.append(tid)

    if errors:
        return errors

    source_ticket_ids_set = set(source_ticket_ids)

    # 2. Check required artifacts exist
    required_files = [
        "preprocessed_tickets.json",
        "routing_decisions.json",
        "triage_results.json",
        "prediction_comparison.json",
        "evaluation_report.json",
        "llm_calls.jsonl",
    ]

    for filename in required_files:
        filepath = output_dir / filename
        if not filepath.exists():
            errors.append(f"Required artifact is missing: {filepath}")

    if errors:
        return errors

    # 3. Check JSON / JSONL validity
    parsed_artifacts: Dict[str, Any] = {}
    for filename in required_files:
        filepath = output_dir / filename
        if filename.endswith(".json"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    parsed_artifacts[filename] = json.load(f)
            except Exception as e:
                errors.append(f"Artifact {filename} is not valid JSON: {e}")
        elif filename.endswith(".jsonl"):
            lines_data = []
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    for line_idx, line in enumerate(f, start=1):
                        stripped = line.strip()
                        if stripped:
                            lines_data.append(json.loads(stripped))
                parsed_artifacts[filename] = lines_data
            except Exception as e:
                errors.append(f"Artifact {filename} contains invalid JSON on line {line_idx}: {e}")

    if errors:
        return errors

    # 4. Check coverage of source tickets across artifacts
    preprocessed = parsed_artifacts["preprocessed_tickets.json"]
    routing = parsed_artifacts["routing_decisions.json"]
    triage = parsed_artifacts["triage_results.json"]
    comparison = parsed_artifacts["prediction_comparison.json"]
    evaluation = parsed_artifacts["evaluation_report.json"]
    llm_calls = parsed_artifacts["llm_calls.jsonl"]

    if not isinstance(preprocessed, list):
        errors.append("preprocessed_tickets.json must be a JSON array.")
    if not isinstance(routing, list):
        errors.append("routing_decisions.json must be a JSON array.")
    if not isinstance(triage, list):
        errors.append("triage_results.json must be a JSON array.")
    if not isinstance(comparison, list):
        errors.append("prediction_comparison.json must be a JSON array.")
    if not isinstance(evaluation, dict):
        errors.append("evaluation_report.json must be a JSON object.")
    if not isinstance(llm_calls, list):
        errors.append("llm_calls.jsonl must contain valid JSON lines.")

    if errors:
        return errors

    # Check 1:1 coverage and absence of duplicates/extras
    for artifact_name, artifact_list in [
        ("preprocessed_tickets.json", preprocessed),
        ("routing_decisions.json", routing),
        ("triage_results.json", triage),
        ("prediction_comparison.json", comparison),
    ]:
        item_ids = [item.get("ticket_id") for item in artifact_list if isinstance(item, dict)]
        if len(item_ids) != len(artifact_list):
            errors.append(f"{artifact_name} contains records with missing 'ticket_id' or non-dict items.")
        if len(item_ids) != len(set(item_ids)):
            errors.append(f"{artifact_name} contains duplicate ticket IDs.")
        item_ids_set = set(item_ids)
        missing_ids = source_ticket_ids_set - item_ids_set
        if missing_ids:
            errors.append(f"{artifact_name} is missing source tickets: {sorted(missing_ids)}")
        extra_ids = item_ids_set - source_ticket_ids_set
        if extra_ids:
            errors.append(f"{artifact_name} contains unexpected extra ticket IDs: {sorted(extra_ids)}")

    # 5. Record schema and field typing validation
    # 5a. preprocessed_tickets.json
    for p in preprocessed:
        if not isinstance(p, dict):
            continue
        tid = p.get("ticket_id")
        for fld in ("ticket_id", "original_text", "cleaned_text"):
            if not isinstance(p.get(fld), str):
                errors.append(f"preprocessed_tickets ticket {tid}: field '{fld}' must be a string.")
        for fld in ("char_count", "word_count"):
            val = p.get(fld)
            if not isinstance(val, int) or val < 0:
                errors.append(f"preprocessed_tickets ticket {tid}: field '{fld}' must be a non-negative integer.")

    # 5b. routing_decisions.json & triage_results.json agreement and constraints
    routing_map = {r.get("ticket_id"): r for r in routing if isinstance(r, dict)}
    triage_map = {t.get("ticket_id"): t for t in triage if isinstance(t, dict)}

    for tid in source_ticket_ids:
        r_entry = routing_map.get(tid)
        t_entry = triage_map.get(tid)
        if not r_entry or not t_entry:
            continue

        route_decision = r_entry.get("route")
        triage_route = t_entry.get("route")

        if route_decision != triage_route:
            errors.append(
                f"Routing mismatch for ticket {tid}: routing_decisions has '{route_decision}', "
                f"but triage_results has '{triage_route}'"
            )

        if triage_route not in ("auto_triage", "human_review"):
            errors.append(
                f"Ticket {tid} has invalid route '{triage_route}'. Must be 'auto_triage' or 'human_review'."
            )

        # Confidence checks
        r_conf = r_entry.get("confidence")
        t_conf = t_entry.get("confidence")
        if r_conf != t_conf:
            errors.append(f"Confidence mismatch for ticket {tid}: routing has {r_conf} vs triage {t_conf}.")
        for conf_val in (r_conf, t_conf):
            if conf_val is not None:
                if not isinstance(conf_val, (int, float)) or math.isnan(conf_val) or math.isinf(conf_val) or not (0.0 <= conf_val <= 1.0):
                    errors.append(f"Ticket {tid} has invalid confidence value: {conf_val}")

        # auto_triage constraints
        if triage_route == "auto_triage":
            cust_reply = t_entry.get("customer_reply")
            if not cust_reply or not isinstance(cust_reply, str) or not cust_reply.strip():
                errors.append(f"auto_triage ticket {tid} lacks a valid non-empty customer_reply.")
            if t_entry.get("internal_note") is not None:
                errors.append(f"auto_triage ticket {tid} must not have an internal_note.")
            cat = t_entry.get("predicted_category")
            if not cat or cat not in allowed_categories:
                errors.append(f"auto_triage ticket {tid} predicted_category '{cat}' not in schema categories.")
            urg = t_entry.get("predicted_urgency")
            if not urg or urg not in allowed_urgency_levels:
                errors.append(f"auto_triage ticket {tid} predicted_urgency '{urg}' not in schema urgency levels.")

        # human_review constraints
        elif triage_route == "human_review":
            if t_entry.get("customer_reply") is not None:
                errors.append(f"human_review ticket {tid} must not have a customer_reply.")
            internal_note = t_entry.get("internal_note")
            if not internal_note or not isinstance(internal_note, str) or not internal_note.strip():
                errors.append(f"human_review ticket {tid} lacks a valid non-empty internal_note.")

        # Label schema adherence for non-null predictions
        pred_cat = t_entry.get("predicted_category")
        if pred_cat is not None and pred_cat not in allowed_categories:
            errors.append(
                f"Ticket {tid} predicted_category '{pred_cat}' is not in allowed categories: {allowed_categories}"
            )
        pred_urg = t_entry.get("predicted_urgency")
        if pred_urg is not None and pred_urg not in allowed_urgency_levels:
            errors.append(
                f"Ticket {tid} predicted_urgency '{pred_urg}' is not in allowed urgency levels: {allowed_urgency_levels}"
            )

    # 5c. prediction_comparison.json field types
    for c in comparison:
        if not isinstance(c, dict):
            continue
        tid = c.get("ticket_id")
        for fld in ("category_correct", "urgency_correct"):
            val = c.get(fld)
            if val is not None and not isinstance(val, bool):
                errors.append(f"prediction_comparison ticket {tid}: field '{fld}' must be boolean or null.")

    # 5d. llm_calls.jsonl record schema
    for idx, call in enumerate(llm_calls, start=1):
        if not isinstance(call, dict):
            errors.append(f"llm_calls.jsonl line {idx} is not a JSON object.")
            continue
        stage = call.get("stage")
        if stage not in ("classification", "reply_generation"):
            errors.append(f"llm_calls.jsonl line {idx}: invalid stage '{stage}'.")
        for fld in ("ticket_id", "timestamp", "provider", "model", "prompt_hash", "output_artifact"):
            val = call.get(fld)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"llm_calls.jsonl line {idx}: field '{fld}' must be a non-empty string.")
        # Validate timestamp format
        ts = call.get("timestamp")
        if ts:
            try:
                datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except Exception:
                errors.append(f"llm_calls.jsonl line {idx}: timestamp '{ts}' is not valid ISO-8601.")
        # Validate prompt_hash is a 64-character hex string (SHA-256)
        ph = call.get("prompt_hash")
        if ph and (len(ph) != 64 or not re.fullmatch(r"[0-9a-fA-F]{64}", ph)):
            errors.append(f"llm_calls.jsonl line {idx}: prompt_hash must be a valid 64-char SHA-256 hex string.")

    # 6. Evaluation metrics verification & consistency
    total_tickets = evaluation.get("total_tickets")
    auto_count = evaluation.get("auto_triage_count")
    human_count = evaluation.get("human_review_count")
    failure_count = evaluation.get("parse_or_validation_failure_count")

    if total_tickets != len(source_tickets):
        errors.append(
            f"Evaluation total_tickets ({total_tickets}) does not match source count ({len(source_tickets)})"
        )

    expected_auto = sum(1 for r in triage if r.get("route") == "auto_triage")
    expected_human = sum(1 for r in triage if r.get("route") == "human_review")

    if auto_count != expected_auto:
        errors.append(
            f"Evaluation auto_triage_count ({auto_count}) does not match triage_results count ({expected_auto})"
        )
    if human_count != expected_human:
        errors.append(
            f"Evaluation human_review_count ({human_count}) does not match triage_results count ({expected_human})"
        )
    if auto_count + human_count != total_tickets:
        errors.append(
            f"Evaluation counts mismatch: auto ({auto_count}) + human ({human_count}) != total ({total_tickets})"
        )

    # Recompute accuracy from prediction_comparison.json with correct denominator:
    # Denominator = records where both the expected label and a usable predicted label are available
    cat_evaluable = 0
    cat_correct = 0
    urg_evaluable = 0
    urg_correct = 0

    for c in comparison:
        exp_cat = c.get("expected_category")
        pred_cat = c.get("predicted_category")
        if exp_cat is not None and pred_cat is not None and pred_cat in allowed_categories:
            cat_evaluable += 1
            if c.get("category_correct") is True:
                cat_correct += 1

        exp_urg = c.get("expected_urgency")
        pred_urg = c.get("predicted_urgency")
        if exp_urg is not None and pred_urg is not None and pred_urg in allowed_urgency_levels:
            urg_evaluable += 1
            if c.get("urgency_correct") is True:
                urg_correct += 1

    expected_cat_acc = round(cat_correct / cat_evaluable, 4) if cat_evaluable > 0 else None
    expected_urg_acc = round(urg_correct / urg_evaluable, 4) if urg_evaluable > 0 else None

    report_cat_acc = evaluation.get("category_accuracy")
    report_urg_acc = evaluation.get("urgency_accuracy")

    if report_cat_acc != expected_cat_acc:
        errors.append(
            f"Evaluation category_accuracy mismatch: report has {report_cat_acc}, expected {expected_cat_acc} "
            f"(evaluable={cat_evaluable}, correct={cat_correct})."
        )
    if report_urg_acc != expected_urg_acc:
        errors.append(
            f"Evaluation urgency_accuracy mismatch: report has {report_urg_acc}, expected {expected_urg_acc} "
            f"(evaluable={urg_evaluable}, correct={urg_correct})."
        )

    # 7. Optional Stretch: Validate confusion_summary.json if present
    confusion_file = output_dir / "confusion_summary.json"
    if confusion_file.exists():
        try:
            with open(confusion_file, "r", encoding="utf-8") as f:
                cdata = json.load(f)
            if not isinstance(cdata, dict):
                errors.append("confusion_summary.json must be a JSON object.")
            else:
                if "matrix" not in cdata or not isinstance(cdata["matrix"], dict):
                    errors.append("confusion_summary.json missing 'matrix' object.")
                if "mismatches" not in cdata or not isinstance(cdata["mismatches"], list):
                    errors.append("confusion_summary.json missing 'mismatches' array.")
                if "total_evaluated" not in cdata or not isinstance(cdata["total_evaluated"], int):
                    errors.append("confusion_summary.json missing integer 'total_evaluated'.")
                if "total_mismatches" not in cdata or not isinstance(cdata["total_mismatches"], int):
                    errors.append("confusion_summary.json missing integer 'total_mismatches'.")
        except Exception as e:
            errors.append(f"Failed to parse confusion_summary.json: {e}")

    return errors


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate pipeline output artifacts against schema, routing, and evaluation constraints."
    )
    parser.add_argument(
        "--tickets",
        type=Path,
        default=Path("tickets.json"),
        help="Path to source tickets JSON fixture",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("label_schema.json"),
        help="Path to label schema JSON fixture",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory containing output artifacts",
    )
    return parser


def main() -> None:
    parser = build_cli_parser()
    args = parser.parse_args()

    errors = validate_artifacts(
        tickets_path=args.tickets,
        schema_path=args.schema,
        output_dir=args.output_dir,
    )

    if errors:
        print("\n" + "=" * 60)
        print("VALIDATION FAILED with the following errors:")
        print("=" * 60)
        for idx, err in enumerate(errors, 1):
            print(f"[{idx}] {err}")
        print("=" * 60 + "\n")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("VALIDATION SUCCESS: All pipeline artifacts are valid, complete, and consistent!")
    print(f"Validated artifacts in: {args.output_dir}")
    print("=" * 60 + "\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
