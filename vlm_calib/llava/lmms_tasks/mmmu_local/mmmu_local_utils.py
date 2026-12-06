"""Offline MMMU validation helpers backed by lmms-eval's official scorer."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
from lmms_eval.tasks.mmmu import utils as official_mmmu


mmmu_doc_to_visual = official_mmmu.mmmu_doc_to_visual
mmmu_doc_to_text = official_mmmu.mmmu_doc_to_text


def mmmu_process_results(
    doc: dict[str, Any], results: list[str]
) -> dict[str, dict[str, Any]]:
    """Keep official answer parsing while retaining raw predictions."""

    processed = official_mmmu.mmmu_process_results(doc, results or [""])
    record = dict(processed["mmmu_acc"])
    record["raw_prediction"] = results[0].strip() if results else ""
    return {
        "exact_match_score": record,
        "submission": record,
    }


def _score_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "accuracy": 0.0,
            "correct": 0,
            "total": 0,
        }

    judgements, metric = official_mmmu.evaluate_mmmu(records)
    correct = sum(value == "Correct" for value in judgements.values())
    return {
        "accuracy": round(100.0 * float(metric["acc"]), 2),
        "correct": int(correct),
        "total": len(records),
    }


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)


def mmmu_aggregate_results(
    results: list[dict[str, Any]], args: Any
) -> float:
    """Write overall, domain, and subject metrics; return percentage accuracy."""

    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_subject[str(result["subdomain"])].append(result)

    subject_scores = {
        subject: _score_records(records)
        for subject, records in sorted(by_subject.items())
    }

    domain_scores: dict[str, dict[str, Any]] = {}
    for domain, subjects in official_mmmu.DOMAIN_CAT2SUB_CAT.items():
        domain_records = [
            record
            for subject in subjects
            for record in by_subject.get(subject, [])
        ]
        domain_scores[domain] = _score_records(domain_records)

    overall = _score_records(results)
    payload = {
        "overall": overall,
        "domains": domain_scores,
        "subjects": subject_scores,
        "scoring": "lmms_eval_official_mmmu_parser_and_evaluator",
        "accuracy_unit": "percent",
    }
    score_file = generate_submission_file(
        "mmmu_val_local_scores.json", args
    )
    _write_json(score_file, payload)
    return float(overall["accuracy"])


def mmmu_aggregate_predictions(
    results: list[dict[str, Any]], args: Any
) -> None:
    """Save both the compact submission mapping and auditable raw records."""

    ordered = sorted(results, key=lambda item: str(item["id"]))
    compact = {
        str(item["id"]): (
            item["parsed_pred"][0] if item.get("parsed_pred") else ""
        )
        for item in ordered
    }
    submission_file = generate_submission_file(
        "mmmu_val_local_predictions.json", args
    )
    records_file = generate_submission_file(
        "mmmu_val_local_records.json", args
    )
    _write_json(submission_file, compact)
    _write_json(records_file, ordered)
