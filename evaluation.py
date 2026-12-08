from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from wildfire_match import Matcher, MatchResult, Ranking, Report, Thresholds, decide


class ExpectedCase(Protocol):
    expected_status: str
    expected_event_id: str | None


TFIDF_GRID = tuple(
    Thresholds(reject, accept, gap)
    for reject in (0.05, 0.10, 0.20, 0.30)
    for accept in (0.15, 0.25, 0.40, 0.55)
    for gap in (0.02, 0.05, 0.10)
    if reject <= accept
)
QWEN_GRID = tuple(
    Thresholds(reject, accept, gap)
    for reject in (0.25, 0.35, 0.45, 0.55, 0.65)
    for accept in (0.45, 0.55, 0.65, 0.75, 0.85)
    for gap in (0.02, 0.04, 0.08)
    if reject <= accept
)


@dataclass(frozen=True)
class EvaluationCase:
    report_id: str
    incident_group: str
    text: str
    observed_at: str | None
    latitude: float | None
    longitude: float | None
    expected_status: str
    expected_event_id: str | None
    provenance: str
    source_event_ids: tuple[str, ...]
    source_urls: tuple[str, ...]
    rationale: str
    close_negative: bool

    def to_report(self) -> Report:
        return Report(self.text, self.observed_at, self.latitude, self.longitude)


def load_cases(path: str | Path) -> tuple[EvaluationCase, ...]:
    cases = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "report_id",
            "incident_group",
            "text",
            "observed_at",
            "latitude",
            "longitude",
            "expected_status",
            "expected_event_id",
            "provenance",
            "source_event_ids",
            "source_urls",
            "rationale",
            "close_negative",
        }
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("evaluation CSV is missing required columns")
        for row in reader:
            report_id = (row["report_id"] or "").strip()
            if not report_id or report_id in seen:
                raise ValueError(f"empty or repeated report ID: {report_id!r}")
            seen.add(report_id)
            try:
                source_ids = json.loads(row["source_event_ids"] or "[]")
                source_urls = json.loads(row["source_urls"] or "[]")
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid source JSON for {report_id}") from exc
            if not all(isinstance(items, list) for items in (source_ids, source_urls)):
                raise ValueError(f"source fields must be JSON arrays for {report_id}")
            status = row["expected_status"]
            event_id = row["expected_event_id"] or None
            if status not in {"MATCH", "REVIEW", "NO_MATCH"}:
                raise ValueError(f"invalid expected status for {report_id}")
            if (status == "MATCH") != (event_id is not None):
                raise ValueError(
                    f"expected event ID is required only for MATCH: {report_id}"
                )
            cases.append(
                EvaluationCase(
                    report_id=report_id,
                    incident_group=row["incident_group"],
                    text=row["text"],
                    observed_at=row["observed_at"] or None,
                    latitude=float(row["latitude"]) if row["latitude"] else None,
                    longitude=float(row["longitude"]) if row["longitude"] else None,
                    expected_status=status,
                    expected_event_id=event_id,
                    provenance=row["provenance"],
                    source_event_ids=tuple(source_ids),
                    source_urls=tuple(source_urls),
                    rationale=row["rationale"],
                    close_negative=row["close_negative"] == "1",
                )
            )
    return tuple(cases)


def rank_cases(cases: Sequence[EvaluationCase], matcher: Matcher) -> dict[str, Ranking]:
    ids = [case.report_id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("report IDs must be unique before ranking")
    return {case.report_id: matcher.rank(case.to_report()) for case in cases}


def ordered_rankings(
    cases: Sequence[EvaluationCase], rankings: Mapping[str, Ranking]
) -> tuple[Ranking, ...]:
    ids = [case.report_id for case in cases]
    if len(set(ids)) != len(ids) or set(ids) != set(rankings):
        raise ValueError("ranking report IDs must match case report IDs exactly")
    return tuple(rankings[case.report_id] for case in cases)


def same_candidate_sets(
    cases: Sequence[EvaluationCase],
    first: Mapping[str, Ranking],
    second: Mapping[str, Ranking],
) -> bool:
    left = ordered_rankings(cases, first)
    right = ordered_rankings(cases, second)
    return all(
        {c.event.event_id for c in a.candidates}
        == {c.event.event_id for c in b.candidates}
        for a, b in zip(left, right)
    )


def results_for(
    rankings: Sequence[Ranking], thresholds: Thresholds
) -> tuple[MatchResult, ...]:
    return tuple(decide(ranking, thresholds) for ranking in rankings)


def select_thresholds(
    dev_cases: Sequence[ExpectedCase],
    dev_rankings: Sequence[Ranking],
    grid: Iterable[Thresholds],
) -> Thresholds:
    if len(dev_cases) != len(dev_rankings):
        raise ValueError("development cases and rankings must have equal length")
    candidates = tuple(grid)
    if not candidates:
        raise ValueError("threshold grid must not be empty")
    best: Thresholds | None = None
    best_key: tuple[int, int, int] | None = None
    for thresholds in candidates:
        results = [decide(ranking, thresholds) for ranking in dev_rankings]
        metrics = summarize(dev_cases, results)
        key = (
            int(metrics["correct_link"]) - 2 * int(metrics["false_link"]),
            int(metrics["exact_decisions"]),
            -int(metrics["review_count"]),
        )
        if best_key is None or key > best_key:
            best, best_key = thresholds, key
    if best is None:
        raise ValueError("no threshold candidate was evaluated")
    return best


def summarize(
    cases: Sequence[ExpectedCase], results: Sequence[MatchResult]
) -> dict[str, int | float]:
    if len(cases) != len(results):
        raise ValueError("cases and results must have equal length")
    expected_matches = sum(case.expected_status == "MATCH" for case in cases)
    predicted_matches = sum(result.status == "MATCH" for result in results)
    correct = sum(
        case.expected_status == "MATCH"
        and result.status == "MATCH"
        and result.event_id == case.expected_event_id
        for case, result in zip(cases, results)
    )
    false_link = predicted_matches - correct
    exact = sum(
        result.status == case.expected_status
        and (
            case.expected_status != "MATCH" or result.event_id == case.expected_event_id
        )
        for case, result in zip(cases, results)
    )
    review_count = sum(result.status == "REVIEW" for result in results)
    recall_hits = sum(
        case.expected_status == "MATCH"
        and any(
            candidate.event.event_id == case.expected_event_id
            for candidate in result.candidates[:3]
        )
        for case, result in zip(cases, results)
    )
    total = len(cases)
    return {
        "total_count": total,
        "expected_match_count": expected_matches,
        "predicted_match_count": predicted_matches,
        "correct_link": correct,
        "false_link": false_link,
        "exact_decisions": exact,
        "review_count": review_count,
        "link_precision": correct / predicted_matches if predicted_matches else 0.0,
        "link_recall": correct / expected_matches if expected_matches else 0.0,
        "recall_at_3": recall_hits / expected_matches if expected_matches else 0.0,
        "decision_accuracy": exact / total if total else 0.0,
        "review_rate": review_count / total if total else 0.0,
    }
