from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import Protocol, cast

from .rules import (
    Candidate,
    CatalogEvent,
    MatchResult,
    Ranking,
    Report,
    Thresholds,
    compatible,
    decide,
    find_conflicts,
)


class Scorer(Protocol):
    def score(self, text: str, candidate_ids: Sequence[str]) -> Sequence[float]: ...


class Matcher:
    def __init__(self, catalog: Sequence[CatalogEvent], scorer: Scorer):
        self.catalog = tuple(catalog)
        self.scorer = scorer
        ids = [event.event_id for event in self.catalog]
        if len(set(ids)) != len(ids):
            raise ValueError("catalog event IDs must be unique")

    def rank(self, report: Report) -> Ranking:
        eligible = tuple(event for event in self.catalog if compatible(report, event))
        if not eligible:
            return Ranking((), ())
        raw = self.scorer.score(report.text, tuple(e.event_id for e in eligible))
        if len(raw) != len(eligible):
            raise ValueError("scorer must return one score per candidate ID")
        scores: list[float] = []
        for value in (cast(object, item) for item in raw):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError("scorer returned a nonnumeric score")  # noqa: TRY004
            score = float(value)
            if not math.isfinite(score):
                raise ValueError("scorer returned a non-finite score")
            scores.append(score)
        candidates = tuple(
            sorted(
                (Candidate(event, score) for event, score in zip(eligible, scores)),
                key=lambda item: (-item.score, item.event.event_id),
            )
        )
        # Конфликты ищем по всему каталогу, даже если вторая карточка отфильтрована.
        top_conflicts = find_conflicts(self.catalog, candidates[0].event)
        return Ranking(candidates, top_conflicts)

    def match(self, report: Report, thresholds: Thresholds) -> MatchResult:
        return decide(self.rank(report), thresholds)

    def match_many(
        self, reports: Sequence[Report], thresholds: Thresholds
    ) -> list[MatchResult]:
        return [self.match(report, thresholds) for report in reports]
