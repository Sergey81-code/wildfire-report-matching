from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Literal


def parse_time(value: datetime | date | str | None) -> datetime | None:
    is_date = False
    if value is None:
        return None
    if isinstance(value, str) and value == "":
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, datetime.min.time())
    elif isinstance(value, str):
        is_date = len(value) == 10 and value[4:5] == "-" and value[7:8] == "-"
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            try:
                parsed = datetime.combine(
                    date.fromisoformat(value), datetime.min.time()
                )
            except ValueError as exc:
                raise ValueError(f"invalid ISO date/time: {value!r}") from exc
    else:
        raise ValueError("time must be an ISO string, date, datetime, or None")  # noqa: TRY004
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        if isinstance(value, str) and not is_date:
            raise ValueError("datetime strings must include a timezone")
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def coordinate(value: object, low: float, high: float, label: str) -> float | None:
    if value is None or value == "":
        return None
    if not isinstance(value, (int, float, str)):
        raise ValueError(f"{label} must be numeric")  # noqa: TRY004
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{label} must be finite and between {low} and {high}")
    return number


def _nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


@dataclass(frozen=True)
class Report:
    text: str
    observed_at: datetime | date | str | None = None
    latitude: float | None = None
    longitude: float | None = None

    def __post_init__(self) -> None:
        if not _nonempty_string(self.text):
            raise ValueError("report text must not be empty")
        object.__setattr__(self, "observed_at", parse_time(self.observed_at))
        lat = coordinate(self.latitude, -90, 90, "latitude")
        lon = coordinate(self.longitude, -180, 180, "longitude")
        if (lat is None) != (lon is None):
            raise ValueError("latitude and longitude must be provided together")
        object.__setattr__(self, "latitude", lat)
        object.__setattr__(self, "longitude", lon)


@dataclass(frozen=True)
class Thresholds:
    reject: float
    accept: float
    gap: float

    def __post_init__(self) -> None:
        vals = (self.reject, self.accept, self.gap)
        if not all(_finite_number(v) for v in vals):
            raise ValueError("thresholds must be finite numbers")
        if self.reject > self.accept or self.gap < 0:
            raise ValueError("require reject <= accept and gap >= 0")


@dataclass(frozen=True)
class CatalogEvent:
    event_id: str
    title: str
    description: str
    observed_from: datetime | None
    observed_to: datetime | None
    latitude: float | None
    longitude: float | None
    source_urls: tuple[str, ...]
    snapshot_url: str

    def __post_init__(self) -> None:
        if not _nonempty_string(self.event_id) or not _nonempty_string(self.title):
            raise ValueError("catalog event ID and title must not be empty")
        start, end = parse_time(self.observed_from), parse_time(self.observed_to)
        if start is not None and end is not None and start > end:
            raise ValueError(f"invalid observed interval for {self.event_id}")
        object.__setattr__(self, "observed_from", start)
        object.__setattr__(self, "observed_to", end)
        lat = coordinate(self.latitude, -90, 90, "latitude")
        lon = coordinate(self.longitude, -180, 180, "longitude")
        if (lat is None) != (lon is None):
            raise ValueError(f"catalog coordinates must be paired for {self.event_id}")
        object.__setattr__(self, "latitude", lat)
        object.__setattr__(self, "longitude", lon)
        object.__setattr__(self, "source_urls", tuple(self.source_urls))


@dataclass(frozen=True)
class Candidate:
    event: CatalogEvent
    score: float


@dataclass(frozen=True)
class Ranking:
    candidates: tuple[Candidate, ...]
    conflict_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MatchResult:
    status: Literal["MATCH", "REVIEW", "NO_MATCH"]
    event_id: str | None
    candidates: tuple[Candidate, ...]
    conflict_ids: tuple[str, ...] = ()


def title_key(title: str) -> str:
    return " ".join(title.casefold().split())


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(min(1.0, a)))


def compatible(report: Report, event: CatalogEvent) -> bool:
    at = parse_time(report.observed_at)
    start = parse_time(event.observed_from)
    end = parse_time(event.observed_to)
    if (
        at is not None
        and start is not None
        and end is not None
        and (start - at > timedelta(days=7) or at - end > timedelta(days=7))
    ):
        return False
    return not (
        report.latitude is not None
        and report.longitude is not None
        and event.latitude is not None
        and event.longitude is not None
        and haversine_km(
            report.latitude, report.longitude, event.latitude, event.longitude
        )
        > 120
    )


def find_conflicts(
    catalog: tuple[CatalogEvent, ...], event: CatalogEvent
) -> tuple[str, ...]:
    ids = {event.event_id}
    for other in catalog:
        if other.event_id == event.event_id or title_key(other.title) != title_key(
            event.title
        ):
            continue
        if (
            event.latitude is None
            or event.longitude is None
            or other.latitude is None
            or other.longitude is None
        ):
            continue
        if (
            haversine_km(
                event.latitude, event.longitude, other.latitude, other.longitude
            )
            > 5
        ):
            continue
        if (
            event.observed_from is None
            or event.observed_to is None
            or other.observed_from is None
            or other.observed_to is None
        ):
            continue
        if max(event.observed_from, other.observed_from) - min(
            event.observed_to, other.observed_to
        ) > timedelta(days=7):
            continue
        ids.add(other.event_id)
    return tuple(sorted(ids)) if len(ids) > 1 else ()


def decide(ranking: Ranking, thresholds: Thresholds) -> MatchResult:
    candidates = ranking.candidates
    if not candidates or candidates[0].score < thresholds.reject:
        return MatchResult("NO_MATCH", None, candidates, ranking.conflict_ids)
    if ranking.conflict_ids:
        return MatchResult("REVIEW", None, candidates, ranking.conflict_ids)
    top = candidates[0]
    if top.score < thresholds.accept or (
        len(candidates) > 1 and top.score - candidates[1].score < thresholds.gap
    ):
        return MatchResult("REVIEW", None, candidates, ())
    return MatchResult("MATCH", top.event.event_id, candidates, ())
