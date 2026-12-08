from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

from .rules import CatalogEvent, parse_time

MODEL_SHA256 = "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
INSTRUCTION = "Instruct: Retrieve the catalog entry describing the same wildfire incident.\nQuery: "


def load_catalog(path: str | Path) -> tuple[CatalogEvent, ...]:
    events: list[CatalogEvent] = []
    seen: set[str] = set()
    required = {
        "event_id",
        "title",
        "description",
        "observed_from",
        "observed_to",
        "latitude",
        "longitude",
        "source_urls",
        "snapshot_url",
    }
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("catalog CSV is missing required columns")
        for row in reader:
            eid = (row["event_id"] or "").strip()
            if not eid or eid in seen:
                raise ValueError(f"empty or repeated catalog event ID: {eid!r}")
            seen.add(eid)
            try:
                urls = json.loads(row["source_urls"] or "[]")
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid source_urls JSON for {eid}") from exc
            if not isinstance(urls, list) or not all(
                isinstance(url, str) for url in urls
            ):
                raise ValueError(f"source_urls must be a JSON string array for {eid}")
            start, end = (
                parse_time(row["observed_from"]),
                parse_time(row["observed_to"]),
            )
            latitude = row["latitude"]
            longitude = row["longitude"]
            events.append(
                CatalogEvent(
                    eid,
                    row["title"],
                    row["description"],
                    start,
                    end,
                    float(latitude) if latitude else None,
                    float(longitude) if longitude else None,
                    tuple(urls),
                    row["snapshot_url"],
                )
            )
    return tuple(events)


def _document(event: CatalogEvent) -> str:
    return f"{event.title}\n{event.description}"


class TfidfScorer:
    def __init__(self, catalog: Sequence[CatalogEvent]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._ids = tuple(event.event_id for event in catalog)
        self._positions = {event_id: i for i, event_id in enumerate(self._ids)}
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self._matrix = self._vectorizer.fit_transform(
            [_document(event) for event in catalog]
        )

    def score(self, text: str, candidate_ids: Sequence[str]) -> Sequence[float]:
        if not candidate_ids:
            return ()
        query = self._vectorizer.transform([text])
        scores = (
            (self._matrix[[self._positions[item] for item in candidate_ids]] @ query.T)
            .toarray()
            .ravel()
        )
        return tuple(float(score) for score in scores)


class QwenScorer:
    def __init__(self, catalog: Sequence[CatalogEvent], model_path: str | Path):
        path = Path(model_path)
        if not path.is_file():
            raise OSError(f"Qwen GGUF model does not exist: {path}")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != MODEL_SHA256:
            raise ValueError(
                f"Qwen GGUF SHA-256 mismatch: expected {MODEL_SHA256}, got {digest}"
            )
        try:
            import numpy as np
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "QwenScorer requires llama-cpp-python and numpy"
            ) from exc
        self._np = np
        try:
            self._model = Llama(
                model_path=str(path),
                embedding=True,
                n_ctx=4096,
                n_batch=4096,
                n_ubatch=512,
                n_gpu_layers=0,
                n_threads=8,
                verbose=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Qwen model startup failed: {exc}") from exc
        self._ids = tuple(event.event_id for event in catalog)
        self._positions = {event_id: i for i, event_id in enumerate(self._ids)}
        docs = [_document(event) for event in catalog]
        self._vectors = self._embed(docs)

    def _embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        # Префикс Query задаёт режим retrieval, каталог остаётся документами без инструкции.
        vectors = self._model.embed(list(texts), truncate=False)
        result = self._np.asarray(vectors, dtype=self._np.float32)
        if (
            result.ndim != 2
            or result.shape[1] != 1024
            or not self._np.isfinite(result).all()
        ):
            raise RuntimeError("Qwen embedding inference returned invalid vectors")
        norms = self._np.linalg.norm(result, axis=1, keepdims=True)
        if (norms == 0).any():
            raise RuntimeError("Qwen embedding inference returned zero vectors")
        return cast("NDArray[np.float32]", result / norms)

    def score(self, text: str, candidate_ids: Sequence[str]) -> Sequence[float]:
        if not candidate_ids:
            return ()
        query = self._embed([INSTRUCTION + text])[0]
        positions = [self._positions[item] for item in candidate_ids]
        return tuple(float(score) for score in self._vectors[positions] @ query)
