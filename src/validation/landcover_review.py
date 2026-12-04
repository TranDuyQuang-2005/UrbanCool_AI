"""Crash-safe, blind land-cover review storage and metric gates."""
from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Mapping

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


LABELS = (
    "WATER", "TREES", "GRASS", "FLOODED_VEGETATION", "CROPS",
    "SHRUB_SCRUB", "BUILT", "BARE", "SNOW_ICE",
)
REVIEW_TYPES = ("POINT", "DOMINANT_CELL", "CELL_FRACTIONS")
FINAL_STATUSES = ("REVIEWED", "UNSURE", "UNOBSERVABLE", "INVALID_REFERENCE")
REFERENCE_STATUSES = ("VALID", "PENDING_REFERENCE", "INVALID_REFERENCE")
CONFIDENCE_LEVELS = ("LOW", "MEDIUM", "HIGH")


@dataclass(frozen=True)
class ReviewRecord:
    sample_id: str
    cell_id: str
    review_type: str
    review_status: str
    reviewer_id: str
    confidence: str
    reference_status: str
    reference_source: str = ""
    reference_image_uri: str = ""
    reference_acquisition_date: str = ""
    reference_license: str = ""
    image_quality: str = ""
    image_coverage_percent: float | None = None
    primary_label: str | None = None
    class_fractions: Mapping[str, float] | None = None
    uncertain: bool = False
    cloudy: bool = False
    mixed_cover: bool = False
    notes: str = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sample_id(cell_id: object) -> str:
    return f"LC-{str(cell_id)}"


def blind_sample(row: Mapping[str, object]) -> dict[str, object]:
    """Return reviewer-visible fields without model/Dynamic World hints."""
    allowed = {
        "cell_id", "former_region", "spatial_block_id", "sample_longitude",
        "sample_latitude", "google_satellite_url", "bing_aerial_url",
    }
    result = {key: row.get(key) for key in allowed if key in row}
    result["sample_id"] = sample_id(row["cell_id"])
    return result


def _parse_acquisition(value: str) -> None:
    """Accept an ISO date or closed ISO date interval."""
    parts = value.split("/")
    if len(parts) not in (1, 2):
        raise ValueError("Reference acquisition date must be YYYY-MM-DD or start/end")
    try:
        parsed = [date.fromisoformat(part) for part in parts]
    except ValueError as exc:
        raise ValueError("Reference acquisition date must use ISO YYYY-MM-DD") from exc
    if len(parsed) == 2 and parsed[1] < parsed[0]:
        raise ValueError("Reference date interval ends before it starts")


def validate_review(record: ReviewRecord) -> None:
    if record.review_type not in REVIEW_TYPES:
        raise ValueError(f"Unknown review type: {record.review_type}")
    if record.review_status not in FINAL_STATUSES:
        raise ValueError(f"Unknown review status: {record.review_status}")
    if record.reference_status not in REFERENCE_STATUSES:
        raise ValueError(f"Unknown reference status: {record.reference_status}")
    if not record.reviewer_id.strip():
        raise ValueError("Reviewer ID is required")
    if record.confidence not in CONFIDENCE_LEVELS:
        raise ValueError("Confidence is required")
    if record.image_coverage_percent is not None and not 0 <= record.image_coverage_percent <= 100:
        raise ValueError("Image coverage must be between 0 and 100")
    if record.reference_status == "VALID":
        if not record.reference_source.strip() or not record.reference_acquisition_date.strip():
            raise ValueError("Valid reference requires source and acquisition date")
        _parse_acquisition(record.reference_acquisition_date)
    if record.review_status == "REVIEWED":
        if record.reference_status != "VALID":
            raise ValueError("REVIEWED requires a valid reference")
        if record.review_type in ("POINT", "DOMINANT_CELL") and record.primary_label not in LABELS:
            raise ValueError("Point/dominant review requires one valid primary label")
        if record.review_type == "CELL_FRACTIONS":
            fractions = dict(record.class_fractions or {})
            if not fractions or any(key not in LABELS for key in fractions):
                raise ValueError("Fraction review requires Dynamic World-compatible classes")
            if any(float(value) < 0 or float(value) > 100 for value in fractions.values()):
                raise ValueError("Class fractions must be percentages from 0 to 100")
            if abs(sum(float(value) for value in fractions.values()) - 100.0) > 0.5:
                raise ValueError("Class fractions must sum to 100% (tolerance 0.5)")
    elif not record.notes.strip():
        raise ValueError("Non-reviewed outcomes require explanatory notes")


class ReviewStore:
    """SQLite store. Each save is one durable transaction; the queue is read-only."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=15000")
        try:
            yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    sample_id TEXT PRIMARY KEY,
                    cell_id TEXT NOT NULL,
                    review_type TEXT NOT NULL,
                    review_status TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    reference_status TEXT NOT NULL,
                    reference_source TEXT NOT NULL,
                    reference_image_uri TEXT NOT NULL,
                    reference_acquisition_date TEXT NOT NULL,
                    reference_license TEXT NOT NULL,
                    image_quality TEXT NOT NULL,
                    image_coverage_percent REAL,
                    primary_label TEXT,
                    class_fractions_json TEXT NOT NULL,
                    uncertain INTEGER NOT NULL,
                    cloudy INTEGER NOT NULL,
                    mixed_cover INTEGER NOT NULL,
                    notes TEXT NOT NULL,
                    reviewed_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS review_history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sample_id TEXT NOT NULL,
                    saved_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(reviews)")}
            if "reference_image_uri" not in columns:
                connection.execute("ALTER TABLE reviews ADD COLUMN reference_image_uri TEXT NOT NULL DEFAULT ''")
            connection.commit()

    def save(self, record: ReviewRecord) -> None:
        validate_review(record)
        payload = asdict(record)
        now = utc_now()
        values = (
            record.sample_id, record.cell_id, record.review_type, record.review_status,
            record.reviewer_id.strip(), record.confidence, record.reference_status,
            record.reference_source.strip(), record.reference_image_uri.strip(), record.reference_acquisition_date.strip(),
            record.reference_license.strip(), record.image_quality.strip(),
            record.image_coverage_percent, record.primary_label,
            json.dumps(dict(record.class_fractions or {}), ensure_ascii=False, sort_keys=True),
            int(record.uncertain), int(record.cloudy), int(record.mixed_cover),
            record.notes.strip(), now, now,
        )
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO review_history(sample_id,saved_at_utc,payload_json) VALUES(?,?,?)",
                (record.sample_id, now, json.dumps(payload, ensure_ascii=False, sort_keys=True)),
            )
            connection.execute(
                """INSERT INTO reviews VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(sample_id) DO UPDATE SET
                  cell_id=excluded.cell_id, review_type=excluded.review_type,
                  review_status=excluded.review_status, reviewer_id=excluded.reviewer_id,
                  confidence=excluded.confidence, reference_status=excluded.reference_status,
                  reference_source=excluded.reference_source,
                  reference_image_uri=excluded.reference_image_uri,
                  reference_acquisition_date=excluded.reference_acquisition_date,
                  reference_license=excluded.reference_license, image_quality=excluded.image_quality,
                  image_coverage_percent=excluded.image_coverage_percent,
                  primary_label=excluded.primary_label,
                  class_fractions_json=excluded.class_fractions_json,
                  uncertain=excluded.uncertain, cloudy=excluded.cloudy,
                  mixed_cover=excluded.mixed_cover, notes=excluded.notes,
                  updated_at_utc=excluded.updated_at_utc""",
                values,
            )
            connection.commit()

    def get(self, identifier: str) -> dict[str, object] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM reviews WHERE sample_id=?", (identifier,)).fetchone()
        return self._decode(row) if row else None

    def all(self) -> list[dict[str, object]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM reviews ORDER BY sample_id").fetchall()
        return [self._decode(row) for row in rows]

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, object]:
        result = dict(row)
        result["class_fractions"] = json.loads(str(result.pop("class_fractions_json")))
        for field in ("uncertain", "cloudy", "mixed_cover"):
            result[field] = bool(result[field])
        return result

    def progress(self, total: int) -> dict[str, object]:
        with self.connect() as connection:
            counts = dict(connection.execute(
                "SELECT review_status,COUNT(*) FROM reviews GROUP BY review_status"
            ).fetchall())
        saved = sum(counts.values())
        return {"total": total, "saved": saved, "pending": max(total - saved, 0), "status_counts": counts}

    def export_csv(self, output: str | Path) -> Path:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = self.all()
        fields = list(rows[0]) if rows else ["sample_id", "cell_id", "review_status"]
        temporary = target.with_suffix(target.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                row = dict(row)
                row["class_fractions"] = json.dumps(row["class_fractions"], ensure_ascii=False, sort_keys=True)
                writer.writerow(row)
            handle.flush()
        temporary.replace(target)
        return target


def metrics_are_unlocked(reviews: Iterable[Mapping[str, object]]) -> bool:
    rows = list(reviews)
    return bool(rows) and all(
        row.get("review_status") == "REVIEWED" and row.get("reference_status") == "VALID"
        for row in rows
    )


def validation_frame(queue: pd.DataFrame, reviews: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Join only valid categorical reviews to hidden predictions after review."""
    reviewed = pd.DataFrame(list(reviews))
    if reviewed.empty:
        return pd.DataFrame(columns=["sample_id", "reference_label", "prediction_label", "sampling_weight"])
    valid = reviewed[
        reviewed.review_status.eq("REVIEWED")
        & reviewed.reference_status.eq("VALID")
        & reviewed.review_type.isin(["POINT", "DOMINANT_CELL"])
    ].copy()
    if valid.empty:
        return pd.DataFrame(columns=["sample_id", "reference_label", "prediction_label", "sampling_weight"])
    hidden = queue.assign(sample_id=queue.cell_id.map(sample_id))[
        ["sample_id", "stratification_class", "sampling_weight"]
    ]
    result = valid.merge(hidden, on="sample_id", how="inner", validate="one_to_one")
    return result.rename(columns={"primary_label": "reference_label", "stratification_class": "prediction_label"})


def categorical_metrics(frame: pd.DataFrame, weighted: bool = False) -> dict[str, object]:
    """Compute metrics only from explicitly valid reference/prediction pairs."""
    required = {"reference_label", "prediction_label"}
    if frame.empty or not required.issubset(frame):
        raise ValueError("VALID_REFERENCE_DATA_REQUIRED")
    if frame[list(required)].isna().any().any():
        raise ValueError("Reference and prediction labels must be complete")
    labels = sorted(set(frame.reference_label) | set(frame.prediction_label))
    weights = frame.sampling_weight.to_numpy() if weighted and "sampling_weight" in frame else None
    matrix = confusion_matrix(frame.reference_label, frame.prediction_label, labels=labels, sample_weight=weights)
    precision, recall, f1, support = precision_recall_fscore_support(
        frame.reference_label, frame.prediction_label, labels=labels,
        sample_weight=weights, zero_division=0,
    )
    diagonal = float(matrix.diagonal().sum())
    total = float(matrix.sum())
    return {
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "overall_accuracy": diagonal / total if total else None,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {"precision": float(precision[index]), "recall": float(recall[index]), "f1": float(f1[index]), "support": float(support[index])}
            for index, label in enumerate(labels)
        },
        "sampling_weighted": bool(weights is not None),
        "n": len(frame),
    }


def fraction_errors(reviews: Iterable[Mapping[str, object]], predictions: Mapping[str, Mapping[str, float]]) -> dict[str, object]:
    """Mean absolute percentage-point error by class for valid fraction reviews."""
    rows = [row for row in reviews if row.get("review_status") == "REVIEWED" and row.get("reference_status") == "VALID" and row.get("review_type") == "CELL_FRACTIONS"]
    if not rows:
        raise ValueError("VALID_FRACTION_REFERENCE_DATA_REQUIRED")
    errors: dict[str, list[float]] = {label: [] for label in LABELS}
    for row in rows:
        identifier = str(row["sample_id"])
        if identifier not in predictions:
            continue
        reference = row.get("class_fractions") or {}
        for label in LABELS:
            errors[label].append(abs(float(reference.get(label, 0)) - float(predictions[identifier].get(label, 0))))
    return {"n": len(rows), "mae_percentage_points": {label: sum(values) / len(values) for label, values in errors.items() if values}}
