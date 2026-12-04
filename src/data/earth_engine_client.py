"""Small, credential-free Google Earth Engine client wrapper."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EarthEngineStatus:
    status: str
    project: str
    message: str
    collection_size: int | None = None


def initialize(project: str) -> EarthEngineStatus:
    """Initialize Earth Engine and run a minimal public-collection probe.

    OAuth credentials are intentionally delegated to Earth Engine's local
    credential store and are never read or written by this project.
    """
    try:
        import ee
    except ImportError as exc:
        return EarthEngineStatus("BLOCKED_DEPENDENCY", project, str(exc))

    try:
        ee.Initialize(project=project)
        size = int(
            ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
            .filterDate("2025-01-01", "2025-01-02")
            .size()
            .getInfo()
        )
    except Exception as exc:  # EE exposes multiple auth/network exception types.
        return EarthEngineStatus("BLOCKED_AUTH", project, f"{type(exc).__name__}: {exc}")
    return EarthEngineStatus("READY", project, "Initialization and public collection probe passed", size)

