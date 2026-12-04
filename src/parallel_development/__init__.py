"""Local-only Phase 18 parallel development utilities.

The package deliberately has no Earth Engine client dependency and never writes
canonical execution artifacts.  It is safe to import while Historical Full is
running.
"""

from .integration import ObservationStatus, classify_observation_status
from .asof import AvailabilityClass, build_forecast_pairs, classify_availability
from .hotspots import AnnualHotspotProtocol, annual_persistence, monthly_relative_hotspot

__all__ = [
    "AnnualHotspotProtocol",
    "AvailabilityClass",
    "ObservationStatus",
    "annual_persistence",
    "build_forecast_pairs",
    "classify_availability",
    "classify_observation_status",
    "monthly_relative_hotspot",
]
