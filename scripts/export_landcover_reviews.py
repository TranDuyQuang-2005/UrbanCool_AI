"""Export transactionally saved reviews without modifying the candidate queue."""
from pathlib import Path

from src.validation.landcover_review import ReviewStore

ROOT = Path(__file__).resolve().parents[1]
store = ReviewStore(ROOT / "data/validation/landcover_reviews.sqlite3")
print(store.export_csv(ROOT / "data/validation/exports/landcover_reviews.csv"))

