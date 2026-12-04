import pandas as pd

from src.data.task_manifest import resumable_tasks, validate_completed_keys


def test_resume_excludes_running_complete_and_exhausted():
    manifest = pd.DataFrame({
        "status": ["PENDING", "FAILED", "FAILED", "RUNNING", "COMPLETED"],
        "attempts": [0, 1, 3, 1, 1],
        "max_attempts": [3, 3, 3, 3, 3],
    })
    assert resumable_tasks(manifest).index.tolist() == [0, 1]


def test_completed_key_validation():
    frame = pd.DataFrame({"cell_id": ["a", "b"], "year": [2024, 2024], "month": [1, 1]})
    validate_completed_keys(frame, {"a", "b"}, 2024, 1)
