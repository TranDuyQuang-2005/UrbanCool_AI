from scripts.manage_ee_sample_exports import PERIODS, POINTS


def test_sample_queue_scope_is_bounded():
    assert len(POINTS) == 4
    assert set(PERIODS) == {(2024, 1), (2024, 4), (2023, 1)}
    assert len(POINTS) * len(PERIODS) == 12
