"""Tests for models/timing.py, the pod timing check, written before it."""
from models import timing


def test_rate_leaves_out_the_warm_up_before_the_first_check():
    rows = [{"updates": "200", "wall_s": "130.0"},          # start-up, data loading and warm-up end here
            {"updates": "400", "wall_s": "230.0"},
            {"updates": "600", "wall_s": "330.0"}]
    assert timing.rate(rows) == 400 / 200


def test_the_phases_are_U_alone_then_P_at_1_2_and_4_processes():
    assert [(kind, procs) for kind, procs, _ in timing.phases(600, 400)] == [("U", 1), ("P", 1), ("P", 2), ("P", 4)]
