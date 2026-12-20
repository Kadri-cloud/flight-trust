"""Tests for the data check of scripts/runpod_setup.sh, written before it (skipped where there is no bash)."""
import pathlib
import shutil
import subprocess

import pytest

BASH = shutil.which("bash")
REPO = pathlib.Path(__file__).parents[1]
DATA = REPO / "data" / "flights.pt"
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash here")


def check(path):
    return subprocess.run([BASH, (REPO / "scripts" / "runpod_setup.sh").as_posix(), "--check-data", path.as_posix()],
                          capture_output=True, text=True)


def test_data_check_stops_on_a_missing_or_a_different_file(tmp_path):
    r = check(tmp_path / "flights.pt")
    assert r.returncode != 0 and "missing" in r.stdout
    (tmp_path / "flights.pt").write_bytes(b"not the flights")
    r = check(tmp_path / "flights.pt")
    assert r.returncode != 0 and "does not match" in r.stdout


@pytest.mark.skipif(not DATA.exists(), reason="data/flights.pt is not here")
def test_data_check_passes_the_laptop_file():
    r = check(DATA)
    assert r.returncode == 0 and "553b1adb265d0141" in r.stdout
