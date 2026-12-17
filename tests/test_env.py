import sys


def test_python_is_311():
    assert sys.version_info[:2] == (3, 11), sys.version


def test_libraries_import():
    import matplotlib, numpy, pandas, pytest, scipy, torch  # noqa: F401, E401
