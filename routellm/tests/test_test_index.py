"""`TEST_INDEX.md` has exactly one row per test file under `routellm/tests`.

A row names its file by the path relative to this directory, in the
first column. A new test file without a row, a row for a file that is
gone, and a file listed twice all fail here, so the index cannot drift.
"""

import re
from pathlib import Path

HERE = Path(__file__).parent


def _rows() -> list[str]:
    text = (HERE / "TEST_INDEX.md").read_text()
    return re.findall(r"^\| `([^`]+)` \|", text, re.MULTILINE)


def _files() -> set[str]:
    return {p.relative_to(HERE).as_posix() for p in HERE.rglob("test_*.py")}


def test_every_test_file_has_a_row():
    missing = sorted(_files() - set(_rows()))
    assert not missing, f"add a TEST_INDEX.md row for: {', '.join(missing)}"


def test_every_row_names_an_existing_test_file():
    stale = sorted(set(_rows()) - _files())
    assert not stale, f"TEST_INDEX.md lists files that do not exist: {', '.join(stale)}"


def test_no_test_file_has_two_rows():
    rows = _rows()
    twice = sorted({r for r in rows if rows.count(r) > 1})
    assert not twice, f"TEST_INDEX.md lists more than once: {', '.join(twice)}"
