"""The random router scores quietly.

Scoring runs once per request, so anything it writes to stdout lands in
the server's output on every call. The score goes to DEBUG logging only.

The root conftest stubs `routellm.routers.routers` in this process, so
the real module is exercised in a child interpreter.
"""

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_SCORE_QUIETLY = """
from routellm.routers.routers import RandomRouter

router = RandomRouter()
scores = [router.calculate_strong_win_rate("hello") for _ in range(3)]
assert all(0.0 <= s <= 1.0 for s in scores), scores
"""

_SCORE_WITH_DEBUG_LOGGING = """
import io, json, logging
from routellm.routers.routers import RandomRouter

buf = io.StringIO()
handler = logging.StreamHandler(buf)
handler.setFormatter(logging.Formatter("%(name)s %(levelname)s %(message)s"))
logger = logging.getLogger("routellm.routers.routers")
logger.addHandler(handler)
logger.setLevel(logging.DEBUG)
score = RandomRouter().calculate_strong_win_rate("hello")
print(json.dumps({"score": score, "log": buf.getvalue()}))
"""


def _run(tmp_path, body):
    return subprocess.run(
        [sys.executable, "-c", body],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )


def test_scoring_writes_nothing_to_stdout_or_stderr(tmp_path):
    result = _run(tmp_path, _SCORE_QUIETLY)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def test_score_is_logged_at_debug(tmp_path):
    result = _run(tmp_path, _SCORE_WITH_DEBUG_LOGGING)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    lines = out["log"].splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith("routellm.routers.routers DEBUG ")
    assert str(out["score"]) in lines[0]
