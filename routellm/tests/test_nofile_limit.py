"""The soft open-file limit the test session asks for.

Multi-file runs of the server tests open many sockets and spawn servers
that inherit the limit; at 256 they fail with spurious connection errors.
"""

from routellm.tests.conftest import NOFILE_CAP, nofile_soft_target

INFINITY = 2**63 - 1


def test_raises_soft_to_cap_under_unlimited_hard():
    assert nofile_soft_target(256, INFINITY, INFINITY) == NOFILE_CAP


def test_raises_soft_to_hard_when_hard_is_below_cap():
    assert nofile_soft_target(256, 1024, INFINITY) == 1024


def test_never_exceeds_cap():
    assert nofile_soft_target(256, 1_000_000, INFINITY) == NOFILE_CAP


def test_linux_style_infinity_counts_as_unlimited():
    assert nofile_soft_target(1024, -1, -1) == NOFILE_CAP


def test_leaves_a_soft_limit_already_at_or_above_target():
    assert nofile_soft_target(NOFILE_CAP, INFINITY, INFINITY) is None
    assert nofile_soft_target(65536, INFINITY, INFINITY) is None
    assert nofile_soft_target(1024, 1024, INFINITY) is None


def test_leaves_an_unlimited_soft_limit():
    assert nofile_soft_target(INFINITY, INFINITY, INFINITY) is None
    assert nofile_soft_target(-1, -1, -1) is None


def test_cap_is_sane():
    assert 1024 <= NOFILE_CAP <= 65536
