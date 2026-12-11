"""Tests for `python -m routellm.admin`: service key lifecycle and spend/budget reports."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from routellm import admin
from routellm.quota_store import QuotaStore
from routellm.service_keys import ServiceKeyStore
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: str | list[str], capsys) -> tuple[int, str, str]:
    argv = shlex.split(cmd) if isinstance(cmd, str) else cmd
    rc = admin.main(argv)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _run_json(cmd: str | list[str], capsys) -> Any:
    rc, out, err = _run(cmd, capsys)
    assert rc == 0, err
    assert err == ""
    return json.loads(out)


def _seed_quota_db(path: Path) -> None:
    store = QuotaStore(path)
    try:
        store.charge("alice", "2026-05", 1000, 500, 12.5)
        store.charge("alice", "2026-05", 200, 100, None)
        store.charge("bob", "2026-05", 4000, 2000, 25.0)
        store.charge("svc-daily", "2026-05-15", 300, 100, 2.0)

        store.charge_group("eng", "2026-05", 5000, 2500, 30.0)
        store.charge_group("sales", "2026-05", 1000, 500, 45.0)
        store.charge_group("engineering", "2026-05", 500, 200, 5.0)

        for entry in (
            dict(
                principal="alice",
                groups=("eng", "sales"),
                provider="openai",
                credential="openai/prod",
                endpoint="gpt4",
                tokens_in=1000,
                tokens_out=500,
                cost_usd=12.5,
            ),
            dict(
                principal="alice",
                groups=("eng",),
                provider="anthropic",
                credential="anthropic/main",
                endpoint="claude",
                tokens_in=200,
                tokens_out=100,
                cost_usd=None,
            ),
            dict(
                principal="bob",
                groups=("engineering",),
                provider="openai",
                credential="openai/dev",
                endpoint="gpt4",
                tokens_in=4000,
                tokens_out=2000,
                cost_usd=25.0,
            ),
        ):
            store.record_spend(period="2026-05", kind="user", **entry)
    finally:
        store.close()


def _write_config(
    tmp_path: Path, keys_rel: str, quota_rel: str, *, include_policy: bool = False
) -> Path:
    policy_line = ""
    if include_policy:
        (tmp_path / "policy.yaml").write_text(
            "classes:\n  public:\n    treatment: raw\n    reach: [local, cloud]\n"
            "    tiers: [default]\nprincipals:\n"
            "  bob:\n    classes: [public]\n    limits: {budget_usd: 100, budget_period: month}\n"
            "  legacy-zero:\n    classes: [public]\n"
            "    limits: {budget_usd: 20, budget_period: month}\n",
            encoding="utf-8",
        )
        policy_line = "policy: policy.yaml\n"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"{policy_line}auth:\n  service_keys_db: {keys_rel}\nquota:\n  path: {quota_rel}\n"
        "access:\n  groups:\n"
        "    eng:\n"
        "      budget: {usd: 100, requests: 50, tokens: 20000, period: month, final: true}\n"
        "    sales:\n      final: [budget]\n      budget: {usd: 50, period: month}\n"
        "    unused-pool:\n      budget: {usd: 75, period: month, final: false}\n"
        "  users:\n"
        "    alice:\n      budget: {usd: 50, requests: 10, tokens: 10000, period: month}\n"
        "    zero-user:\n      budget: {usd: 40, period: month}\n"
        "  services:\n"
        "    svc-daily:\n      budget: {usd: 10, requests: 5, period: day}\n",
        encoding="utf-8",
    )
    return cfg_path


# --- Service key lifecycle ---------------------------------------------------


def test_keys_issue_creates_private_db_and_outputs_token_once(tmp_path, capsys):
    db = tmp_path / "sec" / "keys.db"
    payload = _run_json(
        f"keys issue billing-bot --allowed-class public --allowed-class internal "
        f"--profile batch --expires-in 24h --keys-db {shlex.quote(str(db))} --format json",
        capsys,
    )
    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    assert stat.S_IMODE(db.parent.stat().st_mode) == 0o700

    assert payload["service"] == "billing-bot"
    assert payload["profile"] == "batch"
    assert payload["allowed_classes"] == ["public", "internal"]
    assert payload["status"] == "active"
    assert payload["key_id"].startswith("sk_")
    assert payload["token"].startswith("rk-svc-")
    assert payload["created_at"].endswith("Z") and payload["expires_at"].endswith("Z")
    assert "key_sha256" not in payload

    store = ServiceKeyStore(db)
    try:
        principal = store.resolve(payload["token"])
        assert principal is not None and principal.principal == "billing-bot"
        assert principal.allowed_classes == ("public", "internal")
    finally:
        store.close()


def test_keys_issue_table_format_and_duration_validation(tmp_path, capsys):
    db = tmp_path / "keys.db"
    qdb = shlex.quote(str(db))
    rc, out, err = _run(f"--keys-db {qdb} keys issue ocr --expires-in 30d", capsys)
    assert rc == 0, err
    assert "rk-svc-" in out and "ocr" in out
    assert "not be shown again" in out.lower()
    assert "key_sha256" not in out

    for bad in ("0s", "-5m", "12x", "abc", "1.5h"):
        rc, _, err = _run(f"keys issue ocr --expires-in={bad} --keys-db {qdb}", capsys)
        assert rc == 1 and err.strip()


def test_keys_rotate_immediate_and_with_grace(tmp_path, capsys):
    db = tmp_path / "keys.db"
    qdb = shlex.quote(str(db))
    issued = _run_json(f"keys issue worker --keys-db {qdb} --format json", capsys)

    rotated = _run_json(f"keys rotate worker --grace 5m --keys-db {qdb} --format json", capsys)
    assert rotated["rotated_from"] == issued["key_id"]
    assert rotated["token"] != issued["token"] and "key_sha256" not in rotated

    store = ServiceKeyStore(db)
    try:
        assert store.resolve(issued["token"]) is not None
        assert store.resolve(rotated["token"]) is not None
    finally:
        store.close()

    rotated2 = _run_json(f"keys rotate {rotated['key_id']} --keys-db {qdb} --format json", capsys)
    assert rotated2["rotated_from"] == rotated["key_id"]

    store = ServiceKeyStore(db)
    try:
        assert store.resolve(rotated["token"]) is None
        assert store.resolve(rotated2["token"]) is not None
    finally:
        store.close()

    rc, out, err = _run(f"keys rotate {rotated2['key_id']} --grace 300 --keys-db {qdb}", capsys)
    assert rc == 0, err
    assert "rk-svc-" in out and rotated2["key_id"] in out

    for bad_cmd in (
        f"keys rotate worker --grace=-1 --keys-db {qdb}",
        f"keys rotate no-such-svc --keys-db {qdb}",
    ):
        rc, _, err = _run(bad_cmd, capsys)
        assert rc == 1 and err.strip()


def test_keys_revoke_list_and_config_resolution_never_leak_hashes(tmp_path, capsys):
    cfg = _write_config(tmp_path, "sub/keys.db", "quota.db")
    qcfg = shlex.quote(str(cfg))
    k1 = _run_json(f"--config {qcfg} --no-user-config --format json keys issue svc-a", capsys)
    assert (tmp_path / "sub" / "keys.db").exists()
    k2 = _run_json(f"keys issue svc-b --config {qcfg} --no-user-config --format json", capsys)

    d1 = hashlib.sha256(k1["token"].encode()).hexdigest()
    d2 = hashlib.sha256(k2["token"].encode()).hexdigest()

    rev = _run_json(
        f"keys revoke {k1['key_id']} --config {qcfg} --no-user-config --format json", capsys
    )
    assert rev == {"target": k1["key_id"], "revoked": 1}

    rc, _, err = _run(f"keys revoke {k1['key_id']} --config {qcfg} --no-user-config", capsys)
    assert rc == 1 and err.strip()

    rc, out, err = _run(f"--format json keys list --config {qcfg} --no-user-config", capsys)
    assert rc == 0, err
    assert [r["key_id"] for r in json.loads(out)] == [k2["key_id"]]
    for forbidden in ("key_sha256", k1["token"], k2["token"], d1, d2):
        assert forbidden not in out

    all_rows = _run_json(
        f"keys list --include-revoked --config {qcfg} --no-user-config --format json", capsys
    )
    assert len(all_rows) == 2

    rc, out, err = _run(
        f"keys list --service svc-a --include-revoked --config {qcfg} --no-user-config", capsys
    )
    assert rc == 0, err
    assert k1["key_id"] in out and k2["key_id"] not in out
    assert d1 not in out and k1["token"] not in out


def test_missing_dbs_and_bad_config_fail_without_creating_files(tmp_path, capsys):
    missing_keys = tmp_path / "nope-keys.db"
    missing_quota = tmp_path / "nope-quota.db"
    qk, qq = shlex.quote(str(missing_keys)), shlex.quote(str(missing_quota))
    qbad = shlex.quote(str(tmp_path / "missing.yaml"))
    for cmd in (
        f"keys list --keys-db {qk}",
        f"keys revoke svc --keys-db {qk}",
        f"keys rotate svc --keys-db {qk}",
        f"report --quota-db {qq} --no-user-config",
        f"--config {qbad} keys list",
    ):
        rc, _, err = _run(cmd, capsys)
        assert rc == 1 and err.strip()
    assert not missing_keys.exists() and not missing_quota.exists()


# --- Spend and budget reports ------------------------------------------------


def test_report_by_user_attaches_access_and_policy_budgets(tmp_path, capsys, monkeypatch):
    _seed_quota_db(tmp_path / "quota.db")
    sys_cfg = _write_config(tmp_path, "keys.db", "quota.db", include_policy=True)
    monkeypatch.setenv("ROUTELLM_SYSTEM_CONFIG", str(sys_cfg))

    data = _run_json("--no-user-config --format json report --period 2026-05", capsys)
    assert data["period"] == "2026-05" and data["by"] == "user"
    assert [r["principal"] for r in data["rows"]] == ["bob", "alice", "legacy-zero", "zero-user"]
    by_name = {row["principal"]: row for row in data["rows"]}

    alice = by_name["alice"]
    assert (alice["requests"], alice["tokens_in"], alice["tokens_out"], alice["unpriced"]) == (
        2,
        1200,
        600,
        1,
    )
    assert alice["cost_usd"] == pytest.approx(12.5)
    assert alice["budget_usd"] == pytest.approx(50.0)
    assert alice["remaining_usd"] == pytest.approx(37.5)
    assert alice["pct_usd"] == pytest.approx(25.0)
    assert (alice["budget_requests"], alice["remaining_requests"], alice["pct_requests"]) == (
        10,
        8,
        20.0,
    )
    assert (alice["budget_tokens"], alice["remaining_tokens"], alice["pct_tokens"]) == (
        10000,
        8200,
        18.0,
    )

    assert by_name["bob"]["budget_usd"] == pytest.approx(100.0)
    assert by_name["bob"]["remaining_usd"] == pytest.approx(75.0)
    assert by_name["zero-user"]["requests"] == 0
    assert by_name["zero-user"]["budget_usd"] == pytest.approx(40.0)
    assert by_name["legacy-zero"]["budget_usd"] == pytest.approx(20.0)

    rc, out, err = _run("report --no-user-config --period 2026-05 --principal alice", capsys)
    assert rc == 0, err
    assert "alice" in out and "bob" not in out and "25.0%" in out

    day_rows = _run_json("report --no-user-config --period 2026-05-15 --format json", capsys)[
        "rows"
    ]
    assert [r["principal"] for r in day_rows] == ["svc-daily"]
    assert day_rows[0]["budget_usd"] == pytest.approx(10.0)
    assert day_rows[0]["budget_requests"] == 5


def test_report_by_group_shows_final_flag_and_utilization(tmp_path, capsys):
    _seed_quota_db(tmp_path / "quota.db")
    qcfg = shlex.quote(str(_write_config(tmp_path, "keys.db", "quota.db")))

    rows = _run_json(
        f"report --by group --period 2026-05 --config {qcfg} --no-user-config --format json",
        capsys,
    )["rows"]
    assert [r["group"] for r in rows] == ["sales", "eng", "engineering", "unused-pool"]
    by_group = {r["group"]: r for r in rows}

    assert by_group["eng"]["final"] is True
    assert by_group["eng"]["remaining_usd"] == pytest.approx(70.0)
    assert by_group["eng"]["pct_usd"] == pytest.approx(30.0)
    assert by_group["eng"]["pct_tokens"] == pytest.approx(37.5)
    assert by_group["sales"]["final"] is True
    assert by_group["sales"]["pct_usd"] == pytest.approx(90.0)
    assert by_group["unused-pool"]["final"] is False and by_group["unused-pool"]["requests"] == 0
    assert by_group["engineering"]["budget_usd"] is None
    assert by_group["engineering"]["final"] is False

    rc, out, err = _run(
        f"report --by group --group eng --period 2026-05 --config {qcfg} --no-user-config", capsys
    )
    assert rc == 0, err
    assert "eng" in out and "sales" not in out and "yes" in out.lower()


def test_report_by_provider_and_credential_with_group_csv_filter(tmp_path, capsys):
    quota_db = tmp_path / "quota.db"
    _seed_quota_db(quota_db)
    qq = shlex.quote(str(quota_db))

    prows = {
        r["provider"]: r
        for r in _run_json(
            f"report --by provider --period 2026-05 --quota-db {qq} --no-user-config --format json",
            capsys,
        )["rows"]
    }
    assert prows["openai"]["requests"] == 2 and prows["openai"]["cost_usd"] == pytest.approx(37.5)
    assert prows["anthropic"]["unpriced"] == 1

    # Exact group CSV match: "eng" must NOT match "engineering"
    eng_prows = {
        r["provider"]: r
        for r in _run_json(
            f"report --by provider --period 2026-05 --group eng "
            f"--quota-db {qq} --no-user-config --format json",
            capsys,
        )["rows"]
    }
    assert eng_prows["openai"]["requests"] == 1
    assert eng_prows["openai"]["cost_usd"] == pytest.approx(12.5)
    assert eng_prows["anthropic"]["requests"] == 1

    crows = _run_json(
        f"report --by credential --period 2026-05 --principal bob "
        f"--quota-db {qq} --no-user-config --format json",
        capsys,
    )["rows"]
    assert len(crows) == 1 and crows[0]["credential"] == "openai/dev"

    rc, out, err = _run(
        f"report --by credential --period 2026-05 --quota-db {qq} --no-user-config", capsys
    )
    assert rc == 0, err
    assert "CREDENTIAL" in out and "openai/prod" in out and "openai/dev" in out

    default_rep = _run_json(
        f"report --by credential --quota-db {qq} --no-user-config --format json", capsys
    )
    assert default_rep["period"] == datetime.now(UTC).strftime("%Y-%m")

    rc, _, err = _run(f"report --period 2026-13 --quota-db {qq} --no-user-config", capsys)
    assert rc == 1 and err.strip()


def test_subprocess_entrypoint_keys_and_report(tmp_path):
    keys_db = tmp_path / "keys.db"
    quota_db = tmp_path / "quota.db"
    _seed_quota_db(quota_db)
    env = {**os.environ, "ROUTELLM_NO_USER_CONFIG": "1"}

    issue = subprocess.run(
        [
            sys.executable,
            "-m",
            "routellm.admin",
            *shlex.split(f"keys issue cli-svc --keys-db {shlex.quote(str(keys_db))} --format json"),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT,
        check=False,
    )
    assert issue.returncode == 0, issue.stderr
    assert json.loads(issue.stdout)["service"] == "cli-svc"

    rep = subprocess.run(
        [
            sys.executable,
            "-m",
            "routellm.admin",
            *shlex.split(
                f"--format json report --by credential --period 2026-05 "
                f"--quota-db {shlex.quote(str(quota_db))}"
            ),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT,
        check=False,
    )
    assert rep.returncode == 0, rep.stderr
    assert [r["credential"] for r in json.loads(rep.stdout)["rows"]] == [
        "openai/dev",
        "openai/prod",
        "anthropic/main",
    ]
