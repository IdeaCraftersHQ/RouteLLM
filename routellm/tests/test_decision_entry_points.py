"""Entry-point plugins found through an installed distribution.

The fixture distribution under `fixtures/plugin_dist` is installed into
a temp directory by writing what an installer leaves on disk: the
package and a `.dist-info` with `METADATA`, `entry_points.txt`, `WHEEL`
and `RECORD`, the entry points read from the fixture's `pyproject.toml`.
No build backend is involved, so the tests run in any environment. A
subprocess with that directory on `sys.path` runs every scenario, so
`importlib.metadata` resolves the `routellm.decision_providers`,
`routellm.decision_recognizers` and `routellm.transforms` groups the way
a user's environment does.
"""

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

HERE = Path(__file__).parent
DIST = HERE / "fixtures" / "plugin_dist"
REPO = HERE.parent.parent


def _record_line(site: Path, path: Path) -> str:
    data = path.read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{path.relative_to(site).as_posix()},sha256={digest},{len(data)}"


def install(source: Path, site: Path) -> Path:
    """Lay `source` out in `site` as a wheel install would; return the dist-info."""
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    name, version = project["name"], project["version"]
    package = name.replace("-", "_")
    shutil.copytree(source / package, site / package)
    info = site / f"{package}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        f"Summary: {project.get('description', '')}\n"
    )
    (info / "WHEEL").write_text(
        "Wheel-Version: 1.0\nGenerator: routellm-tests\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    groups = project.get("entry-points", {})
    (info / "entry_points.txt").write_text(
        "".join(
            f"[{group}]\n" + "".join(f"{key} = {value}\n" for key, value in points.items()) + "\n"
            for group, points in groups.items()
        )
    )
    files = sorted(p for p in (site / package).rglob("*") if p.is_file())
    files += sorted(p for p in info.iterdir() if p.is_file())
    lines = [_record_line(site, p) for p in files]
    lines.append(f"{info.name}/RECORD,,")
    (info / "RECORD").write_text("\n".join(lines) + "\n")
    return info


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    site = tmp_path_factory.mktemp("site")
    install(DIST, site)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(site), str(REPO)])}
    run = subprocess.run(
        [sys.executable, str(HERE / "plugin_driver.py")],
        capture_output=True,
        text=True,
        env=env,
        cwd=site,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.splitlines()[-1])


def test_the_installed_layout_is_a_distribution(tmp_path):
    """`importlib.metadata` reads the written dist-info like an installed one."""
    import importlib.metadata as md

    install(DIST, tmp_path)
    (dist,) = md.distributions(path=[str(tmp_path)])
    assert (dist.metadata["Name"], dist.version) == ("rllm-test-plugin", "0.0.1")
    groups = {ep.group for ep in dist.entry_points}
    assert groups == {
        "routellm.decision_providers",
        "routellm.decision_recognizers",
        "routellm.transforms",
    }
    assert "rllm_test_plugin/provider.py" in {str(f) for f in dist.files}


# -- providers --------------------------------------------------------------


def test_config_naming_a_provider_plugin_loads_it(ran):
    assert ran["provider_ok"]["source"] == "model"
    assert ran["provider_ok"]["data_class"] == "private"


def test_a_provider_answer_outside_the_label_sets_is_refused(ran):
    bad = ran["provider_bad_labels"]
    assert (bad["source"], bad["error"]) == ("error", "invalid_answer")
    assert bad["data_class"] == "private"  # most restrictive, never the plugin's label
    assert "invalid_answer" in ran["provider_bad_labels_refuse"]


def test_unknown_provider_names_itself_and_the_group(ran):
    err = ran["provider_unknown"]
    assert err["type"] == "ValueError"
    assert "rllm_nope" in err["message"] and "routellm.decision_providers" in err["message"]


def test_a_provider_plugin_failing_to_load_is_named(ran):
    err = ran["provider_boom"]
    assert err["type"] == "ValueError"
    assert "rllm_boom" in err["message"]
    assert "simulated missing dependency" in err["message"]


# -- recognizers ------------------------------------------------------------


def test_a_recognizer_plugin_hit_sets_the_source(ran):
    hit = ran["recognizer_hit"]
    assert (hit["source"], hit["data_class"]) == ("recognizer", "private")
    assert hit["detail"] == {"recognizer": "wordy", "word": "swordfish"}


def test_a_recognizer_plugin_miss_falls_through_to_the_provider(ran):
    assert ran["recognizer_miss"]["source"] == "model"


def test_unknown_recognizer_type_names_itself_and_the_group(ran):
    err = ran["recognizer_unknown"]
    assert err["type"] == "ValueError"
    assert "rllm_nope" in err["message"] and "routellm.decision_recognizers" in err["message"]


def test_a_recognizer_plugin_failing_to_load_is_named(ran):
    err = ran["recognizer_boom"]
    assert err["type"] == "ValueError"
    assert "rllm_boom" in err["message"]
    assert "simulated missing dependency" in err["message"]


# -- transforms -------------------------------------------------------------


def test_config_naming_a_transform_plugin_loads_it_with_options(ran):
    assert ran["transform_ok"] == {"type": "TagTransform", "tag": "x"}


def test_unknown_transform_is_a_config_error(ran):
    err = ran["transform_unknown"]
    assert err["type"] == "ConfigError"
    assert "rllm_nope" in err["message"] and "routellm.transforms" in err["message"]


def test_a_transform_plugin_failing_to_load_is_named(ran):
    err = ran["transform_boom"]
    assert err["type"] == "ConfigError"
    assert "rllm_boom" in err["message"]
    assert "simulated missing dependency" in err["message"]
