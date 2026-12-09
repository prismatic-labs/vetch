"""scripts/preflight.py runs CI's own jobs, from ci.yml, in an environment like CI's."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # the dev extra, which CI's test job installs

from tests.minimal_env import minimal_env

ROOT = Path(__file__).resolve().parent.parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("preflight", ROOT / "scripts" / "preflight.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["preflight"] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


preflight = load()


# --- reading the workflow ---------------------------------------------------------------


def test_expand_fills_in_matrix_values_only() -> None:
    assert preflight.expand("ai@^${{ matrix.ai }}", {"ai": "7"}) == "ai@^7"
    with pytest.raises(preflight.Unsupported, match="github.ref"):
        preflight.expand("${{ github.ref }}", {})
    with pytest.raises(preflight.Unsupported):
        preflight.expand("${{ matrix.missing }}", {"ai": "7"})


@pytest.mark.parametrize(
    "condition,holds",
    [("matrix.ai != '6'", False), ("matrix.ai == '6'", True), ("${{ matrix.ai == '7' }}", False)],
)
def test_step_conditions_on_matrix_values(condition: str, holds: bool) -> None:
    assert preflight.condition_holds(condition, {"ai": "6"}) is holds


def test_other_step_conditions_are_refused() -> None:
    with pytest.raises(preflight.Unsupported):
        preflight.condition_holds("steps.check.outputs.publish == 'true'", {})


def test_matrix_combinations() -> None:
    assert preflight.matrix_combinations(None) == [{}]
    assert preflight.matrix_combinations({"matrix": {"a": [1, 2], "b": ["x"]}}) == [
        {"a": "1", "b": "x"},
        {"a": "2", "b": "x"},
    ]
    with pytest.raises(preflight.Unsupported):
        preflight.matrix_combinations({"matrix": {"a": [1], "include": [{"a": 2}]}})


def workflow() -> Any:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


def test_the_plan_runs_every_job_a_push_to_main_runs() -> None:
    jobs, tag_only = preflight.plan(workflow())
    names = [j.name for j in jobs]
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f"test ({version})" in names
    assert {"lint", "calculator", "security", "package", "ai-sdk (6)", "ai-sdk (7)"} <= set(names)
    assert len([n for n in names if n.startswith("provider-sdks (")]) == 3
    assert tag_only == ["release", "npm-release", "github-release"]


def test_the_plan_matches_each_job_to_its_matrix() -> None:
    jobs = {j.name: j for j in preflight.plan(workflow())[0]}
    assert jobs["test (3.10)"].python == "3.10"
    assert all(j.python for j in jobs.values()), "every job gets a Python, as on the runner"
    assert jobs["ai-sdk (6)"].node == "22"
    steps6 = [s.name for s in jobs["ai-sdk (6)"].steps]
    steps7 = {s.name: s for s in jobs["ai-sdk (7)"].steps}
    assert "Use AI SDK 6" not in steps6
    assert 'ai@^7"' in steps7["Use AI SDK 7"].run
    tests = {s.name: s for s in jobs["test (3.12)"].steps}
    assert tests["Run tests with coverage"].env == {"VETCH_TEST_REQUIRE_TIKTOKEN": "1"}
    for job in jobs.values():
        for step in job.steps:
            assert "${{" not in step.run + step.name + "".join(step.env.values())


@pytest.mark.parametrize(
    "change",
    [
        lambda w: w["jobs"]["lint"]["steps"].append({"uses": "some/action@v1"}),
        lambda w: w["jobs"]["lint"]["steps"].append({"run": "x", "shell": "pwsh"}),
        lambda w: w["jobs"]["lint"].update({"if": "github.actor == 'me'"}),
        lambda w: w["jobs"]["lint"].update({"container": "ubuntu"}),
        lambda w: w.update({"env": {"X": "1"}}),
    ],
)
def test_what_the_script_cannot_reproduce_is_refused(change: Any) -> None:
    w = workflow()
    change(w)
    with pytest.raises(preflight.Unsupported):
        preflight.plan(w)


# --- running a job ----------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()

    def git(*args: str) -> None:
        home = path / "home"
        home.mkdir(exist_ok=True)
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.org",
             "-c", "commit.gpgsign=false", "-C", str(path), *args],
            check=True, capture_output=True, env=minimal_env(home),
        )

    git("init", "--quiet")
    (path / "committed.txt").write_text("x")
    (path / "sub").mkdir()
    (path / "sub" / "here.txt").write_text("x")
    git("add", ".")
    git("commit", "--quiet", "-m", "one")
    (path / "untracked.txt").write_text("x")
    (path / "committed.txt").write_text("changed but not committed")
    return path


def tools() -> dict[str, str]:
    found = {t: shutil.which(t) for t in ("bash", "git")}
    assert all(found.values())
    return {t: p for t, p in found.items() if p}


def run(repo: Path, tmp_path: Path, *steps: Any, timeout: float = 60) -> Any:
    job = preflight.Job("probe", None, None, tuple(steps))
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    return preflight.run_job(job, "HEAD", logs, tools(), root=repo, step_timeout=timeout)


def test_a_job_sees_the_commit_in_a_clean_environment(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
    monkeypatch.setenv("VETCH_REGION", "DE")
    look = preflight.Step("look", "\n".join([
        'test "$CI" = true',
        'test "$GITHUB_ACTIONS" = true',
        'test "$PYTEST_XDIST_AUTO_NUM_WORKERS" = 1',
        'test -z "${OPENAI_API_KEY:-}${VETCH_REGION:-}"',
        'test -z "$(ls -A "$HOME")"',
        'test -z "$(ls -A "$TMPDIR")"',
        'test "$(cat committed.txt)" = x',
        "test ! -e untracked.txt",
        'test "$STEP_VAR" = 1',
    ]), env={"STEP_VAR": "1"})
    inside = preflight.Step("inside", "test -f here.txt", working_directory="sub")
    outcome = run(repo, tmp_path, look, inside)
    assert outcome.passed, outcome.log.read_text()


def test_a_failing_step_names_itself_and_stops_the_job(repo: Path, tmp_path: Path) -> None:
    outcome = run(
        repo, tmp_path,
        preflight.Step("fine", "true"),
        preflight.Step("boom", "echo broke; false; echo not reached"),
        preflight.Step("later", "touch should-not-run"),
    )
    assert (outcome.passed, outcome.failed_step) == (False, "boom")
    log = outcome.log.read_text()
    assert "broke" in log and "not reached" not in log and "=== later" not in log


def test_a_pipe_fails_like_it_does_on_github(repo: Path, tmp_path: Path) -> None:
    assert not run(repo, tmp_path, preflight.Step("pipe", "false | true")).passed


def test_a_step_that_hangs_is_stopped(repo: Path, tmp_path: Path) -> None:
    outcome = run(repo, tmp_path, preflight.Step("hang", "sleep 30"), timeout=0.5)
    assert (outcome.passed, outcome.failed_step) == (False, "hang")
    assert outcome.seconds < 10
    assert "timed out" in outcome.log.read_text()
