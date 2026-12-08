#!/usr/bin/env python3
"""Run CI's jobs on your own computer, the way CI runs them, before a release.

Most red release runs came from something only one side had. CI starts from a
clean machine, and the local checks ran on a warm one: a tokenizer vocabulary
already downloaded, packages installed by hand, no `CI=true`, one Python
version. This script reads the workflow of the commit under test
(.github/workflows/ci.yml) and runs the `run:` steps of every job that a push
to main runs, each job in:

- a fresh clone of that commit, so uncommitted and untracked files are absent;
- a fresh virtual environment for the job's Python version (uv provides it),
  or Python 3.12, the runner's own, for a job that sets up none;
- an environment that keeps nothing from this one: an empty HOME and TMPDIR
  (no downloaded vocabularies, no ~/.vetch, no API keys), CI=true and
  GITHUB_ACTIONS=true, plus the step's own `env:`.

Only the pip and npm download caches are shared with your computer. They change
how fast a job installs, never what it installs. CI's operating system (Ubuntu)
and Node version are not reproduced; the run on main before tagging covers them.

    .venv/bin/python scripts/preflight.py                  # every job, on HEAD
    .venv/bin/python scripts/preflight.py --jobs lint "test (3.10)"
    .venv/bin/python scripts/preflight.py --rev v0.13.0    # any commit
    .venv/bin/python scripts/preflight.py --list           # name the jobs, run none

Exit status: 0 when every job passes, 1 when one fails, and 2 when the workflow
uses something this script cannot reproduce. Teach it rather than skip it.
"""

from __future__ import annotations

import argparse
import itertools
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ".github/workflows/ci.yml"
RUNNER_PYTHON = "3.12"  # ubuntu-24.04's own Python, for jobs that set up none
STEP_TIMEOUT_S = 20 * 60
TOOLS = ("bash", "git", "node", "npm", "npx")
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
CONDITION = re.compile(r"matrix\.([\w-]+)\s*(==|!=)\s*'([^']*)'")
# Actions with nothing to check locally, and why.
NO_LOCAL_STAND_IN = {
    "actions/checkout": "each job starts in a fresh clone",
    "codecov/codecov-action": "it only uploads coverage",
}
JOB_KEYS = {"runs-on", "strategy", "steps", "if", "needs", "environment", "permissions", "outputs"}
STEP_KEYS = {"name", "id", "uses", "with", "run", "env", "working-directory", "if"}

_live: set[subprocess.Popen[bytes]] = set()
_live_lock = threading.Lock()


class Unsupported(Exception):
    """The workflow uses something this script cannot reproduce."""


@dataclass(frozen=True)
class Step:
    name: str
    run: str
    env: Mapping[str, str] = field(default_factory=dict)
    working_directory: str | None = None


@dataclass(frozen=True)
class Job:
    name: str  # as CI shows it, e.g. "test (3.12)"
    python: str | None
    node: str | None
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class Outcome:
    job: str
    passed: bool
    failed_step: str | None
    seconds: float
    log: Path


# --- reading the workflow -------------------------------------------------------------


def expand(text: str, matrix: Mapping[str, str]) -> str:
    """Fill in ${{ matrix.* }}; anything else needs GitHub."""

    def value(match: re.Match[str]) -> str:
        expression = match.group(1)
        key = expression.removeprefix("matrix.")
        if expression.startswith("matrix.") and key in matrix:
            return matrix[key]
        raise Unsupported(f"cannot evaluate ${{{{ {expression} }}}} outside GitHub")

    return EXPRESSION.sub(value, text)


def condition_holds(condition: str, matrix: Mapping[str, str]) -> bool:
    """Evaluate a step's `if:`; only comparisons of a matrix value are supported."""
    bare = EXPRESSION.sub(lambda m: m.group(1), condition).strip()
    match = CONDITION.fullmatch(bare)
    if not match or match.group(1) not in matrix:
        raise Unsupported(f"cannot evaluate `if: {condition}` outside GitHub")
    key, operator, value = match.groups()
    return (matrix[key] == value) == (operator == "==")


def matrix_combinations(strategy: Mapping[str, Any] | None) -> list[dict[str, str]]:
    matrix = dict((strategy or {}).get("matrix") or {})
    if not matrix:
        return [{}]
    if {"include", "exclude"} & set(matrix):
        raise Unsupported("matrix include and exclude are not supported")
    keys = list(matrix)
    return [
        dict(zip(keys, map(str, values), strict=True))
        for values in itertools.product(*(matrix[k] for k in keys))
    ]


def plan(workflow: Mapping[str, Any]) -> tuple[list[Job], list[str]]:
    """The jobs a push to main runs, and the tag-only jobs it leaves out."""
    if {"env", "defaults"} & set(workflow):
        raise Unsupported("workflow-level env and defaults are not supported")
    jobs: list[Job] = []
    tag_only: list[str] = []
    for job_id, spec in workflow["jobs"].items():
        if "if" in spec:
            if "refs/tags/" not in str(spec["if"]):
                raise Unsupported(f"job {job_id}: cannot evaluate `if: {spec['if']}`")
            tag_only.append(job_id)
            continue
        if set(spec) - JOB_KEYS or "needs" in spec:
            raise Unsupported(f"job {job_id}: unsupported keys {sorted(set(spec) - JOB_KEYS)}")
        for matrix in matrix_combinations(spec.get("strategy")):
            jobs.append(_job(job_id, spec["steps"], matrix))
    return jobs, tag_only


def _job(job_id: str, raw_steps: list[dict[str, Any]], matrix: dict[str, str]) -> Job:
    name = f"{job_id} ({', '.join(matrix.values())})" if matrix else job_id
    python: str | None = None
    node: str | None = None
    steps: list[Step] = []
    for raw in raw_steps:
        if set(raw) - STEP_KEYS:
            raise Unsupported(f"{name}: unsupported step keys {sorted(set(raw) - STEP_KEYS)}")
        if "if" in raw and not condition_holds(str(raw["if"]), matrix):
            continue
        given = {k: expand(str(v), matrix) for k, v in (raw.get("with") or {}).items()}
        if "uses" in raw:
            action = str(raw["uses"]).split("@")[0]
            if action == "actions/setup-python":
                python = given["python-version"]
            elif action == "actions/setup-node":
                node = given["node-version"]
            elif action not in NO_LOCAL_STAND_IN:
                raise Unsupported(f"{name}: no local stand-in for {action}")
            continue
        run = expand(str(raw["run"]), matrix)
        steps.append(
            Step(
                name=expand(str(raw.get("name") or run.splitlines()[0]), matrix),
                run=run,
                env={k: expand(str(v), matrix) for k, v in (raw.get("env") or {}).items()},
                working_directory=raw.get("working-directory"),
            )
        )
    return Job(name, python or RUNNER_PYTHON, node, tuple(steps))


# --- running a job --------------------------------------------------------------------


def _pip_cache() -> str:
    if os.environ.get("PIP_CACHE_DIR"):
        return os.environ["PIP_CACHE_DIR"]
    if sys.platform == "darwin":
        return str(Path.home() / "Library" / "Caches" / "pip")
    return str(Path.home() / ".cache" / "pip")


def clean_env(home: Path, tmp: Path, bin_dir: Path, test_workers: int = 1) -> dict[str, str]:
    """A CI-like environment: nothing from this one except download caches.

    ``test_workers`` is what ``pytest -n auto`` means inside the job, so jobs
    that run at the same time share this machine's cores instead of each
    starting one test worker per core.
    """
    return {
        "PYTEST_XDIST_AUTO_NUM_WORKERS": str(test_workers),
        "PATH": os.pathsep.join([str(bin_dir), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]),
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "LANG": "en_US.UTF-8",
        "CI": "true",
        "GITHUB_ACTIONS": "true",
        "PIP_CACHE_DIR": _pip_cache(),
        "npm_config_cache": str(Path.home() / ".npm"),
    }


def _run(
    cmd: list[str],
    cwd: Path,
    env: Mapping[str, str],
    log: IO[str],
    timeout: float | None = None,
) -> int:
    log.flush()
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=dict(env), stdin=subprocess.DEVNULL, stdout=log,
        stderr=subprocess.STDOUT, start_new_session=True,
    )
    with _live_lock:
        _live.add(proc)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        log.write(f"\n=== timed out after {timeout:.0f} s\n")
        return 124
    finally:
        with _live_lock:
            _live.discard(proc)


def run_job(
    job: Job,
    rev: str,
    logs: Path,
    tools: Mapping[str, str],
    root: Path = ROOT,
    step_timeout: float = STEP_TIMEOUT_S,
    test_workers: int = 1,
) -> Outcome:
    started = time.monotonic()
    log_path = logs / (re.sub(r"[^\w.-]+", "_", job.name).strip("_") + ".log")
    with tempfile.TemporaryDirectory(prefix="vetch-preflight-") as scratch, log_path.open(
        "w"
    ) as log:
        base = Path(scratch)
        work, home, tmp, bin_dir = (base / d for d in ("work", "home", "tmp", "bin"))
        for d in (home, tmp, bin_dir):
            d.mkdir()
        for tool, path in tools.items():
            (bin_dir / tool).symlink_to(path)
        env = clean_env(home, tmp, bin_dir, test_workers)

        def outcome(failed_step: str | None) -> Outcome:
            return Outcome(
                job.name, failed_step is None, failed_step, time.monotonic() - started, log_path
            )

        setup = [
            ["git", "clone", "--quiet", "--no-checkout", str(root), str(work)],
            ["git", "-C", str(work), "checkout", "--quiet", "--detach", rev],
        ]
        if job.python:
            venv = base / "venv"
            setup.append(["uv", "venv", "--quiet", "--seed", "--python", job.python, str(venv)])
            env["PATH"] = os.pathsep.join([str(venv / "bin"), env["PATH"]])
            env["VIRTUAL_ENV"] = str(venv)
        log.write(f"=== set up: {job.name} on {rev}\n")
        for cmd in setup:
            if _run(cmd, root, os.environ, log) != 0:
                return outcome("set up")
        for step in job.steps:
            log.write(f"\n=== {step.name}\n")
            script = base / "step.sh"
            script.write_text(step.run)
            cwd = work / step.working_directory if step.working_directory else work
            command = [tools["bash"], "--noprofile", "--norc", "-eo", "pipefail", str(script)]
            if _run(command, cwd, {**env, **step.env}, log, step_timeout) != 0:
                return outcome(step.name)
        return outcome(None)


# --- the command ----------------------------------------------------------------------


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    )
    return result.stdout


def select(jobs: list[Job], wanted: list[str]) -> list[Job]:
    """Jobs by their CI name ("test (3.12)") or by id ("test", every variant)."""
    chosen = [j for j in jobs if j.name in wanted or j.name.split(" (")[0] in wanted]
    known = {j.name for j in jobs} | {j.name.split(" (")[0] for j in jobs}
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise SystemExit(f"no such job: {', '.join(unknown)}. See --list.")
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rev", default="HEAD", help="the commit to test (default HEAD)")
    parser.add_argument("--jobs", nargs="+", metavar="JOB", help="run only these jobs")
    parser.add_argument("--workers", type=int, default=4, help="jobs at a time (default 4)")
    parser.add_argument("--list", action="store_true", help="name the jobs and run none")
    args = parser.parse_args(argv)

    import yaml  # type: ignore[import-untyped]  # in the dev extra

    sha = _git("rev-parse", "--verify", f"{args.rev}^{{commit}}").strip()
    try:
        jobs, tag_only = plan(yaml.safe_load(_git("show", f"{sha}:{WORKFLOW}")))
    except Unsupported as exc:
        print(f"preflight cannot reproduce this workflow: {exc}", file=sys.stderr)
        return 2
    if args.jobs:
        jobs = select(jobs, args.jobs)
    if args.list:
        print("\n".join(j.name for j in jobs))
        print(f"(tag only, not run: {', '.join(tag_only)})")
        return 0

    found = {t: shutil.which(t) for t in (*TOOLS, "uv")}
    missing = [t for t, path in found.items() if path is None]
    if missing:
        print(f"preflight needs {', '.join(found)}; missing: {', '.join(missing)}")
        return 2
    tools = {t: path for t, path in found.items() if path and t != "uv"}
    local_node = subprocess.run(
        ["node", "--version"], capture_output=True, text=True
    ).stdout.strip().lstrip("v").split(".")[0]
    for node in sorted({j.node for j in jobs if j.node and j.node != local_node}):
        print(f"Note: CI uses Node {node}; this machine has Node {local_node}.")
    if args.rev == "HEAD" and _git("status", "--porcelain", "--untracked-files=no").strip():
        print("Note: uncommitted changes are not tested; only the commit is.")

    logs = Path(tempfile.mkdtemp(prefix=f"vetch-preflight-{sha[:7]}-logs-"))
    test_workers = max(1, (os.cpu_count() or 2) // args.workers)
    print(
        f"Running {len(jobs)} CI jobs on {sha[:7]}, {args.workers} at a time, "
        f"{test_workers} test workers each. Logs: {logs}"
    )
    outcomes: list[Outcome] = []
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [
                pool.submit(run_job, j, sha, logs, tools, test_workers=test_workers)
                for j in jobs
            ]
            for future in as_completed(futures):
                done = future.result()
                outcomes.append(done)
                where = "" if done.passed else f", at: {done.failed_step}"
                status = "pass" if done.passed else "FAIL"
                print(f"{status}  {done.job} ({done.seconds:.0f} s{where})", flush=True)
    except KeyboardInterrupt:
        with _live_lock:
            for proc in _live:
                os.killpg(proc.pid, signal.SIGKILL)
        raise

    failed = [o for o in outcomes if not o.passed]
    for o in failed:
        tail = o.log.read_text(errors="replace").splitlines()[-40:]
        print(f"\n--- {o.job}, at {o.failed_step}: the end of {o.log}\n" + "\n".join(tail))
    print(
        f"\n{len(outcomes) - len(failed)} of {len(outcomes)} jobs passed on {sha[:7]}. "
        f"Tag-only jobs not run: {', '.join(tag_only)}. Not reproduced here: CI's "
        "Ubuntu runner and Node version; the run on main before tagging covers them."
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
