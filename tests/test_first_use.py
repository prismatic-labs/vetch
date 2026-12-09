"""What a new user does first has to work, exactly as the docs say it.

The snippets come out of README.md and QUICKSTART.md and run unchanged in a fresh
process, with the real OpenAI SDK talking to a local server. A fresh process
matters: whether Vetch sees an SDK used to depend on the order of the imports.

Tests that need a provider SDK are skipped when it is not installed. CI sets
``VETCH_REQUIRE_PROVIDER_SDKS=1``, which turns a missing SDK into a failure.
"""

from __future__ import annotations

import http.server
import importlib
import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.minimal_env import minimal_env

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted([*ROOT.glob("README.md"), *ROOT.glob("QUICKSTART*.md"), *ROOT.glob("docs/*.md")])


def need(*sdks: str) -> None:
    for sdk in sdks:
        if os.environ.get("VETCH_REQUIRE_PROVIDER_SDKS") == "1":
            importlib.import_module(sdk)
        else:
            pytest.importorskip(sdk)


# --- a local provider and a fresh process --------------------------------------


class Provider:
    """Answers OpenAI chat completions and Anthropic messages on localhost."""

    def __init__(self) -> None:
        self.output_tokens = 50
        self.calls = 0
        provider = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                provider.calls += 1
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                answer = provider._answer(self.path, body["model"])
                data = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _answer(self, path: str, model: str) -> dict[str, Any]:
        out = self.output_tokens
        if path.endswith("/messages"):
            return {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": out},
            }
        message = {"role": "assistant", "content": "Hello"}
        return {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 100, "completion_tokens": out, "total_tokens": 100 + out},
        }

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class User:
    """Someone with an empty home folder who pastes code into a file and runs it."""

    def __init__(self, home: Path, provider: Provider) -> None:
        self.home = home
        self.provider = provider
        self.events_file = home / "events.jsonl"
        self.packages = home / "packages"

    def _run(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        # A user's program, not this CI job: in CI, Vetch prints a summary at exit,
        # which would mix with the output the tests read.
        env = minimal_env(
            self.home,
            VETCH_OUTPUT=str(self.events_file),
            PYTHONPATH=os.pathsep.join([str(self.packages), str(ROOT / "src")]),
            OPENAI_API_KEY="test",
            OPENAI_BASE_URL=f"{self.provider.url}/v1",
            ANTHROPIC_API_KEY="test",
            ANTHROPIC_BASE_URL=self.provider.url,
        )
        # The events file lives in the test's temp directory. Vetch writes a file
        # path only when it is under that directory, the working directory, or ~/.vetch.
        for key in ("TMPDIR", "TEMP", "TMP"):
            if value := os.environ.get(key):
                env[key] = value
        return subprocess.run(
            [sys.executable, *args], env=env, capture_output=True, text=True, timeout=60
        )

    def runs(self, code: str) -> subprocess.CompletedProcess[str]:
        done = self._run(["-c", code])
        assert done.returncode == 0, done.stderr
        return done

    def vetch(self, *args: str) -> str:
        return self._run(["-W", "ignore", "-m", "vetch.cli", *args]).stdout

    def installs(self, module: str, source: str) -> None:
        """Put a stand-in SDK on the path, for tests that need no real one."""
        path = self.packages.joinpath(*module.split(".")).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source))

    @property
    def events(self) -> list[dict[str, Any]]:
        if not self.events_file.exists():
            return []
        events = [json.loads(line) for line in self.events_file.read_text().splitlines()]
        return [e for e in events if e.get("event_type") != "session_complete"]


@pytest.fixture
def user(tmp_path: Path) -> Iterator[User]:
    provider = Provider()
    yield User(tmp_path, provider)
    provider.close()


def snippet(doc: str, containing: str) -> str:
    """The first Python block in ``doc`` that contains this text."""
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / doc).read_text(), re.DOTALL)
    return next(block for block in blocks if containing in block)


# --- the docs, as written -------------------------------------------------------


# The provider SDK each extra installs (pyproject.toml optional-dependencies).
_EXTRA_FOR_IMPORT = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google.genai": "genai",
    "vertexai": "vertexai",
    "ollama": "ollama",
}


def test_the_quickstart_installs_the_sdk_its_example_imports() -> None:
    """``pip install vetch`` alone has no provider SDK, so ``import openai`` failed."""
    text = (ROOT / "QUICKSTART.md").read_text()
    install = next(
        line
        for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL)
        for line in block.splitlines()
        if line.startswith("pip install")
    )
    example = snippet("QUICKSTART.md", "vetch.instrument(")
    imported = [sdk for sdk in _EXTRA_FOR_IMPORT if re.search(rf"^import {sdk}\b", example, re.M)]
    assert imported, "the first example imports a provider SDK"
    for sdk in imported:
        assert f"vetch[{_EXTRA_FOR_IMPORT[sdk]}]" in install, (sdk, install)


def test_quickstart_then_audit(user: User) -> None:
    need("openai")
    assert "No stored calls" in user.vetch("audit")
    user.runs(snippet("QUICKSTART.md", "vetch.instrument("))

    (event,) = user.events
    assert event["model"] == "gpt-4o"
    assert event["usage"]["text"]["input_tokens"] == 100
    assert event["tags"] == {"service": "chat-api"}
    assert "Requests: 1" in user.vetch("audit")
    assert "gpt-4o" in user.vetch("report")


def test_readme_instrument(user: User) -> None:
    need("openai")
    user.runs(snippet("README.md", "# Cost, energy, carbon, and advisory events"))
    assert [e["model"] for e in user.events] == ["gpt-4o"]


def test_readme_wrap_needs_no_instrument(user: User) -> None:
    need("openai")
    call = "client.chat.completions.create(model='gpt-4o', messages=[])\n"
    done = user.runs(
        "from openai import OpenAI\nclient = OpenAI()\n"
        + snippet("README.md", "from vetch import wrap")
        + call  # Outside the block: not recorded.
    )
    assert [e["model"] for e in user.events] == ["gpt-4o"]
    assert user.events[0]["tags"] == {"team": "ml", "env": "prod"}
    assert user.provider.calls == 2
    assert "Energy:" in done.stdout


def test_readme_headline_stops_a_stalled_agent(user: User) -> None:
    need("openai")
    user.provider.output_tokens = 2
    done = user.runs(
        """
def run_agent():
    from openai import OpenAI
    client = OpenAI()
    for _ in range(100):
        client.chat.completions.create(model="gpt-4o", messages=[])

import vetch
try:
"""
        + textwrap.indent(snippet("README.md", 'set_stall_action("kill")'), "    ")
        + "\nexcept vetch.StallDetected:\n    print('stopped')\n"
    )
    assert "stopped" in done.stdout
    assert user.provider.calls < 20


def test_readme_hourly_budget_adds_up_over_calls(user: User) -> None:
    done = user.runs(
        snippet("README.md", "vetch.set_budget(")
        + "\nfrom vetch.budget import check_budgets\n"
        + "for _ in range(11):\n"
        + "    check_budgets(cost_usd=1.0, energy_wh=0.1, carbon_g=0.1)\n"
    )
    assert "Budget alert" in done.stdout


def _documented_commands() -> list[Any]:
    commands = []
    for doc in DOCS:
        for block in re.findall(r"```(?:bash|sh|shell)\n(.*?)```", doc.read_text(), re.DOTALL):
            for line in re.sub(r"\\\n\s*", " ", block).splitlines():
                if line.startswith("vetch "):
                    commands.append(pytest.param(line, id=f"{doc.name}: {line[:60]}"))
    return commands


@pytest.mark.parametrize("command", _documented_commands())
def test_documented_commands_exist(command: str) -> None:
    from vetch.cli import build_parser

    args = shlex.split(command, comments=True)[1:]
    args = args[: next((i for i, a in enumerate(args) if a in ("|", ">", "&&")), len(args))]
    try:
        build_parser().parse_args(args)
    except SystemExit as e:
        assert e.code == 0, command


# --- any order of imports, clients and calls to Vetch ----------------------------

CALLS = {
    "openai": "OpenAI().chat.completions.create(model='m', messages=[])",
    "anthropic": "Anthropic().messages.create(model='m', max_tokens=9, messages=[])",
}
ORDERS = {
    "sdk first": "import {sdk}\nimport vetch\nvetch.instrument()\n{sdk}.{call}",
    "vetch first": "import vetch\nvetch.instrument()\nimport {sdk}\n{sdk}.{call}",
    "from-import": "import vetch\nvetch.instrument()\nfrom {sdk} import *\n{call}",
    "client first": (
        "import {sdk}\nclient = {sdk}.{client}\nimport vetch\nvetch.instrument()\nclient{method}"
    ),
    "instrument twice": (
        "import vetch\nvetch.instrument()\nvetch.instrument()\nimport {sdk}\n{sdk}.{call}"
    ),
    "wrap only": (
        "import vetch, {sdk}\nclient = {sdk}.{client}\nwith vetch.wrap():\n    client{method}"
    ),
    "import inside wrap": "import vetch\nwith vetch.wrap():\n    import {sdk}\n    {sdk}.{call}",
    "wrap inside instrument": (
        "import vetch\nvetch.instrument()\nimport {sdk}\nwith vetch.wrap():\n    {sdk}.{call}"
    ),
}


@pytest.mark.parametrize("sdk", CALLS)
@pytest.mark.parametrize("order", ORDERS)
def test_every_order_records_the_call_once(user: User, sdk: str, order: str) -> None:
    need(sdk)
    client, method = CALLS[sdk].split("()", 1)
    user.runs(
        ORDERS[order].format(sdk=sdk, call=CALLS[sdk], client=f"{client}()", method=method)
    )
    assert [(e["model"], e["usage"]["text"]["input_tokens"]) for e in user.events] == [("m", 100)]


def test_openai_module_level_client(user: User) -> None:
    need("openai")
    user.runs(
        "import openai, vetch\nvetch.instrument()\n"
        "openai.chat.completions.create(model='m', messages=[])"
    )
    assert len(user.events) == 1


def test_instrument_does_not_import_sdks(user: User) -> None:
    done = user.runs(
        "import sys, vetch\nvetch.instrument()\nwith vetch.wrap(): pass\n"
        "print([m for m in ('openai', 'anthropic', 'google.genai', 'ollama', 'vertexai')"
        " if m in sys.modules])"
    )
    assert done.stdout.strip() == "[]"


def test_an_untested_sdk_version_is_recorded_with_one_warning(user: User) -> None:
    need("openai")
    done = user.runs(
        "import vetch, vetch.compat\n"
        "vetch.compat.TESTED_OPENAI_VERSIONS = ('0.0.0', '0.0.1')\n"
        "vetch.instrument()\nimport openai\n"
        "for _ in range(3): openai." + CALLS["openai"]
    )
    assert len(user.events) == 3
    assert done.stderr.count("outside the versions Vetch is tested with") == 1


# --- the hooks themselves, with stand-in SDKs -------------------------------------

OLLAMA = """
    import time
    from types import SimpleNamespace
    time.sleep({sleep})

    class Client:
        def chat(self, model="", messages=None):
            '''The SDK's own docstring.'''
            return SimpleNamespace(prompt_eval_count=100, eval_count=50, message=None)
"""


def test_an_sdk_imported_later_is_hooked_and_left_intact(user: User) -> None:
    user.installs("ollama", OLLAMA.format(sleep=0))
    done = user.runs(
        textwrap.dedent("""
        import inspect, sys
        import vetch
        assert vetch.instrument() is True       # installed, not imported yet
        import ollama
        ollama.Client().chat(model="m")
        print(ollama.Client.chat.__doc__, "time.sleep" in inspect.getsource(ollama))
        assert "exec_module" not in vars(ollama.__loader__)

        vetch.uninstrument()
        ollama.Client().chat(model="m")
        assert not hasattr(ollama.Client.chat, "vetch_patched")
        assert not any(type(f).__module__.startswith("vetch") for f in sys.meta_path)
        """)
    )
    assert done.stdout.split("\n")[0] == "The SDK's own docstring. True"
    assert len(user.events) == 1


def test_instrument_while_another_thread_imports_the_sdk(user: User) -> None:
    user.installs("ollama", OLLAMA.format(sleep=0.3))
    user.runs(
        textwrap.dedent("""
        import threading, time
        import vetch
        with vetch.wrap(): pass                 # the import hook is in place
        importer = threading.Thread(target=lambda: __import__("ollama"))
        importer.start()
        time.sleep(0.1)
        vetch.instrument()
        importer.join(timeout=20)
        assert not importer.is_alive()
        import ollama
        ollama.Client().chat(model="m")
        """)
    )
    assert [e["model"] for e in user.events if e["model"] != "unknown"] == ["m"]


def test_an_sdk_with_an_unknown_layout_is_patched_per_client(user: User) -> None:
    user.installs(
        "openai",
        """
        from types import SimpleNamespace as NS
        __version__ = "9.0.0"

        class Moved:
            def create(self, *, model, messages, stream=False):
                usage = NS(prompt_tokens=100, completion_tokens=50, total_tokens=150)
                return NS(model=model, usage=usage, choices=[])

        class OpenAI:
            def __init__(self):
                self.base_url = "https://api.openai.com/v1"
                self.chat = NS(completions=Moved())
        """,
    )
    user.runs(
        "import vetch\nvetch.instrument()\nimport openai\nclient = openai.OpenAI()\n"
        "client.chat.completions.create(model='m', messages=[])"
    )
    assert [e["usage"]["text"]["input_tokens"] for e in user.events] == [100]


def test_vertex_models_still_answer(user: User) -> None:
    """The wrapper called the SDK's method without its model: a TypeError every time."""
    user.installs("vertexai.__init__", "")
    user.installs(
        "vertexai.generative_models",
        """
        from types import SimpleNamespace as NS
        usage = NS(prompt_token_count=100, candidates_token_count=50, total_token_count=150)

        class _Base:
            def __init__(self, name):
                self._model_name = name
            def generate_content(self, contents, *, stream=False):
                return NS(text=f"{self._model_name} read {contents}", usage_metadata=usage)
            async def generate_content_async(self, contents, *, stream=False):
                return self.generate_content.__wrapped__(self, contents)

        class GenerativeModel(_Base):
            pass
        """,
    )
    done = user.runs(
        textwrap.dedent("""
        import asyncio
        from vertexai.generative_models import GenerativeModel
        old = GenerativeModel("old")
        import vetch
        with vetch.wrap():
            print(old.generate_content("a"))
        vetch.instrument()
        for model in (old, GenerativeModel("new")):
            print(model.generate_content("b").text)
            print(asyncio.run(model.generate_content_async("c")).text)
        """)
    )
    assert "old read a" in done.stdout
    assert done.stdout.split("\n")[1:5] == ["old read b", "old read c", "new read b", "new read c"]
    assert [e["model"] for e in user.events] == ["old", "old", "old", "new", "new"]
