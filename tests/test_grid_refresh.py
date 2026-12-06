"""Live grid data: refreshing, failing cheaply, and honest labels."""

from __future__ import annotations

import http.server
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from vetch.sensing import grid
from vetch.sensing.cache import CachedIntensity, FileCache
from vetch.sensing.grid import electricity_maps_zone, get_carbon_intensity
from vetch.sensing.memory_cache import MemoryCache
from vetch.wrapper import _infer_region

HOUR = 3600.0


class Api:
    def __init__(self) -> None:
        self.value = 100
        self.status = 200
        self.hang = 0.0
        self.paths: list[str] = []


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[Api]:
    state = Api()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state.paths.append(self.path)
            time.sleep(state.hang)
            body = json.dumps({"carbonIntensity": state.value}).encode()
            try:
                self.send_response(state.status)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # The client gave up waiting, which is the point of `hang`.

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(
        grid, "ELECTRICITY_MAPS_API_URL", f"http://127.0.0.1:{server.server_port}/latest"
    )
    yield state
    server.shutdown()
    server.server_close()


class Clock:
    """Moves both clocks the caches use."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.offset = 0.0
        monotonic, wall = time.monotonic, time.time
        monkeypatch.setattr(time, "monotonic", lambda: monotonic() + self.offset)
        monkeypatch.setattr(time, "time", lambda: wall() + self.offset)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    return Clock(monkeypatch)


@pytest.fixture
def lookup(tmp_path: Path) -> Any:
    files = FileCache(tmp_path / "grid.json")
    memory: MemoryCache[float] = MemoryCache(ttl_seconds=300)

    def _lookup(region: str = "DE", *, new_process: bool = False, api_key: str = "k") -> Any:
        nonlocal memory
        if new_process:
            memory = MemoryCache(ttl_seconds=300)
        return get_carbon_intensity(region, memory, files, api_key=api_key)

    return _lookup


def test_expired_value_is_refreshed(api: Api, clock: Clock, lookup: Any) -> None:
    assert lookup().intensity_gco2e_kwh == 100
    api.value = 500
    assert lookup().intensity_gco2e_kwh == 100, "still within its TTL"
    clock.offset = HOUR
    result = lookup()
    assert (result.intensity_gco2e_kwh, result.signal_quality) == (500, "live")
    assert len(api.paths) == 2


def test_restart_does_not_make_an_old_value_live(api: Api, clock: Clock, lookup: Any) -> None:
    lookup()
    api.status = 500
    clock.offset = HOUR
    for _ in range(2):
        result = lookup(new_process=True)
        assert (result.intensity_gco2e_kwh, result.signal_quality) == (100, "blind")
        assert time.time() - result.timestamp == pytest.approx(HOUR, abs=5)


def test_fresh_file_value_keeps_its_age_in_memory(
    api: Api, clock: Clock, lookup: Any, tmp_path: Path
) -> None:
    stamp = CachedIntensity(42.0, time.time() - 200, "live")
    FileCache(tmp_path / "grid.json").set("DE", stamp)
    assert lookup().intensity_gco2e_kwh == 42
    clock.offset = 150  # 350 s old in total: past the TTL, so it must be refreshed.
    assert lookup().intensity_gco2e_kwh == 100


def test_day_old_value_gives_way_to_the_average(api: Api, clock: Clock, lookup: Any) -> None:
    lookup()
    api.status = 500
    clock.offset = 25 * HOUR
    result = lookup()
    averages = json.loads((Path(grid.__file__).parent / "global_averages.json").read_text())
    expected = averages["country_defaults"]["DE"]
    assert (result.intensity_gco2e_kwh, result.signal_quality) == (expected, "blind")


def test_hanging_api_costs_one_timeout_then_backs_off(
    api: Api, clock: Clock, lookup: Any
) -> None:
    api.hang = 3.0
    started = time.perf_counter()
    assert lookup().signal_quality == "blind"
    assert time.perf_counter() - started < 2.5, "one timeout, not three"
    started = time.perf_counter()
    for _ in range(20):
        lookup()
    assert time.perf_counter() - started < 0.5
    assert len(api.paths) == 1

    api.hang = 0
    clock.offset = grid.FETCH_COOLDOWN_SECONDS + 1
    assert lookup().signal_quality == "live"


def test_cloud_region_is_sent_as_its_zone(api: Api, lookup: Any) -> None:
    assert lookup("us-east-1").signal_quality == "live"
    assert lookup("US-CAL-CISO").signal_quality == "live"
    assert [path.split("zone=")[1] for path in api.paths] == ["US-MIDA-PJM", "US-CAL-CISO"]


def test_unknown_region_never_reaches_the_api(
    api: Api, lookup: Any, caplog: pytest.LogCaptureFixture
) -> None:
    for _ in range(3):
        assert lookup("mars-north-1").signal_quality == "blind"
    assert api.paths == []
    assert caplog.text.count("no known Electricity Maps zone") == 1


def test_every_region_with_an_average_has_a_zone() -> None:
    averages = json.loads((Path(grid.__file__).parent / "global_averages.json").read_text())
    missing = [region for region in averages["regions"] if electricity_maps_zone(region) is None]
    assert missing == []


@pytest.mark.parametrize(
    "region,table,key",
    [
        ("DE", "country_defaults", "DE"),
        ("eastus", "country_defaults", "US"),
        ("norwayeast", "country_defaults", "NO"),
        ("US-CAL-CISO", "country_defaults", "US"),
        ("eu-west-2", "regions", "eu-west-2"),
    ],
)
def test_average_follows_the_country(region: str, table: str, key: str) -> None:
    averages = json.loads((Path(grid.__file__).parent / "global_averages.json").read_text())
    assert grid._get_fallback_intensity(region) == averages[table][key]


def test_averages_say_where_each_value_comes_from() -> None:
    averages = json.loads((Path(grid.__file__).parent / "global_averages.json").read_text())
    named = {"global", *averages["regions"], *averages["country_defaults"]}
    assert set(averages["_basis"]) == named, "every value has a source and a year"
    assert "Ember" in averages["_source"] and "CC BY 4.0" in averages["_source"]


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs time.tzset")
@pytest.mark.parametrize(
    "tz,expected",
    [
        ("Europe/London", "eu-west-2"),
        ("Europe/Berlin", "eu-central-1"),
        ("America/New_York", "us-east-1"),
        ("America/Chicago", "us-east-1"),
        ("America/Los_Angeles", "us-west-2"),
        ("Asia/Tokyo", "asia-northeast-1"),
    ],
)
def test_timezone_guess_uses_standard_time(
    tz: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("VETCH_REGION", "AWS_REGION", "AWS_DEFAULT_REGION", "GOOGLE_CLOUD_REGION",
                 "AZURE_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TZ", tz)
    time.tzset()
    try:
        assert _infer_region()[0] == expected
    finally:
        monkeypatch.undo()
        time.tzset()


# --- inside an LLM call, the lookup never waits ------------------------------------


def _wait_for(condition: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.01)


def test_background_lookup_answers_at_once_and_refreshes_once(
    api: Api, tmp_path: Path
) -> None:
    files = FileCache(tmp_path / "grid.json")
    memory: MemoryCache[float] = MemoryCache(ttl_seconds=300)
    api.hang = 1.0
    started = time.perf_counter()
    answers = [
        get_carbon_intensity("DE", memory, files, api_key="k", background=True)
        for _ in range(20)
    ]
    assert time.perf_counter() - started < 0.5, "no call waits for the API"
    assert {a.signal_quality for a in answers} == {"blind"}
    _wait_for(lambda: memory.get("DE")[0] is not None)
    assert len(api.paths) == 1, "one lookup per region, however many calls"
    live = get_carbon_intensity("DE", memory, files, api_key="k", background=True)
    assert (live.signal_quality, live.intensity_gco2e_kwh) == ("live", 100)


def test_background_lookup_keeps_the_last_value_while_refreshing(
    api: Api, clock: Clock, tmp_path: Path
) -> None:
    files = FileCache(tmp_path / "grid.json")
    memory: MemoryCache[float] = MemoryCache(ttl_seconds=300)
    assert get_carbon_intensity("DE", memory, files, api_key="k").intensity_gco2e_kwh == 100
    clock.offset = HOUR
    api.value, api.hang = 300, 0.5
    stale = get_carbon_intensity("DE", memory, files, api_key="k", background=True)
    assert (stale.intensity_gco2e_kwh, stale.signal_quality) == (100, "blind")
    _wait_for(lambda: memory.get("DE")[0] == 300)


def test_a_failed_background_lookup_backs_off(api: Api, tmp_path: Path) -> None:
    files = FileCache(tmp_path / "grid.json")
    memory: MemoryCache[float] = MemoryCache(ttl_seconds=300)
    api.status = 500
    get_carbon_intensity("DE", memory, files, api_key="k", background=True)
    _wait_for(lambda: "DE" not in grid._fetch_inflight)
    tried = len(api.paths)
    for _ in range(5):
        get_carbon_intensity("DE", memory, files, api_key="k", background=True)
    time.sleep(0.2)
    assert len(api.paths) == tried, "no new lookup during the cooldown"


def test_recording_a_call_never_waits_for_the_grid_api(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vetch

    monkeypatch.setenv("ELECTRICITY_MAPS_API_KEY", "k")
    api.hang = 2.0
    started = time.perf_counter()
    event = vetch.record_usage("gpt-4o", 100, 100, region="DE", emit=False)
    assert time.perf_counter() - started < 1.0
    assert event["signal_quality"] in ("blind", "delayed", "live", "unknown")
    # Let the lookup finish here, so it cannot leave a cooldown in the next test.
    _wait_for(lambda: not grid._fetch_inflight)
    grid.reset_fetch_state()
