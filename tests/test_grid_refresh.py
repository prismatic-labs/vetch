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
    assert (result.intensity_gco2e_kwh, result.signal_quality) == (340, "blind")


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
    "region,expected",
    [("DE", 340), ("eastus", 380), ("norwayeast", 20), ("US-CAL-CISO", 380), ("eu-west-2", 200)],
)
def test_average_follows_the_country(region: str, expected: int) -> None:
    assert grid._get_fallback_intensity(region) == expected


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
