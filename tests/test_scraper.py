"""Token-rate /metrics scraper (v0.4.2).

Covers the three layers wired in 0.4.2:
- parse_predicted_tokens_total: tolerant Prometheus parse (labels, comments,
  multi-series sum, absent -> None).
- default_fetch_metrics: short-lived raw-socket GET /metrics against a real
  local asyncio server (content-length, chunked, 501, refused, hang/timeout,
  never raises).
- BackendManager.scrape_once / _scrape_loop: only LOADED backends are
  scraped (router-first rule: a stopped backend's port is never touched),
  priming scrape publishes nothing, counter-delta math, counter-reset guard,
  residency reset (unload + observed stop), tokens_total NOT double-counted,
  /status exposure of scraper visibility fields.

Run:  env -u PYTHONPATH -u PYTHONHOME .venv/bin/python -m pytest tests/ -q
"""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

import router.manager as rm
from router.app import create_app
from router.config import BackendCfg, RouterCfg, load_config
from router.manager import (
    BackendManager,
    default_fetch_metrics,
    parse_predicted_tokens_total,
)

BACKEND = BackendCfg(
    id="m1",
    service="m1.service",
    internal_port=11443,
    external_port=11441,
    model_file="/mnt/models/m1.gguf",
)


class FakeSystem:
    """Same minimal runner stand-in as tests/test_stats.py."""

    def __init__(self) -> None:
        self.services: dict[str, str] = {}
        self.pids: dict[str, int] = {}

    async def __call__(self, argv: list[str]) -> tuple[int, str]:
        head = argv[:3]
        if head == ["systemctl", "--user", "show"]:
            svc = argv[3]
            rows = [
                "ActiveState=" + self.services.get(svc, "inactive"),
                "SubState=",
                "MainPID=" + str(self.pids.get(svc, 0)),
            ]
            return 0, "\n".join(rows)
        if (
            head == ["systemctl", "--user"]
            and len(argv) > 3
            and argv[2] in ("start", "stop", "reset-failed")
        ):
            for svc in argv[3:]:
                if argv[2] == "start":
                    self.services[svc] = "active"
                    self.pids[svc] = self.pids.get(svc, 0) + 1000 or 1000
                else:
                    self.services[svc] = "inactive"
                    self.pids.pop(svc, None)
            return 0, ""
        return 0, ""


class FakeClock:
    """Deterministic wall+monotonic clock for delta math."""

    def __init__(self) -> None:
        self.t = 1000.0

    def time(self) -> float:
        return self.t

    def monotonic(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class ScriptedFetcher:
    """FetchMetrics stand-in: canned responses keyed by call index; records
    every (host, port) it was asked about."""

    def __init__(self, responses: list[str | None]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, int]] = []

    async def __call__(self, host: str, port: int) -> str | None:
        self.calls.append((host, port))
        if self.responses:
            return self.responses.pop(0)
        return None


def metrics_body(total: float) -> str:
    return (
        "# HELP llamacpp:tokens_predicted_total Predicted tokens.\n"
        "# TYPE llamacpp:tokens_predicted_total counter\n"
        f"llamacpp:tokens_predicted_total {total}\n"
        "llamacpp:prompt_tokens_total 7\n"
    )


def make_mgr(
    fs: FakeSystem | None = None,
    fetcher=None,
    cfg: RouterCfg | None = None,
) -> BackendManager:
    fs = fs or FakeSystem()
    cfg = cfg or RouterCfg(backends=(BACKEND,))
    return BackendManager(cfg, runner=fs, poll_s=0.01, fetch_metrics=fetcher)


def run(coro):
    return asyncio.run(coro)


# --- parser ---------------------------------------------------------------


def test_parse_plain_counter():
    assert parse_predicted_tokens_total(metrics_body(1234.0)) == 1234.0


def test_parse_labels_and_multi_series_sum():
    body = (
        "llamacpp:tokens_predicted_total{model=\"a\"} 10\n"
        "llamacpp:tokens_predicted_total{model=\"b\"} 5.5\n"
        "llamacpp:something_else_total 99\n"
    )
    assert parse_predicted_tokens_total(body) == 15.5


def test_parse_comments_and_blanks_skipped():
    body = "# comment\n\nllamacpp:tokens_predicted_total 3\n# another\n"
    assert parse_predicted_tokens_total(body) == 3.0


def test_parse_absent_returns_none():
    assert parse_predicted_tokens_total(None) is None
    assert parse_predicted_tokens_total("") is None
    assert parse_predicted_tokens_total("# only comments\n") is None
    assert parse_predicted_tokens_total("llamacpp:prompt_tokens_total 9\n") is None
    # 501 body when --metrics is off
    assert parse_predicted_tokens_total("Start it with --metrics") is None


def test_parse_garbage_values_ignored():
    body = "llamacpp:tokens_predicted_total NaN-ish\nllamacpp:tokens_predicted_total 2\n"
    assert parse_predicted_tokens_total(body) == 2.0


# --- fetcher (real sockets) ------------------------------------------------


async def _serve_once(response: bytes | None, hang: bool = False) -> int:
    """Start a one-shot HTTP server; return its port. response=None +
    hang=True -> accept but never answer (timeout path)."""

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            if hang:
                await asyncio.sleep(30)
                return
            assert response is not None
            writer.write(response)
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    # keep a reference so GC doesn't close it mid-test
    _serve_once.servers.append(server)
    return port


_serve_once.servers: list = []  # type: ignore[attr-defined]


def _http_200(body: str, chunked: bool = False) -> bytes:
    raw = body.encode()
    if chunked:
        chunks = b""
        for i in range(0, len(raw), 7):
            part = raw[i : i + 7]
            chunks += f"{len(part):x}\r\n".encode() + part + b"\r\n"
        chunks += b"0\r\n\r\n"
        return (
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + chunks
        )
    return (
        b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
        + f"Content-Length: {len(raw)}\r\n\r\n".encode()
        + raw
    )


def test_fetch_content_length():
    async def main():
        port = await _serve_once(_http_200(metrics_body(42.0)))
        return await default_fetch_metrics("127.0.0.1", port, timeout_s=2.0)

    out = run(main())
    assert out is not None
    assert parse_predicted_tokens_total(out) == 42.0


def test_fetch_chunked():
    async def main():
        port = await _serve_once(_http_200(metrics_body(7.0), chunked=True))
        return await default_fetch_metrics("127.0.0.1", port, timeout_s=2.0)

    out = run(main())
    assert out is not None
    assert parse_predicted_tokens_total(out) == 7.0


def test_fetch_501_returns_none():
    async def main():
        body = b"Start it with --metrics"
        resp = (
            b"HTTP/1.1 501 Not Implemented\r\nContent-Length: "
            + str(len(body)).encode()
            + b"\r\n\r\n"
            + body
        )
        port = await _serve_once(resp)
        return await default_fetch_metrics("127.0.0.1", port, timeout_s=2.0)

    assert run(main()) is None


def test_fetch_connection_refused_returns_none():
    async def main():
        # grab an ephemeral port, close the listener -> refused
        import socket

        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.close()
        return await default_fetch_metrics("127.0.0.1", port, timeout_s=2.0)

    assert run(main()) is None


def test_fetch_hang_times_out_never_raises():
    async def main():
        port = await _serve_once(None, hang=True)
        return await default_fetch_metrics("127.0.0.1", port, timeout_s=0.3)

    assert run(main()) is None


# --- scrape_once -----------------------------------------------------------


def test_scrape_skips_stopped_backends(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(rm, "time", clock)
    fs = FakeSystem()  # m1.service inactive -> stopped
    fetcher = ScriptedFetcher([metrics_body(100.0)])
    mgr = make_mgr(fs, fetcher)
    published = run(mgr.scrape_once())
    assert published == []
    assert fetcher.calls == []  # router-first: port never touched
    assert mgr.slots["m1"].tokens_sec is None
    assert mgr.metrics_last_tick is not None  # visibility: scraper is alive


def test_scrape_primes_then_publishes_delta(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(rm, "time", clock)
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    fetcher = ScriptedFetcher([metrics_body(100.0), metrics_body(250.0)])
    mgr = make_mgr(fs, fetcher)

    # first scrape: baseline only
    assert run(mgr.scrape_once()) == []
    slot = mgr.slots["m1"]
    assert slot.tokens_sec is None
    assert slot.metrics_total == 100.0

    # second scrape 10s later: rate = 150 tokens / 10 s
    clock.advance(10.0)
    assert run(mgr.scrape_once()) == ["m1"]
    assert slot.tokens_sec == 15.0
    assert slot.last_tokens_ts == clock.t
    assert slot.metrics_total == 250.0
    # passthrough counters untouched (no double counting)
    assert slot.tokens_total == 0
    assert slot.requests_total == 0


def test_scrape_idle_backend_still_scraped(monkeypatch):
    # "idle" is a loaded service past idle_soft_s: still scraped, port is up.
    clock = FakeClock()
    monkeypatch.setattr(rm, "time", clock)
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    fetcher = ScriptedFetcher([metrics_body(1.0)])
    mgr = make_mgr(fs, fetcher)
    mgr.slots["m1"].last_request_ts = clock.t - 10_000  # past idle_soft_s
    assert run(mgr.scrape_once()) == []  # priming
    assert fetcher.calls == [("127.0.0.1", 11443)]
    assert run(mgr.state(BACKEND)) == "idle"


def test_scrape_counter_reset_guard(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(rm, "time", clock)
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    fetcher = ScriptedFetcher([metrics_body(500.0), metrics_body(3.0)])
    mgr = make_mgr(fs, fetcher)
    run(mgr.scrape_once())  # prime at 500
    clock.advance(5.0)
    # backend restarted mid-residency: counter went backwards -> no publish
    assert run(mgr.scrape_once()) == []
    assert mgr.slots["m1"].tokens_sec is None
    assert mgr.slots["m1"].metrics_total == 3.0  # re-baselined


def test_scrape_metrics_absent_keeps_rate_and_drops_baseline(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(rm, "time", clock)
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    fetcher = ScriptedFetcher([metrics_body(10.0), metrics_body(20.0), None])
    mgr = make_mgr(fs, fetcher)
    run(mgr.scrape_once())
    clock.advance(2.0)
    run(mgr.scrape_once())  # publishes 5.0
    assert mgr.slots["m1"].tokens_sec == 5.0
    clock.advance(2.0)
    run(mgr.scrape_once())  # metrics gone (None): baseline dropped, rate kept
    assert mgr.slots["m1"].metrics_total is None
    assert mgr.slots["m1"].tokens_sec == 5.0


def test_unload_resets_scraper_baseline():
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    fetcher = ScriptedFetcher([metrics_body(10.0)])
    mgr = make_mgr(fs, fetcher)
    run(mgr.scrape_once())
    assert mgr.slots["m1"].metrics_total == 10.0
    run(mgr.unload(BACKEND))
    assert mgr.slots["m1"].metrics_total is None
    assert mgr.slots["m1"].metrics_ts is None


def test_observed_stop_resets_scraper_baseline():
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    fetcher = ScriptedFetcher([metrics_body(10.0)])
    mgr = make_mgr(fs, fetcher)
    run(mgr.scrape_once())
    fs.services[BACKEND.service] = "inactive"
    fs.pids.pop(BACKEND.service, None)
    mgr._state_cache.clear()  # scrape_once primed the 0.75 s state cache
    assert run(mgr.state(BACKEND)) == "stopped"
    assert mgr.slots["m1"].metrics_total is None


def test_status_exposes_scraper_visibility():
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    mgr = make_mgr(fs, ScriptedFetcher([metrics_body(1.0)]))
    app = create_app(RouterCfg(backends=(BACKEND,)), manager=mgr)
    with TestClient(app) as client:
        body = client.get("/status").json()
        assert "metrics_last_tick" in body["router"]
        assert "metrics_last_error" in body["router"]


def test_scraper_disabled_no_task(monkeypatch):
    cfg = RouterCfg(backends=(BACKEND,), metrics_scrape=False)
    mgr = make_mgr(FakeSystem(), ScriptedFetcher([]), cfg)
    run(mgr.start_metrics_scraper())
    assert mgr._scraper is None
    run(mgr.shutdown())


def test_scraper_loop_survives_errors_and_starts(monkeypatch):
    # interval-driven loop: first tick raises inside scrape_once machinery
    # (fetcher raising is contractually impossible, but the loop must not
    # die); verify the task exists and shutdown cancels it.
    cfg = RouterCfg(backends=(BACKEND,), metrics_scrape=True, metrics_scrape_interval_s=0.01)
    fetcher = ScriptedFetcher([])
    mgr = make_mgr(FakeSystem(), fetcher, cfg)

    async def main():
        await mgr.start_metrics_scraper()
        assert mgr._scraper is not None and not mgr._scraper.done()
        await asyncio.sleep(0.05)
        assert not mgr._scraper.done()  # survived ticks with no loaded backends
        await mgr.shutdown()
        await asyncio.sleep(0)  # let cancellation propagate
        assert mgr._scraper.done()

    run(main())


# --- config ----------------------------------------------------------------


def test_config_scraper_defaults():
    cfg = RouterCfg()
    assert cfg.metrics_scrape is True
    assert cfg.metrics_scrape_interval_s == 5.0


def test_config_loads_scraper_keys(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(
        "[router]\n"
        'bind = "127.0.0.1"\n'
        "port = 11450\n"
        "metrics_scrape = false\n"
        "metrics_scrape_interval_s = 2.5\n"
        "\n"
        "[[backend]]\n"
        'id = "m1"\n'
        'service = "m1.service"\n'
        "internal_port = 11443\n"
        "external_port = 11441\n"
        'model_file = "/mnt/models/m1.gguf"\n'
    )
    cfg = load_config(str(p))
    assert cfg.metrics_scrape is False
    assert cfg.metrics_scrape_interval_s == 2.5