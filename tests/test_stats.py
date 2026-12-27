"""Passive token-rate stats (v0.4.1).

extract_token_stats precedence (llama.cpp timings > wall-clock usage fallback),
record/reset lifecycle (unload + observed stop clear the rate), /status
exposure, and the non-stream passthrough wiring end-to-end with a mocked
transport + runner. Streaming responses are deliberately NOT measured.

Run:  env -u PYTHONPATH -u PYTHONHOME .venv/bin/python -m pytest tests/ -q
"""

from __future__ import annotations

import asyncio

import httpx
from fastapi.testclient import TestClient

from router.app import create_app
from router.config import BackendCfg, RouterCfg
from router.manager import BackendManager, extract_token_stats

BACKEND = BackendCfg(
    id="m1",
    service="m1.service",
    internal_port=11443,
    external_port=11441,
    model_file="/mnt/models/m1.gguf",
)


class FakeSystem:
    """Minimal runner stand-in: only what state()/status_snapshot() query.

    Permissive on unknown unit-mechanics commands (``_stop_unit_tree``
    internals) — this file tests the stats lifecycle, not systemctl behavior
    (test_reaper.py owns that with a strict fake).
    """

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


def make_mgr(fs: FakeSystem | None = None) -> BackendManager:
    fs = fs or FakeSystem()
    cfg = RouterCfg(backends=(BACKEND,))
    return BackendManager(cfg, runner=fs, poll_s=0.01)


def run(coro):
    return asyncio.run(coro)


# --- extract_token_stats ---------------------------------------------------


def test_extract_prefers_llama_cpp_timings():
    payload = {"timings": {"predicted_per_second": 42.5}, "usage": {"completion_tokens": 100}}
    assert extract_token_stats(payload, 10.0) == (42.5, 100)


def test_extract_falls_back_to_usage_over_wallclock():
    tps, ctok = extract_token_stats({"usage": {"completion_tokens": 50}}, 2.0)
    assert ctok == 50
    assert tps == 25.0


def test_extract_garbage_is_none_never_raises():
    assert extract_token_stats({}, 1.0) == (None, None)
    assert extract_token_stats("not-a-dict", 1.0) == (None, None)
    assert extract_token_stats({"timings": {"predicted_per_second": 0}}, 1.0) == (None, None)
    assert extract_token_stats({"usage": {"completion_tokens": -5}}, 1.0) == (None, None)
    assert extract_token_stats({"usage": {"completion_tokens": True}}, 1.0) == (None, None)
    assert extract_token_stats({"usage": {}}, 0.0) == (None, None)


# --- record / reset / status -----------------------------------------------


def test_record_tokens_rounds_and_accumulates():
    mgr = make_mgr()
    mgr.record_tokens("m1", 31.37, 200)
    slot = mgr.slots["m1"]
    assert slot.tokens_sec == 31.4  # rounded to 0.1
    assert slot.tokens_total == 200
    assert slot.requests_total == 1
    assert slot.last_tokens_ts is not None
    mgr.record_tokens("m1", 10.05, None)  # no usage: counters untouched
    assert slot.tokens_total == 200
    assert slot.requests_total == 2
    mgr.record_tokens("nope", 5.0, 1)  # unknown model: no-op, no raise


def test_status_snapshot_exposes_token_stats():
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    mgr = make_mgr(fs)
    mgr.record_tokens("m1", 12.34, 7)
    snap = run(mgr.status_snapshot())
    m = snap["m1"]
    assert m["tokens_sec"] == 12.3
    assert m["tokens_total"] == 7
    assert m["requests_total"] == 1
    assert m["last_tokens_ts"] is not None


def test_unload_resets_token_stats():
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    mgr = make_mgr(fs)
    mgr.record_tokens("m1", 12.0, 7)
    run(mgr.unload(BACKEND))
    slot = mgr.slots["m1"]
    assert slot.tokens_sec is None
    assert slot.last_tokens_ts is None
    assert slot.tokens_total == 0
    assert slot.requests_total == 0


def test_observed_stop_resets_token_stats():
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    mgr = make_mgr(fs)
    mgr.record_tokens("m1", 12.0, 7)
    # external stop (reaper, Conflicts= eviction, manual) observed via state()
    fs.services[BACKEND.service] = "inactive"
    fs.pids.pop(BACKEND.service, None)
    assert run(mgr.state(BACKEND)) == "stopped"
    slot = mgr.slots["m1"]
    assert slot.tokens_sec is None
    assert slot.tokens_total == 0
    assert slot.requests_total == 0


# --- app wiring (mocked backend transport) ----------------------------------


def _app_with_backend(handler):
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    mgr = make_mgr(fs)
    transport = httpx.MockTransport(handler)
    app = create_app(RouterCfg(backends=(BACKEND,)), manager=mgr, transport=transport)
    return app, mgr


def test_passthrough_records_stats_streaming_does_not():
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.replace(b" ", b"")
        if b'"stream":true' in body:
            return httpx.Response(
                200,
                content=b'data: {"x":1}\n\ndata: [DONE]\n\n',
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={"timings": {"predicted_per_second": 12.34}, "usage": {"completion_tokens": 9}},
            headers={"content-type": "application/json"},
        )

    app, mgr = _app_with_backend(handler)
    with TestClient(app) as client:
        # streaming: NOT measured (no usage accounting without include_usage)
        r = client.post("/v1/chat/completions", json={"model": "m1", "messages": [{"role": "user", "content": "hi"}], "stream": True})
        assert r.status_code == 200
        assert mgr.slots["m1"].tokens_sec is None
        # non-streaming: measured and exposed via /status
        r = client.post("/v1/chat/completions", json={"model": "m1", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200
        assert mgr.slots["m1"].tokens_sec == 12.3
        assert mgr.slots["m1"].tokens_total == 9
        body = client.get("/status").json()
        m = body["models"][BACKEND.id]
        assert m["tokens_sec"] == 12.3
        assert m["requests_total"] == 1
