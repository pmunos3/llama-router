"""Reaper-vs-lifecycle unit tests (bugfix-handoff deliverable 2).

A mocked runner stands in for systemctl / ss / nvidia-smi / journalctl so the
reaper guards can be exercised without touching a real host:

  * fix 1 — only router-started backends are reaped (external-activation case);
  * fix 2 — established sessions on the internal port refresh the activity stamp;
  * fix 3 — the fresh-load window protects a recently loaded backend;
  * fix 5 — reaper decisions are visible (reaper_last_tick / reaper_last_action).

Run:  env -u PYTHONPATH -u PYTHONHOME .venv/bin/python -m pytest tests/ -q
"""

from __future__ import annotations

import asyncio
import time

from router.app import create_app
from router.config import BackendCfg, RouterCfg, load_config
from router.manager import BackendManager

BACKEND = BackendCfg(
    id="qwen4-35b-abliterated",
    service="llama-server-qwen4-35b.service",
    internal_port=11443,
    external_port=11441,
    model_file="/mnt/data/llama-cpp-models/Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
)
OTHER = BackendCfg(
    id="qwen3.8-27b-uncensored",
    service="llama-server-qwen38.service",
    internal_port=11442,
    external_port=11440,
)


class FakeSystem:
    """In-memory stand-in for systemctl / ss / nvidia-smi / journalctl.

    start/stop invalidate the manager state cache the way a real host would
    (production start jobs take tens of seconds, which hides the 0.75 s cache
    TTL; the fake must not).
    """

    def __init__(self) -> None:
        self.services: dict[str, str] = {}
        self.pids: dict[str, int] = {}
        self.sessions: dict[int, int] = {}  # internal_port -> established count
        self.commands: list[list[str]] = []
        self.mgr: BackendManager | None = None
        self._next_pid = 1000
        # swap-policy tables (test_swap.py): Conflicts=/BindsTo= unit deps
        self.conflicts: dict[str, str] = {}
        self.binds: dict[str, str] = {}
        self.reset_failed: list[str] = []

    def _invalidate(self) -> None:
        if self.mgr is not None:
            self.mgr._state_cache.clear()

    async def __call__(self, argv: list[str]) -> tuple[int, str]:
        self.commands.append(argv)
        head = argv[:3]
        if head == ["systemctl", "--user", "show"]:
            svc = argv[3]
            props: dict[str, bool] = {}
            i = 4
            while i < len(argv):
                if argv[i] == "-p" and i + 1 < len(argv):
                    props[argv[i + 1]] = True
                    i += 2
                else:
                    i += 1
            rows: list[str] = []
            if not props or "ActiveState" in props:
                rows.append("ActiveState=" + self.services.get(svc, "inactive"))
            if not props or "SubState" in props:
                rows.append("SubState=")
            if not props or "MainPID" in props:
                rows.append("MainPID=" + str(self.pids.get(svc, 0)))
            if "Conflicts" in props:
                rows.append("Conflicts=" + self.conflicts.get(svc, ""))
            if "BindsTo" in props:
                rows.append("BindsTo=" + self.binds.get(svc, ""))
            return 0, "\n".join(rows)
        if head == ["systemctl", "--user", "start"]:
            svc = argv[3]
            self.services[svc] = "active"
            self._next_pid += 1
            self.pids[svc] = self._next_pid
            self._invalidate()
            return 0, ""
        if head == ["systemctl", "--user", "stop"]:
            for svc in argv[3:]:
                self.services[svc] = "inactive"
                self.pids.pop(svc, None)
            self._invalidate()
            return 0, ""
        if head == ["systemctl", "--user", "reset-failed"]:
            svc = argv[3]
            self.reset_failed.append(svc)
            self.services[svc] = "inactive"
            self.pids.pop(svc, None)
            self._invalidate()
            return 0, ""
        if argv[0] == "ss":
            port = int(argv[-1].split(":")[-1])
            n = self.sessions.get(port, 0)
            body = "".join(
                "ESTAB 0 0 127.0.0.1:%d 127.0.0.1:%d\n" % (port, 40000 + i)
                for i in range(n)
            )
            return 0, body
        if argv[0] == "nvidia-smi":
            return 0, ""
        if argv[0] == "journalctl":
            return 0, ""
        raise AssertionError("unexpected argv: " + repr(argv))


def make_mgr(fs: FakeSystem, **over) -> BackendManager:
    cfg = RouterCfg(
        idle_timeout_s=1800.0,
        idle_soft_s=1500.0,
        fresh_load_protection_s=60.0,
        backends=(BACKEND, OTHER),
        **over,
    )
    mgr = BackendManager(cfg, runner=fs, poll_s=0.01)
    fs.mgr = mgr
    return mgr


def run(coro):
    return asyncio.run(coro)


def test_external_activation_is_not_reaped():
    """fix 1 regression: a backend activated outside the router (client hitting
    the external socket directly) must survive reap passes even when the
    activity stamp is stale from an earlier router era — the 30 s thrash."""
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    mgr = make_mgr(fs)
    slot = mgr.slots[BACKEND.id]
    slot.last_request_ts = time.time() - 99999  # stale, never router-touched since
    stopped = run(mgr.reap_once())
    assert stopped == []
    assert fs.services[BACKEND.service] == "active"
    assert mgr.reaper_last_tick is not None
    a = mgr.reaper_last_action
    assert a is not None and a["action"] == "protect" and a["model"] == BACKEND.id


def test_router_started_idle_backend_is_reaped():
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4243
    mgr = make_mgr(fs)
    slot = mgr.slots[BACKEND.id]
    slot.router_started = True
    slot.loaded_ts = time.time() - 999  # outside the fresh-load window
    slot.last_request_ts = time.time() - 1801  # idle past the timeout
    stopped = run(mgr.reap_once())
    assert stopped == [BACKEND.id]
    assert fs.services[BACKEND.service] == "inactive"
    assert slot.router_started is False  # attribution cleared on stop
    assert slot.loaded_ts is None
    a = mgr.reaper_last_action
    assert a is not None and a["action"] == "stop" and a["model"] == BACKEND.id
    assert "idle" in a["reason"]


def test_fresh_load_window_protects_recently_loaded():
    """fix 3: a backend that finished loading less than fresh_load_protection_s
    ago is never reaped, even with a stale activity stamp (cancelled request)."""
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4244
    mgr = make_mgr(fs)
    slot = mgr.slots[BACKEND.id]
    slot.router_started = True
    slot.loaded_ts = time.time() - 10  # loaded 10 s ago (< 60 s window)
    slot.last_request_ts = time.time() - 99999
    stopped = run(mgr.reap_once())
    assert stopped == []
    assert fs.services[BACKEND.service] == "active"
    a = mgr.reaper_last_action
    assert a is not None and a["action"] == "protect" and "fresh-load" in a["reason"]


def test_external_sessions_refresh_activity_then_drain():
    """fix 2: established sessions on the internal port (socket-proxyd
    forwarding direct client traffic) count as activity; once they drain and
    the stamp ages out, the reaper works again."""
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4245
    fs.sessions[BACKEND.internal_port] = 2
    mgr = make_mgr(fs)
    slot = mgr.slots[BACKEND.id]
    slot.router_started = True
    slot.loaded_ts = time.time() - 999
    slot.last_request_ts = time.time() - 99999
    stopped = run(mgr.reap_once())
    assert stopped == []
    assert slot.last_request_ts > time.time() - 5  # bumped by the observer
    assert slot.external_sessions == 2
    # sessions drain and the stamp ages out -> the reap proceeds
    fs.sessions[BACKEND.internal_port] = 0
    slot.last_request_ts = time.time() - 1801
    stopped = run(mgr.reap_once())
    assert stopped == [BACKEND.id]


def test_stop_observation_clears_router_attribution():
    """Conflicts= eviction (or any external stop) ends the router ownership:
    the next state observation clears router_started, so a later external
    re-activation is not reaped."""
    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4246
    mgr = make_mgr(fs)
    slot = mgr.slots[BACKEND.id]
    slot.router_started = True
    assert run(mgr.state(BACKEND)) in ("loaded", "idle")
    assert slot.loaded_ts is not None  # stamped on first loaded observation
    # external stop (Conflicts eviction)
    fs.services[BACKEND.service] = "inactive"
    fs.pids.pop(BACKEND.service, None)
    mgr._state_cache.clear()
    assert run(mgr.state(BACKEND)) == "stopped"
    assert slot.router_started is False
    assert slot.loaded_ts is None
    # external re-activation with a stale stamp must survive the reaper;
    # age the loaded stamp so ONLY the attribution gate protects it
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4347
    mgr._state_cache.clear()
    slot.last_request_ts = time.time() - 99999
    slot.loaded_ts = time.time() - 999
    stopped = run(mgr.reap_once())
    assert stopped == []


def test_ensure_loaded_and_unload_manage_attribution():
    fs = FakeSystem()
    mgr = make_mgr(fs)
    st = run(mgr.ensure_loaded(BACKEND))
    assert st in ("loaded", "idle")
    slot = mgr.slots[BACKEND.id]
    assert slot.router_started is True  # the router issued the start
    assert slot.loaded_ts is not None
    st = run(mgr.unload(BACKEND))
    assert st == "stopped"
    assert slot.router_started is False
    assert slot.loaded_ts is None


def test_config_parses_fresh_load_protection(tmp_path):
    assert RouterCfg().fresh_load_protection_s == 60.0  # default
    p = tmp_path / "c.toml"
    p.write_text(
        '[router]\nbind = "127.0.0.1"\nport = 11450\nfresh_load_protection_s = 90\n'
        '[[backend]]\nid = "m"\nservice = "s.service"\ninternal_port = 1\nexternal_port = 2\n',
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert cfg.fresh_load_protection_s == 90.0


def test_status_exposes_reaper_visibility():
    """fix 5: GET /status carries the reaper heartbeat + last decision, and
    per-model external session counts."""
    from fastapi.testclient import TestClient

    fs = FakeSystem()
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4248
    mgr = make_mgr(fs)
    app = create_app(mgr.cfg, manager=mgr)
    with TestClient(app) as client:
        r = client.get("/status")
        assert r.status_code == 200
        body = r.json()
        assert "reaper_last_tick" in body["router"]  # present; None until first tick
        assert "reaper_last_action" in body["router"]
        assert "external_sessions" in body["models"][BACKEND.id]
        r2 = client.get("/healthz")
        assert r2.status_code == 200
