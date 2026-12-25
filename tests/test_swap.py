"""Router-first cold-load swap policy tests.

The deliberate stop-then-start eviction that replaces the Conflicts= race
(the 2026-12-25 ping-pong class, where a mid-load victim was TERM'd and
left failed for hours):

  * a cold load stops Conflicts= rivals (proxy + service) BEFORE starting;
  * rival detection reads systemd's Conflicts= in either direction;
  * failed targets are reset-failed before start (documented recovery);
  * router-inflight requests on a rival get a bounded drain window, then a
    forced (recorded) evict;
  * cold_swap=False restores the legacy start-only behavior;
  * unload tears down the proxy partner too (no orphaned forwarder).

Run:  env -u PYTHONPATH -u PYTHONHOME .venv/bin/python -m pytest tests/ -q
"""

from __future__ import annotations

import asyncio

from router.config import RouterCfg, load_config

from test_reaper import BACKEND, OTHER, FakeSystem, make_mgr, run

QWEN4_PROXY = "llama-server-qwen4-35b-proxy.service"
QWEN38_PROXY = "llama-server-qwen38-proxy.service"


def rival_setup(fs: FakeSystem) -> None:
    """Mirror the host unit files: mutual Conflicts= + BindsTo= proxy partners."""
    fs.conflicts[BACKEND.service] = "shutdown.target " + OTHER.service
    fs.conflicts[OTHER.service] = "shutdown.target " + BACKEND.service
    fs.binds[BACKEND.service] = QWEN4_PROXY
    fs.binds[OTHER.service] = QWEN38_PROXY


def cmd_indices(fs: FakeSystem, verb: str, svc: str) -> list[int]:
    head = ["systemctl", "--user", verb]
    return [i for i, c in enumerate(fs.commands) if c[:3] == head and svc in c]


def test_cold_load_evicts_conflicts_rival_before_start():
    fs = FakeSystem()
    rival_setup(fs)
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4242
    mgr = make_mgr(fs)
    st = run(mgr.ensure_loaded(OTHER))
    assert st in ("loaded", "idle")
    # rival (proxy + service) stopped BEFORE the target started
    stop_i = cmd_indices(fs, "stop", BACKEND.service)
    start_i = cmd_indices(fs, "start", OTHER.service)
    assert stop_i and start_i and max(stop_i) < min(start_i)
    assert QWEN4_PROXY in fs.commands[stop_i[0]]  # proxy torn down with the backend
    assert fs.services[BACKEND.service] == "inactive"
    assert fs.services[OTHER.service] == "active"
    assert mgr.last_swap is not None
    assert mgr.last_swap["model"] == OTHER.id
    assert mgr.last_swap["evicted"] == [{"model": BACKEND.id, "forced": False}]


def test_no_conflicts_means_no_eviction():
    """llama3.2-3b case: a unit without Conflicts= coexists — never evicted."""
    fs = FakeSystem()  # no Conflicts= configured
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4243
    mgr = make_mgr(fs)
    st = run(mgr.ensure_loaded(OTHER))
    assert st in ("loaded", "idle")
    assert fs.services[BACKEND.service] == "active"  # untouched
    assert not cmd_indices(fs, "stop", BACKEND.service)
    assert mgr.last_swap is None


def test_rival_detection_honors_either_direction():
    fs = FakeSystem()
    fs.conflicts[OTHER.service] = BACKEND.service  # one-sided declaration
    mgr = make_mgr(fs)
    assert [r.id for r in run(mgr.conflicts_rivals(OTHER))] == [BACKEND.id]
    # the reverse reading sees the same rivalry (symmetric topology)
    assert [r.id for r in run(mgr.conflicts_rivals(BACKEND))] == [OTHER.id]


def test_failed_target_is_reset_failed_before_start():
    fs = FakeSystem()
    rival_setup(fs)
    fs.services[OTHER.service] = "failed"  # conflict-victim residue
    mgr = make_mgr(fs)
    st = run(mgr.ensure_loaded(OTHER))
    assert st in ("loaded", "idle")
    assert fs.reset_failed == [OTHER.service]
    rf_i = cmd_indices(fs, "reset-failed", OTHER.service)
    start_i = cmd_indices(fs, "start", OTHER.service)
    assert rf_i and start_i and rf_i[0] < start_i[0]


def test_drain_waits_for_rival_inflight_then_proceeds():
    fs = FakeSystem()
    rival_setup(fs)
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4244
    mgr = make_mgr(fs, evict_drain_s=0.5)
    mgr.slots[BACKEND.id].inflight = 1

    async def scenario() -> str:
        t = asyncio.create_task(mgr.ensure_loaded(OTHER))
        await asyncio.sleep(0.1)  # drain window still open
        assert not cmd_indices(fs, "stop", BACKEND.service), "evicted while inflight"
        mgr.slots[BACKEND.id].inflight = 0
        return await asyncio.wait_for(t, timeout=5)

    st = run(scenario())
    assert st in ("loaded", "idle")
    assert cmd_indices(fs, "stop", BACKEND.service)  # evicted once drained


def test_drain_timeout_forces_recorded_evict():
    fs = FakeSystem()
    rival_setup(fs)
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4245
    mgr = make_mgr(fs, evict_drain_s=0.05)
    mgr.slots[BACKEND.id].inflight = 1  # never drains within the window

    st = run(mgr.ensure_loaded(OTHER))
    assert st in ("loaded", "idle")
    assert fs.services[BACKEND.service] == "inactive"
    assert mgr.last_swap["evicted"] == [{"model": BACKEND.id, "forced": True}]


def test_cold_swap_disabled_keeps_rival():
    fs = FakeSystem()
    rival_setup(fs)
    fs.services[BACKEND.service] = "active"
    fs.pids[BACKEND.service] = 4246
    mgr = make_mgr(fs, cold_swap=False)
    st = run(mgr.ensure_loaded(OTHER))
    assert st in ("loaded", "idle")
    assert fs.services[BACKEND.service] == "active"  # legacy: no eviction
    assert mgr.last_swap is None


def test_unload_stops_proxy_partner_too():
    fs = FakeSystem()
    rival_setup(fs)
    fs.services[OTHER.service] = "active"
    fs.pids[OTHER.service] = 4247
    mgr = make_mgr(fs)
    st = run(mgr.unload(OTHER))
    assert st == "stopped"
    stops = [c for c in fs.commands if c[:3] == ["systemctl", "--user", "stop"]]
    assert stops and QWEN38_PROXY in stops[0] and OTHER.service in stops[0]


def test_config_parses_swap_knobs(tmp_path):
    assert RouterCfg().cold_swap is True  # default
    assert RouterCfg().evict_drain_s == 30.0
    p = tmp_path / "c.toml"
    p.write_text(
        '[router]\nbind = "127.0.0.1"\nport = 11450\n'
        "cold_swap = false\nevict_drain_s = 5\nevict_stop_s = 7\n"
        '[[backend]]\nid = "m"\nservice = "s.service"\ninternal_port = 1\nexternal_port = 2\n',
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert cfg.cold_swap is False
    assert cfg.evict_drain_s == 5.0
    assert cfg.evict_stop_s == 7.0