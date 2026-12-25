"""Backend lifecycle manager: systemd state, serialized switching, idle reaping, VRAM.

Owns the model-switch policy for socket-activated llama.cpp backends:
  * state derived from systemd only (activating=loading, active=loaded/idle) —
    a stopped backend's HTTP port is NEVER probed, because a direct request
    would trigger socket activation and defeat the host's idle unload;
  * serialized cold loads: one `systemctl --user start` at a time, so two
    simultaneous requests for different exclusive models cannot ping-pong
    the Conflicts= pair (the 2026-12-24 incident class);
  * idle reaping ONLY for backends the router itself started (bugfix handoff
    fix 1): externally socket-activated backends are never reaped; established
    sessions on a backend internal port count as activity (fix 2), and a
    freshly loaded backend is protected for fresh_load_protection_s (fix 3);
  * VRAM attribution via nvidia-smi compute-apps mapped to service MainPID.

The `runner` callable (argv -> (rc, stdout)) is injectable for tests; the
default shells out to the real tools.
"""

from __future__ import annotations

import asyncio
import csv
import io
import time
from typing import Awaitable, Callable

from .config import BackendCfg, RouterCfg

Runner = Callable[[list[str]], Awaitable[tuple[int, str]]]

STATES = ("stopped", "loading", "loaded", "idle")


class LoadError(RuntimeError):
    """A backend failed to load (start rc != 0, timeout, or died mid-load)."""

    def __init__(self, message: str, journal: str = ""):
        super().__init__(message)
        self.journal = journal


class Slot:
    __slots__ = (
        "start_task",
        "last_request_ts",
        "inflight",
        "router_started",
        "loaded_ts",
        "external_sessions",
    )

    def __init__(self) -> None:
        self.start_task: asyncio.Task | None = None
        self.last_request_ts: float | None = None
        self.inflight = 0
        # fix 1 (bugfix handoff): attribution. Set when the ROUTER issued
        # systemctl start for this backend; cleared when a stopped state is
        # observed or on unload. The reaper only touches backends it owns.
        self.router_started = False
        # fix 3: when the backend last finished loading (fresh-load window).
        self.loaded_ts: float | None = None
        # fix 2/5: established TCP sessions on the internal port, last seen.
        self.external_sessions = 0


async def default_runner(argv: list[str]) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, _err = await proc.communicate()
    return proc.returncode or 0, out.decode(errors="replace")


class BackendManager:
    def __init__(
        self,
        cfg: RouterCfg,
        runner: Runner | None = None,
        poll_s: float = 1.5,
    ):
        self.cfg = cfg
        self._run: Runner = runner or default_runner
        self._poll_s = poll_s
        self.started_ts = time.time()
        self.slots: dict[str, Slot] = {b.id: Slot() for b in cfg.backends}
        self._switch_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._state_cache: dict[str, tuple[float, dict]] = {}
        self._smi_cache: tuple[float, dict[int, int]] = (0.0, {})
        self._reaper: asyncio.Task | None = None
        # fix 5 (bugfix handoff): reaper visibility, surfaced via GET /status.
        self.reaper_last_tick: float | None = None
        self.reaper_last_action: dict | None = None

    # ---- systemd state ----------------------------------------------------

    async def _show(self, service: str) -> dict:
        now = time.monotonic()
        cached = self._state_cache.get(service)
        if cached and now - cached[0] < 0.75:
            return cached[1]
        rc, out = await self._run(
            ["systemctl", "--user", "show", service, "-p", "ActiveState", "-p", "SubState", "-p", "MainPID"]
        )
        d: dict[str, str] = {}
        if rc == 0:
            for line in out.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    d[k.strip()] = v.strip()
        self._state_cache[service] = (now, d)
        return d

    async def raw_state(self, b: BackendCfg) -> str:
        d = await self._show(b.service)
        act = d.get("ActiveState", "inactive")
        if act in ("activating", "reloading"):
            return "loading"
        if act == "active":
            return "loaded"
        return "stopped"  # inactive / failed / dead

    async def state(self, b: BackendCfg) -> str:
        st = await self.raw_state(b)
        slot = self.slots[b.id]
        # Attribution / fresh-load tracking (bugfix handoff fixes 1+3).
        # Observing "stopped" ends the router ownership (Conflicts= eviction
        # or a manual stop included); the first observation of "loaded"
        # stamps the start of the fresh-load protection window.
        if st == "stopped":
            slot.router_started = False
            slot.loaded_ts = None
        elif st == "loaded" and slot.loaded_ts is None:
            slot.loaded_ts = time.time()
        if st == "loaded":
            lr = slot.last_request_ts
            if lr is not None and time.time() - lr > self.cfg.idle_soft_s:
                return "idle"
        return st

    async def main_pid(self, b: BackendCfg) -> int | None:
        d = await self._show(b.service)
        try:
            pid = int(d.get("MainPID", "0") or 0)
        except ValueError:
            return None
        return pid or None

    # ---- request tracking ---------------------------------------------------

    def touch(self, model_id: str) -> None:
        s = self.slots.get(model_id)
        if s is not None:
            s.last_request_ts = time.time()

    # ---- load / unload ------------------------------------------------------

    async def _journal_tail(self, b: BackendCfg, n: int = 8) -> str:
        _rc, out = await self._run(
            ["journalctl", "--user", "-u", b.service, "-n", str(n), "--no-pager", "-o", "cat"]
        )
        return out.strip()[-600:]

    def _spawn_start(self, b: BackendCfg) -> asyncio.Task:
        """Start the backend exactly once, serialized against other models' starts.

        The task is held with a strong reference and is independent of any
        request task: a client disconnecting mid-load does not abort the
        systemd start job (the job lives in systemd's queue regardless).
        """
        slot = self.slots[b.id]
        if slot.start_task is not None and not slot.start_task.done():
            return slot.start_task
        # fix 1 (bugfix handoff): claim ownership SYNCHRONOUSLY at spawn time.
        # The start task can be descheduled long after ensure_loaded() has
        # observed "loaded" (the service flips active before the task resumes),
        # so deferring the flag into the task left a window where a loaded,
        # router-started backend was unattributed. _load() relinquishes the
        # claim below when the router turns out not to own the start.
        slot.router_started = True

        async def _load() -> int:
            async with self._switch_lock:
                st = await self.raw_state(b)
                if st != "stopped":
                    self.slots[b.id].router_started = False  # not our start
                    return 0  # a socket activation or an earlier request got there first
                # _run returns (rc, stdout) — bind BOTH. Comparing the tuple
                # against 0 was never true (original code: attribution flag
                # never set) and always "!=" (interim patch: flag cleared on
                # every success); it also made ensure_loaded's task.result()
                # check raise LoadError on a successful start.
                rc, _out = await self._run(["systemctl", "--user", "start", b.service])
                if rc != 0:
                    self.slots[b.id].router_started = False  # start failed; own nothing
                return rc

        slot.start_task = asyncio.create_task(_load())
        self._tasks.add(slot.start_task)
        slot.start_task.add_done_callback(self._tasks.discard)
        return slot.start_task

    async def ensure_loaded(self, b: BackendCfg, timeout: float | None = None) -> str:
        """Block until the backend is serving (or raise LoadError). Returns final state."""
        timeout = float(timeout if timeout is not None else self.cfg.load_timeout_s)
        st = await self.state(b)
        if st in ("loaded", "idle"):
            return st
        if st == "stopped":
            self._spawn_start(b)
            st = "loading"
        slot = self.slots[b.id]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            await asyncio.sleep(self._poll_s)
            st = await self.state(b)
            if st in ("loaded", "idle"):
                return st
            task = slot.start_task
            if task is not None and task.done():
                if not task.cancelled():
                    rc = task.result()
                    if rc != 0:
                        raise LoadError(f"{b.id}: systemctl start failed rc={rc}", await self._journal_tail(b))
            if st == "stopped" and (task is None or task.done()):
                raise LoadError(f"{b.id}: backend stopped during load", await self._journal_tail(b))
        raise LoadError(f"{b.id}: load timed out after {timeout:.0f}s", await self._journal_tail(b))

    async def unload(self, b: BackendCfg) -> str:
        await self._run(["systemctl", "--user", "stop", b.service])
        self._state_cache.pop(b.service, None)
        slot = self.slots[b.id]
        slot.start_task = None
        slot.router_started = False  # fix 1: ownership ends with the stop
        slot.loaded_ts = None
        return await self.state(b)

    # ---- external traffic + cancellation-safe close -------------------------

    async def count_internal_sessions(self, b: BackendCfg) -> int:
        """Established TCP sessions whose local port is this backend internal
        port (bugfix handoff fix 2).

        Captures socket-proxyd-forwarded traffic (clients hitting the external
        port directly) and the router own passthrough connections alike, so
        the idle view matches reality. A stopped backend has no listener and
        therefore counts zero.
        """
        # -H suppresses the header row. Without it the header
        # ("Recv-Q Send-Q Local Address:Port Peer Address:Port") survived the
        # startswith("State") filter and counted as one phantom session forever,
        # pinning last_request_ts and disabling idle unload entirely.
        _rc, out = await self._run(
            ["ss", "-Htn", "state", "established", "sport = :" + str(b.internal_port)]
        )
        rows = [ln for ln in out.splitlines() if ln.strip()]
        return len(rows)

    def schedule_close(self, resp) -> None:
        """Close an httpx response outside the current task cancellation
        scope (bugfix handoff fix 4).

        When a client disconnects mid-stream, Starlette cancels the response
        task; an inline await of resp.aclose() would be cancelled too and the
        socket would linger in CLOSE_WAIT. Run the close as an independent,
        strongly-referenced task instead.
        """
        async def _close() -> None:
            try:
                await resp.aclose()
            except Exception:
                pass

        t = asyncio.create_task(_close())
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    # ---- VRAM ---------------------------------------------------------------

    async def vram_map(self) -> dict[int, int]:
        """pid -> used VRAM in MiB, from nvidia-smi compute apps (cached)."""
        now = time.monotonic()
        if now - self._smi_cache[0] < self.cfg.nvidia_smi_cache_s:
            return self._smi_cache[1]
        _rc, out = await self._run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
        )
        m: dict[int, int] = {}
        for row in csv.reader(io.StringIO(out)):
            if len(row) >= 2:
                try:
                    m[int(row[0].strip())] = int(float(row[1].strip()))
                except ValueError:
                    continue
        self._smi_cache = (now, m)
        return m

    # ---- status -------------------------------------------------------------

    async def status_snapshot(self) -> dict:
        vmap = await self.vram_map()
        out: dict[str, dict] = {}
        for b in self.cfg.backends:
            pid = await self.main_pid(b)
            st = await self.state(b)
            out[b.id] = {
                "state": st,
                "vram_mb": vmap.get(pid) if pid else None,
                "last_request_ts": self.slots[b.id].last_request_ts,
                "external_sessions": self.slots[b.id].external_sessions,
                "pid": pid,
                "port": b.external_port,
                "internal_port": b.internal_port,
                "service": b.service,
                "model_file": b.model_file,
                "group": b.group,
            }
        return out

    # ---- idle reaper ----------------------------------------------------------

    async def start_reaper(self) -> None:
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap_loop())

    def _note_reap(self, b: BackendCfg, action: str, reason: str) -> None:
        """fix 5 (bugfix handoff): make every reap decision visible via GET /status."""
        self.reaper_last_action = {
            "model": b.id,
            "action": action,
            "reason": reason,
            "ts": time.time(),
        }

    async def reap_once(self) -> list[str]:
        """Stop backends idle beyond idle_timeout_s, but ONLY ones the router
        itself started (fix 1), refreshing the activity stamp from established
        internal-port sessions first (fix 2), and skipping anything that
        finished loading within fresh_load_protection_s (fix 3).

        Returns stopped ids.
        """
        stopped: list[str] = []
        now = time.time()
        self.reaper_last_tick = now
        for b in self.cfg.backends:
            slot = self.slots[b.id]
            n = await self.count_internal_sessions(b)
            slot.external_sessions = n
            if n > 0:
                slot.last_request_ts = now  # fix 2: external traffic is activity
            st = await self.state(b)
            if st not in ("loaded", "idle"):
                continue
            lr = slot.last_request_ts
            overdue = lr is not None and now - lr > self.cfg.idle_timeout_s
            if not slot.router_started:
                if overdue:
                    # Would have been stopped under the old policy; now protected.
                    self._note_reap(b, "protect", "not router-started (external activation)")
                continue
            if (
                slot.loaded_ts is not None
                and now - slot.loaded_ts < self.cfg.fresh_load_protection_s
            ):
                self._note_reap(b, "protect", "fresh-load window")
                continue
            if overdue:
                await self.unload(b)
                stopped.append(b.id)
                self._note_reap(
                    b,
                    "stop",
                    "idle " + str(int(now - lr)) + "s > " + str(int(self.cfg.idle_timeout_s)) + "s",
                )
        return stopped

    async def _reap_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.cfg.reaper_interval_s)
                await self.reap_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # the reaper must never die silently

    async def shutdown(self) -> None:
        if self._reaper is not None and not self._reaper.done():
            self._reaper.cancel()
        for t in list(self._tasks):
            t.cancel()