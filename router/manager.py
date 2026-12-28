"""Backend lifecycle manager: systemd state, serialized switching, idle reaping, VRAM.

Owns the model-switch policy for socket-activated llama.cpp backends:
  * state derived from systemd only (activating=loading, active=loaded/idle) —
    a stopped backend's HTTP port is NEVER probed, because a direct request
    would trigger socket activation and defeat the host's idle unload;
  # router-first cold-load swap: under that same lock, Conflicts= rivals
  # are gracefully evicted (bounded in-flight drain, proxy+service stop)
  # before the start, and a failed target is reset-failed first — the
  # 2026-12-25 mid-load TERM victim class cannot recur through the router;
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
# v0.4.2: (host, port) -> Prometheus /metrics body text, or None on any
# failure. Injected for tests; the default opens a short-lived raw socket.
FetchMetrics = Callable[[str, int], Awaitable[str | None]]

STATES = ("stopped", "loading", "loaded", "idle")

# The cumulative predicted-token counter llama.cpp exposes on /metrics when
# started with --metrics (LLAMA_ARG_ENDPOINT_METRICS=1). Deltas between
# scrapes are the true recent decode rate for ALL traffic paths — passthrough,
# streaming, and direct-bypass clients that never touch the router.
METRICS_COUNTER = "llamacpp:tokens_predicted_total"


def parse_predicted_tokens_total(text: str | None) -> float | None:
    """Sum of the predicted-token counter values in a /metrics body.

    Tolerant by design: comment lines skipped, optional {labels} accepted,
    multiple series summed. Returns None when the counter is absent (metrics
    endpoint disabled -> 501 body, or a non-llama.cpp server).
    """
    if not text:
        return None
    total = 0.0
    found = False
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, sep, rest = line.partition(" ")
        if not sep:
            continue
        if name.split("{", 1)[0] != METRICS_COUNTER:
            continue
        try:
            total += float(rest.split()[0])
            found = True
        except (ValueError, IndexError):
            pass
    return total if found else None


async def default_fetch_metrics(host: str, port: int, timeout_s: float = 3.0) -> str | None:
    """GET /metrics over a SHORT-LIVED raw connection. Never raises.

    Deliberately not httpx-pooled: a keep-alive connection would sit in
    ESTABLISHED on the backend internal port, and count_internal_sessions()
    (the reaper's activity signal) counts every established session there —
    a pooled scraper would pin idle models forever (the Dec-19 socket-probe
    bug class). One connect -> request -> read -> close per tick, so the
    window where a reaper tick can observe the connection is milliseconds.
    Handles content-length and chunked bodies; non-200 (e.g. 501 when
    --metrics is off) yields None.
    """
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout_s
        )
    except Exception:
        return None
    try:
        req = (
            f"GET /metrics HTTP/1.1\r\nHost: {host}:{port}\r\n"
            "User-Agent: llama-router metrics-scraper\r\nAccept: */*\r\n"
            "Connection: close\r\n\r\n"
        )
        writer.write(req.encode())
        await writer.drain()
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout_s)
        lines = head.decode(errors="replace").split("\r\n")
        status_parts = lines[0].split()
        if len(status_parts) < 2 or status_parts[1] != "200":
            return None
        meta: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                meta[k.strip().lower()] = v.strip().lower()
        if "chunked" in meta.get("transfer-encoding", ""):
            out = bytearray()
            while True:
                size_line = await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout=timeout_s)
                try:
                    size = int(size_line.strip().split(b";")[0], 16)
                except ValueError:
                    break
                if size == 0:
                    break
                out += await asyncio.wait_for(reader.readexactly(size), timeout=timeout_s)
                await asyncio.wait_for(reader.readexactly(2), timeout=timeout_s)  # CRLF
            return bytes(out).decode(errors="replace")
        cl = meta.get("content-length")
        if cl:
            try:
                body = await asyncio.wait_for(reader.readexactly(int(cl)), timeout=timeout_s)
            except (ValueError, asyncio.IncompleteReadError):
                return None
            return body.decode(errors="replace")
        body = await asyncio.wait_for(reader.read(8 << 20), timeout=timeout_s)
        return body.decode(errors="replace")
    except Exception:
        return None
    finally:
        try:
            writer.close()
        except Exception:
            pass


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
        # passive token-rate stats (v0.4.1): measured on non-streaming
        # passthrough responses; reset with the backend lifecycle.
        "tokens_sec",
        "last_tokens_ts",
        "tokens_total",
        "requests_total",
        # /metrics scraper baseline (v0.4.2): last observed counter value and
        # its wall-clock time. The published rate is the counter delta over
        # the gap between scrapes. Reset with the residency (a backend
        # restart zeroes the counter, so a stale baseline would mint a bogus
        # negative or huge rate).
        "metrics_total",
        "metrics_ts",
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
        # v0.4.1: passive token-rate stats (see extract_token_stats).
        self.tokens_sec: float | None = None
        self.last_tokens_ts: float | None = None
        self.tokens_total = 0
        self.requests_total = 0
        # v0.4.2: /metrics counter baseline (see scrape_once).
        self.metrics_total: float | None = None
        self.metrics_ts: float | None = None


def extract_token_stats(payload: object, elapsed_s: float) -> tuple[float | None, int | None]:
    """Best-effort token-rate extraction from an OpenAI-shaped response body.

    llama.cpp's own ``timings.predicted_per_second`` wins (it excludes the
    server-side queue wait); otherwise fall back to wall-clock
    ``usage.completion_tokens / elapsed_s``. Never raises: stats ride along
    with the passthrough and must not break it. Returns (tokens_sec,
    completion_tokens); either may be None.
    """
    try:
        if not isinstance(payload, dict):
            return None, None
        timings = payload.get("timings")
        pps = timings.get("predicted_per_second") if isinstance(timings, dict) else None
        usage = payload.get("usage")
        ctok: int | None = None
        if isinstance(usage, dict):
            raw = usage.get("completion_tokens")
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
                ctok = int(raw)
        if isinstance(pps, (int, float)) and not isinstance(pps, bool) and pps > 0:
            return float(pps), ctok
        if ctok is not None and elapsed_s > 0:
            return ctok / elapsed_s, ctok
    except Exception:
        pass
    return None, None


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
        fetch_metrics: FetchMetrics | None = None,
    ):
        self.cfg = cfg
        self._run: Runner = runner or default_runner
        self._poll_s = poll_s
        # v0.4.2: /metrics fetcher is injectable for tests; default opens a
        # short-lived raw socket per scrape (never pooled — see the reaper
        # session-count rationale on default_fetch_metrics).
        self._fetch_metrics: FetchMetrics = fetch_metrics or default_fetch_metrics
        self.started_ts = time.time()
        self.slots: dict[str, Slot] = {b.id: Slot() for b in cfg.backends}
        self._switch_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._state_cache: dict[str, tuple[float, dict]] = {}
        self._smi_cache: tuple[float, dict[int, int]] = (0.0, {})
        self._reaper: asyncio.Task | None = None
        self._scraper: asyncio.Task | None = None
        # fix 5 (bugfix handoff): reaper visibility, surfaced via GET /status.
        self.reaper_last_tick: float | None = None
        self.reaper_last_action: dict | None = None
        # v0.4.2: scraper visibility, surfaced via GET /status (same spirit
        # as fix 5 — a silently dead scraper must not look like idle models).
        self.metrics_last_tick: float | None = None
        self.metrics_last_error: str | None = None
        # router-first swap policy: last cold-load eviction, via GET /status.
        self.last_swap: dict | None = None
        # unit dependency cache: service -> (monotonic ts, Conflicts= units,
        # BindsTo= .service partner). Unit files change only via admin edit +
        # daemon-reload, so a 60 s TTL is safe.
        self._deps_cache: dict[str, tuple[float, set[str], str | None]] = {}
        self._deps_ttl_s = 60.0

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
            self._reset_token_stats(slot)  # v0.4.1: rate belongs to the residency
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

    def record_tokens(self, model_id: str, tokens_sec: float, completion_tokens: int | None) -> None:
        """Record a measured passthrough rate (app.py non-stream path, v0.4.1).

        Passive tok/s: only non-streaming responses carry in-band timings/
        usage, and measuring them touches no backend socket beyond the
        passthrough itself (router-first rule). Counters reset with the
        backend lifecycle (unload / observed stop).
        """
        s = self.slots.get(model_id)
        if s is None:
            return
        s.tokens_sec = round(float(tokens_sec), 1)
        s.last_tokens_ts = time.time()
        s.requests_total += 1
        if completion_tokens:
            s.tokens_total += int(completion_tokens)

    def _reset_token_stats(self, slot: Slot) -> None:
        slot.tokens_sec = None
        slot.last_tokens_ts = None
        slot.tokens_total = 0
        slot.requests_total = 0
        # v0.4.2: the counter baseline belongs to the residency too — a
        # backend restart zeroes llamacpp:tokens_predicted_total, and a
        # stale baseline would mint a bogus negative/huge rate on first
        # scrape of the new residency.
        slot.metrics_total = None
        slot.metrics_ts = None

    # ---- /metrics token-rate scraper (v0.4.2) ---------------------------------

    async def start_metrics_scraper(self) -> None:
        if not self.cfg.metrics_scrape:
            return
        if self._scraper is None or self._scraper.done():
            self._scraper = asyncio.create_task(self._scrape_loop())

    async def _scrape_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.cfg.metrics_scrape_interval_s)
                await self.scrape_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # the scraper must never die silently

    async def scrape_once(self) -> list[str]:
        """Scrape every LOADED backend's /metrics once; publish counter-delta
        rates into the existing tokens_sec fields.

        Router-first rule intact: only backends whose systemd state is
        loaded/idle are scraped — a stopped backend's HTTP port is never
        touched (socket activation would wake it). The fetch itself is a
        short-lived raw socket (default_fetch_metrics), so no ESTABLISHED
        connection lingers on the internal port for the reaper's
        count_internal_sessions() activity signal to see.

        Returns the ids that had their rate published this tick.
        """
        published: list[str] = []
        self.metrics_last_tick = time.time()
        self.metrics_last_error = None
        for b in self.cfg.backends:
            slot = self.slots[b.id]
            st = await self.state(b)
            if st not in ("loaded", "idle"):
                continue
            try:
                text = await self._fetch_metrics(b.internal_host, b.internal_port)
            except Exception as e:  # fetcher is contractually never-raises; belt anyway
                self.metrics_last_error = f"{b.id}: {e!r}"
                continue
            total = parse_predicted_tokens_total(text)
            if total is None:
                # metrics disabled (501) or counter absent: drop the baseline
                # so a later re-enable re-primes cleanly; keep any last rate.
                slot.metrics_total = None
                slot.metrics_ts = None
                continue
            now = time.time()
            prev_total, prev_ts = slot.metrics_total, slot.metrics_ts
            slot.metrics_total, slot.metrics_ts = total, now
            if prev_total is None or prev_ts is None:
                continue  # priming scrape: no delta yet
            dt = now - prev_ts
            delta = total - prev_total
            if dt <= 0 or delta < 0:
                continue  # counter reset (backend restarted mid-residency)
            slot.tokens_sec = round(delta / dt, 1)
            slot.last_tokens_ts = now
            # NOTE: tokens_total is deliberately NOT accumulated here — the
            # passthrough recorder already counts the same tokens for router
            # traffic, and double-counting would misreport. The scraper's
            # job is the live RATE (which captures direct-bypass traffic).
            published.append(b.id)
        return published

    # ---- router-first cold-load swap -----------------------------------------

    async def _unit_deps(self, service: str) -> tuple[set[str], str | None]:
        """(Conflicts= units, BindsTo= .service partner), cached for _deps_ttl_s.

        systemd is the source of truth for the swap topology, so the policy
        cannot drift from the unit files (no duplicated config).
        """
        now = time.monotonic()
        hit = self._deps_cache.get(service)
        if hit and now - hit[0] < self._deps_ttl_s:
            return hit[1], hit[2]
        _rc, out = await self._run(
            ["systemctl", "--user", "show", service, "-p", "Conflicts", "-p", "BindsTo"]
        )
        conflicts: set[str] = set()
        binds: str | None = None
        for line in out.splitlines():
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k == "Conflicts":
                conflicts.update(v.split())
            elif k == "BindsTo":
                for tok in v.split():
                    if tok.endswith(".service"):
                        binds = tok
                        break
        self._deps_cache[service] = (now, conflicts, binds)
        return conflicts, binds

    async def conflicts_rivals(self, b: BackendCfg) -> list[BackendCfg]:
        """Backends whose unit lists b.service in Conflicts= (either direction;
        the host units declare it symmetrically, but a one-sided declaration
        still counts as a rivalry)."""
        mine, _ = await self._unit_deps(b.service)
        rivals: list[BackendCfg] = []
        for r in self.cfg.backends:
            if r.id == b.id:
                continue
            theirs, _ = await self._unit_deps(r.service)
            if b.service in theirs or r.service in mine:
                rivals.append(r)
        return rivals

    async def _stop_unit_tree(self, b: BackendCfg) -> None:
        """Stop a backend together with its socket-proxyd partner, if any.

        The proxy holds the external listener; stopping only the backend
        orphans it (dead-port forwarding until its idle exit). With both
        stopped, the socket unit stays listening and the next external
        connection re-activates the chain (socket -> proxy -> Requires= ->
        backend cold load), so eviction and unload are self-healing.
        """
        _conf, binds = await self._unit_deps(b.service)
        units = ([binds] if binds else []) + [b.service]
        await self._run(["systemctl", "--user", "stop", *units])

    async def _evict_rivals(self, b: BackendCfg) -> list[dict]:
        """Gracefully stop Conflicts= rivals BEFORE b is started (the caller
        holds the switch lock). Router-inflight requests on a rival get a
        bounded drain window (evict_drain_s); past it the evict is forced and
        recorded. Direct external traffic is cut — its socket chain self-heals
        on the next connection. Returns [{model, forced}] for last_swap."""
        evicted: list[dict] = []
        for r in await self.conflicts_rivals(b):
            st = await self.raw_state(r)
            if st == "stopped":
                continue  # stopped or failed: holds no VRAM, nothing to evict
            slot = self.slots[r.id]
            deadline = time.monotonic() + self.cfg.evict_drain_s
            while slot.inflight > 0 and time.monotonic() < deadline:
                await asyncio.sleep(self._poll_s)
            forced = slot.inflight > 0
            await self._stop_unit_tree(r)
            self._state_cache.pop(r.service, None)
            settle = time.monotonic() + self.cfg.evict_stop_s
            while time.monotonic() < settle:
                if await self.raw_state(r) == "stopped":
                    break
                await asyncio.sleep(self._poll_s)
            evicted.append({"model": r.id, "forced": forced})
        return evicted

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
                evicted: list[dict] = []
                if self.cfg.cold_swap:
                    # router-first swap: evict Conflicts= rivals BEFORE the
                    # start, under this same lock — deliberate stop-then-start
                    # replaces the Conflicts= race (the 2026-12-25 ping-pong
                    # class, where a mid-load victim was TERM'd and left in
                    # failed state for hours).
                    evicted = await self._evict_rivals(b)
                # Failed units: reset-failed first — the documented recovery
                # path (unit drop-in contract + host practice). A plain start
                # does re-run a failed unit (verified 2026-12-25 with a
                # fail-then-succeed dummy), but the stale failed state can
                # mask results and interact with start limits; clearing it
                # is cheap and exact.
                d = await self._show(b.service)
                if d.get("ActiveState") == "failed":
                    await self._run(["systemctl", "--user", "reset-failed", b.service])
                    self._state_cache.pop(b.service, None)
                # _run returns (rc, stdout) — bind BOTH. Comparing the tuple
                # against 0 was never true (original code: attribution flag
                # never set) and always "!=" (interim patch: flag cleared on
                # every success); it also made ensure_loaded's task.result()
                # check raise LoadError on a successful start.
                rc, _out = await self._run(["systemctl", "--user", "start", b.service])
                if rc != 0:
                    self.slots[b.id].router_started = False  # start failed; own nothing
                if evicted:
                    self.last_swap = {"model": b.id, "evicted": evicted, "ts": time.time()}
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
        # proxy + backend together: leave no orphaned forwarder behind
        # (see _stop_unit_tree for why the backend alone is not enough).
        await self._stop_unit_tree(b)
        self._state_cache.pop(b.service, None)
        slot = self.slots[b.id]
        slot.start_task = None
        slot.router_started = False  # fix 1: ownership ends with the stop
        slot.loaded_ts = None
        self._reset_token_stats(slot)  # v0.4.1: rate belongs to the residency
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
                "tokens_sec": self.slots[b.id].tokens_sec,
                "last_tokens_ts": self.slots[b.id].last_tokens_ts,
                "tokens_total": self.slots[b.id].tokens_total,
                "requests_total": self.slots[b.id].requests_total,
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
        if self._scraper is not None and not self._scraper.done():
            self._scraper.cancel()
        for t in list(self._tasks):
            t.cancel()