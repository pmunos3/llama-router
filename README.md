# llama-router

Policy router for multiple llama.cpp backends sharing one host. It owns
model load/unload policy so backends can be swapped on demand without
racing systemd socket activation or an idle reaper.

## Why

Each backend is a systemd user service fronted by a socket-activated
proxy on an *external* port. Clients may talk either through the router
or directly to an external port. A naive idle reaper kills backends that
were activated externally but never seen by the router — mid-stream.
This router solves that with ownership attribution and real session
observation.

## Architecture

- `:11450` — router (FastAPI/uvicorn), OpenAI-compatible passthrough
- external ports (e.g. `:11436/:11440/:11441`) — systemd
  socket-activated (`systemd-socket-proxyd`); first connection triggers
  the backend load
- internal ports (e.g. `:11437/:11442/:11443`) — direct backend HTTP;
  the router always talks to these, so its own polling never activates
  a backend behind socket activation

Reaper policy, per backend:

1. Only backends the router itself started are eligible for idle stop
   (attribution is claimed synchronously at start and relinquished when
   the start is lost to a socket activation or fails).
2. Established TCP sessions on the internal port count as traffic, even
   when they never pass through the router.
3. Fresh loads get a protection window (`fresh_load_protection_s`).
4. Client disconnects close upstream streams outside the cancelled task
   scope, so mid-stream cancels do not leak CLOSE_WAIT sockets.
5. `GET /status` exposes reaper telemetry (`reaper_last_tick`,
   `reaper_last_action`, per-model `external_sessions`).

Cold-load swap policy (router-first, `cold_swap = true` by default):

1. Rivals come from the unit files' `Conflicts=` — systemd is the source
   of truth, queried and cached, so the policy cannot drift from the units.
2. A cold load of X gracefully evicts loaded `Conflicts=` rivals under the
   switch lock BEFORE `systemctl start X`: router-inflight requests on a
   rival get a bounded drain window (`evict_drain_s`, then a forced evict
   is recorded), and the rival's proxy + service are stopped together
   (bounded by `evict_stop_s`). Deliberate stop-then-start replaces the
   Conflicts= race that ping-ponged mid-load victims on 2026-12-25.
3. Stopping the proxy partner matters: it holds the external listener;
   stopping only the backend orphans it (dead-port forwarding until its
   idle exit). With both stopped, the socket unit's self-heal chain stays
   intact — the next external connection re-activates proxy → backend.
4. A failed target unit is `reset-failed` before start — the documented
   recovery path for conflict victims. (A plain start does re-run failed
   units — verified 2026-12-25 with a fail-then-succeed dummy — but
   clearing the stale state first is exact and avoids start-limit
   interactions.)
5. Every swap is visible: `GET /status` carries `last_swap`
   (`{model, evicted: [{model, forced}], ts}`).

Direct external traffic on a rival is cut on eviction (its socket chain
self-heals on the next connection); router-routed demand for both models
serializes deterministically through the lock instead of ping-ponging.

Convention: route multi-model demand through `:11450`. Direct external
triggers bypass the swap policy — fine for a single model, but two
rivals triggered simultaneously still race at the systemd level
(`Conflicts=` resolves it, potentially TERM'ing a mid-load victim).

## API

| Route | Method | Notes |
|---|---|---|
| `/v1/chat/completions` | POST | passthrough, streaming-safe |
| `/v1/completions` | POST | passthrough |
| `/v1/embeddings` | POST | passthrough |
| `/v1/models` | GET | aggregated backend models |
| `/status` | GET | per-backend state + reaper telemetry |
| `/admin/preload?model=` | POST | load a backend, wait until serving |
| `/admin/unload?model=` | POST | stop a backend |
| `/healthz` | GET | liveness |

## Configuration

`~/.config/llama-router/config.toml`:

```toml
[router]
bind = "127.0.0.1"
port = 11450
idle_timeout_s = 1800
idle_soft_s = 1500
load_timeout_s = 300
reaper_interval_s = 30
fresh_load_protection_s = 60
cold_swap = true           # router-first cold-load eviction (default)
evict_drain_s = 30         # bounded drain wait for a rival's in-flight router requests
evict_stop_s = 30          # bounded wait for a rival's stop job to settle

[[backend]]
id = "example-model"
service = "llama-server-example.service"
internal_port = 11443
external_port = 11441
model_file = "/mnt/data/models/example.gguf"
```

## Development

```bash
uv sync --extra dev
uv run pytest tests/ -v
```

## Smoke test (live host)

```bash
bash scripts/smoke.sh
```

Preloads a model through the router, streams a completion, cancels it
mid-way, then verifies for 90 s that the backend is NOT stopped by the
reaper, that no CLOSE_WAIT sockets leak on backend ports, and that
`/status` exposes reaper telemetry. Prints `SMOKE OK` on success.
Override the target with `LLAMA_ROUTER_URL`, `SMOKE_MODEL`, `SMOKE_SVC`,
`SMOKE_INT_PORT`.

## Deployment

systemd **user** units (linger enabled):

- `llama-router.service` — `.venv/bin/python -m router --config ...`
- backend units carry hardening drop-ins: `StartLimitIntervalSec=0`
  (socket trigger-limit deaths) and `Restart=no` (Conflicts=
  ping-pong guard)

After changes: `systemctl --user restart llama-router`, then re-run the
smoke test.

## Relationship to inference-atlas

llama-router is a standalone service; it has no code dependency on
[inference-atlas](https://github.com/pmunos3/inference-atlas), a hardware +
inference visualization dashboard. Atlas optionally consumes the router's
HTTP contract (`GET /status`, `POST /admin/preload|unload`) when its
`[llama_router]` config section points at a running router; with the
section unset, atlas probes llama.cpp backends directly and falls back
gracefully if the router is unreachable. The two repositories version,
build, and release independently — the coupling is the runtime contract
only, never a package or build dependency in either direction.

## License

MIT — see [LICENSE](LICENSE).