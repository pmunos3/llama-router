"""FastAPI app: OpenAI-compatible passthrough + /status + /v1/models + admin preload|unload.

Contract (see docs/architecture.md):
  POST /v1/chat/completions | /v1/completions | /v1/embeddings   passthrough (model field routed)
  GET  /v1/models                                                  merged catalog (never activates a backend)
  GET  /status                                                     per-model {state, vram_mb, last_request_ts, tokens_sec, last_tokens_ts, tokens_total, requests_total, pid, port} + reaper/swap visibility
  POST /admin/preload?model=<id>                                   force-load (may block for the cold load)
  POST /admin/unload?model=<id>                                    stop the backend service
  GET  /healthz                                                    liveness
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import __version__
from .config import BackendCfg, RouterCfg
from .manager import BackendManager, LoadError, extract_token_stats


def resolve_model(cfg: RouterCfg, name: str | None) -> BackendCfg | None:
    """Match a requested model name to a backend: id, alias, GGUF filename (± .gguf),
    or systemd service name (± .service). Case-insensitive."""
    if not name or not str(name).strip():
        return None
    n = str(name).strip().lower()
    for b in cfg.backends:
        cands = {
            b.id.lower(),
            b.model_file.lower(),
            b.service.lower(),
        }
        if b.model_file.lower().endswith(".gguf"):
            cands.add(b.model_file.lower()[: -len(".gguf")])
        if b.service.lower().endswith(".service"):
            cands.add(b.service.lower()[: -len(".service")])
        if n in cands:
            return b
    return None


def _err(message: str, typ: str = "server_error", status: int = 500, **extra):
    body = {"error": {"message": message, "type": typ, **extra}}
    return JSONResponse(body, status_code=status)


def create_app(
    cfg: RouterCfg,
    manager: BackendManager | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    mgr = manager or BackendManager(cfg)
    holder: dict = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        holder["client"] = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0),
            transport=transport,
        )
        await mgr.start_reaper()
        await mgr.start_metrics_scraper()
        try:
            yield
        finally:
            await mgr.shutdown()
            await holder["client"].aclose()

    app = FastAPI(
        title="llama-router",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.manager = mgr

    # ---- service info -------------------------------------------------------

    @app.get("/")
    async def root():
        return {
            "service": "llama-router",
            "version": __version__,
            "models": [b.id for b in cfg.backends],
            "endpoints": [
                "POST /v1/chat/completions",
                "POST /v1/completions",
                "POST /v1/embeddings",
                "GET /v1/models",
                "GET /status",
                "POST /admin/preload?model=<id>",
                "POST /admin/unload?model=<id>",
                "GET /healthz",
            ],
        }

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "version": __version__}

    # ---- status / catalog ------------------------------------------------------

    @app.get("/status")
    async def status():
        snap = await mgr.status_snapshot()
        return {
            "router": {
                "version": __version__,
                "uptime_s": round(time.time() - mgr.started_ts, 1),
                "idle_timeout_s": cfg.idle_timeout_s,
                # fix 5 (bugfix handoff): this failure mode must not be silent.
                "reaper_last_tick": mgr.reaper_last_tick,
                "reaper_last_action": mgr.reaper_last_action,
                # v0.4.2: /metrics scraper visibility — a dead scraper must
                # not masquerade as idle models.
                "metrics_last_tick": mgr.metrics_last_tick,
                "metrics_last_error": mgr.metrics_last_error,
                # router-first swap policy: last cold-load eviction, if any.
                "last_swap": mgr.last_swap,
            },
            "models": snap,
        }

    @app.get("/v1/models")
    async def models():
        data = []
        for b in cfg.backends:
            data.append(
                {
                    "id": b.id,
                    "object": "model",
                    "created": int(mgr.started_ts),
                    "owned_by": "llama-router",
                    "meta": {
                        "state": await mgr.state(b),
                        "service": b.service,
                        "external_port": b.external_port,
                        "internal_port": b.internal_port,
                        "model_file": b.model_file,
                        "group": b.group,
                    },
                }
            )
        return {"object": "list", "data": data}

    # ---- admin ------------------------------------------------------------------

    @app.post("/admin/preload")
    async def preload(request: Request):
        mid = request.query_params.get("model", "")
        b = resolve_model(cfg, mid)
        if b is None:
            return _err(f"unknown model {mid!r}", "invalid_request_error", 404,
                        models=[x.id for x in cfg.backends])
        t0 = time.time()
        try:
            await mgr.ensure_loaded(b)
        except LoadError as e:
            return JSONResponse(
                {"ok": False, "model": b.id, "error": str(e), "journal": e.journal},
                status_code=503,
            )
        return {
            "ok": True,
            "model": b.id,
            "state": await mgr.state(b),
            "load_seconds": round(time.time() - t0, 1),
        }

    @app.post("/admin/unload")
    async def unload(request: Request):
        mid = request.query_params.get("model", "")
        b = resolve_model(cfg, mid)
        if b is None:
            return _err(f"unknown model {mid!r}", "invalid_request_error", 404,
                        models=[x.id for x in cfg.backends])
        st = await mgr.unload(b)
        return {"ok": True, "model": b.id, "state": st}

    # ---- OpenAI passthrough -------------------------------------------------------

    async def _passthrough(request: Request, path: str):
        body = await request.body()
        try:
            payload = json.loads(body or b"{}")
            if not isinstance(payload, dict):
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            return _err("request body must be a JSON object", "invalid_request_error", 400)

        name = payload.get("model")
        b = resolve_model(cfg, name)
        if b is None and not (name or "").strip() and cfg.default_model:
            b = resolve_model(cfg, cfg.default_model)
        if b is None:
            return _err(
                f"unknown or missing model {name!r}",
                "invalid_request_error",
                404,
                models=[x.id for x in cfg.backends],
            )

        try:
            await mgr.ensure_loaded(b)
        except LoadError as e:
            return _err(str(e), "server_error", 503, journal=e.journal[-400:])

        mgr.touch(b.id)
        slot = mgr.slots[b.id]
        slot.inflight += 1

        payload["model"] = b.id  # rewrite to the alias the backend knows
        out_body = json.dumps(payload).encode()
        url = f"http://{b.internal_host}:{b.internal_port}{path}"
        headers = {"content-type": "application/json"}
        stream = bool(payload.get("stream", False))
        client: httpx.AsyncClient = holder["client"]

        try:
            if stream:
                req = client.build_request("POST", url, content=out_body, headers=headers)
                r = await client.send(req, stream=True)

                async def gen():
                    try:
                        async for chunk in r.aiter_bytes():
                            yield chunk
                    finally:
                        slot.inflight -= 1
                        # fix 4 (bugfix handoff): close outside this task
                        # cancellation scope so a mid-stream client disconnect
                        # cannot leak CLOSE_WAIT sockets on the backend port.
                        mgr.schedule_close(r)

                return StreamingResponse(
                    gen(),
                    status_code=r.status_code,
                    media_type=r.headers.get("content-type", "text/event-stream"),
                    headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
                )
            t0 = time.time()
            r = await client.post(url, content=out_body, headers=headers)
            slot.inflight -= 1
            # passive tok/s (v0.4.1): non-streaming responses carry in-band
            # timings/usage; measuring them touches no backend socket beyond
            # this passthrough (router-first rule). Best-effort: stats never
            # break the response they ride on. Streaming is NOT measured (no
            # usage accounting without stream_options.include_usage).
            try:
                if r.status_code == 200 and "json" in (r.headers.get("content-type") or ""):
                    tps, ctok = extract_token_stats(r.json(), time.time() - t0)
                    if tps is not None:
                        mgr.record_tokens(b.id, tps, ctok)
            except Exception:
                pass
            return Response(
                content=r.content,
                status_code=r.status_code,
                media_type=r.headers.get("content-type", "application/json"),
            )
        except httpx.HTTPError as e:
            slot.inflight -= 1
            return _err(f"backend {b.id} unreachable: {e}", "server_error", 502)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await _passthrough(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await _passthrough(request, "/v1/completions")

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        return await _passthrough(request, "/v1/embeddings")

    return app