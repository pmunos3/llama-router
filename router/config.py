"""Config loading for llama-router (TOML via stdlib tomllib)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    """Raised when the config file is missing required keys or malformed."""


@dataclass(frozen=True)
class BackendCfg:
    id: str
    service: str
    internal_port: int
    external_port: int
    internal_host: str = "127.0.0.1"
    model_file: str = ""
    group: str = "heavy"


@dataclass(frozen=True)
class RouterCfg:
    bind: str = "127.0.0.1"
    port: int = 11450
    idle_timeout_s: float = 1800.0
    idle_soft_s: float = 1500.0
    load_timeout_s: float = 300.0
    nvidia_smi_cache_s: float = 4.0
    reaper_interval_s: float = 30.0
    fresh_load_protection_s: float = 60.0
    # router-first cold-load swap policy (manager._evict_rivals)
    cold_swap: bool = True
    evict_drain_s: float = 30.0
    evict_stop_s: float = 30.0
    # /metrics token-rate scraper (v0.4.2): periodically scrape each LOADED
    # backend's Prometheus endpoint over a short-lived socket and republish
    # the counter-delta rate as tokens_sec in /status. Captures direct-bypass
    # and streaming traffic that passthrough timing cannot see.
    metrics_scrape: bool = True
    metrics_scrape_interval_s: float = 5.0
    default_model: str = ""
    backends: tuple[BackendCfg, ...] = ()


def _req(d: dict, key: str, where: str):
    if key not in d or d[key] is None:
        raise ConfigError(f"{where}: missing required key {key!r}")
    return d[key]


def load_config(path: str | Path) -> RouterCfg:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    r = data.get("router") or {}
    bind = str(_req(r, "bind", "[router]"))
    port = int(_req(r, "port", "[router]"))

    backends: list[BackendCfg] = []
    for i, b in enumerate(data.get("backend") or []):
        where = f"[[backend]] #{i}"
        bid = str(_req(b, "id", where))
        svc = str(_req(b, "service", where))
        backends.append(
            BackendCfg(
                id=bid,
                service=svc,
                internal_port=int(_req(b, "internal_port", where)),
                external_port=int(_req(b, "external_port", where)),
                internal_host=str(b.get("internal_host", "127.0.0.1")),
                model_file=str(b.get("model_file", "")),
                group=str(b.get("group", "heavy")),
            )
        )
    if not backends:
        raise ConfigError("config has no [[backend]] entries")
    ids = [b.id for b in backends]
    if len(set(ids)) != len(ids):
        dup = sorted({x for x in ids if ids.count(x) > 1})
        raise ConfigError(f"duplicate backend id(s): {dup}")

    return RouterCfg(
        bind=bind,
        port=port,
        idle_timeout_s=float(r.get("idle_timeout_s", 1800.0)),
        idle_soft_s=float(r.get("idle_soft_s", 1500.0)),
        load_timeout_s=float(r.get("load_timeout_s", 300.0)),
        nvidia_smi_cache_s=float(r.get("nvidia_smi_cache_s", 4.0)),
        reaper_interval_s=float(r.get("reaper_interval_s", 30.0)),
        fresh_load_protection_s=float(r.get("fresh_load_protection_s", 60.0)),
        cold_swap=bool(r.get("cold_swap", True)),
        evict_drain_s=float(r.get("evict_drain_s", 30.0)),
        evict_stop_s=float(r.get("evict_stop_s", 30.0)),
        metrics_scrape=bool(r.get("metrics_scrape", True)),
        metrics_scrape_interval_s=float(r.get("metrics_scrape_interval_s", 5.0)),
        default_model=str(r.get("default_model", "")),
        backends=tuple(backends),
    )