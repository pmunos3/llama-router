"""Entry point: python -m router [--config PATH] [--host H] [--port P]."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace

import uvicorn

from .app import create_app
from .config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(prog="llama-router")
    ap.add_argument("--config", default=None, help="default: ~/.config/llama-router/config.toml")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()

    path = a.config or os.path.expanduser("~/.config/llama-router/config.toml")
    cfg = load_config(path)
    if a.host:
        cfg = replace(cfg, bind=a.host)
    if a.port:
        cfg = replace(cfg, port=a.port)

    app = create_app(cfg)
    uvicorn.run(app, host=cfg.bind, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()