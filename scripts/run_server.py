#!/usr/bin/env python3
"""Run the Vera AI Engine HTTP server using uvicorn."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_dotenv_if_present() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)
    except Exception:
        pass


def main() -> None:
    _load_dotenv_if_present()
    import uvicorn

    from vera.config import get_settings

    settings = get_settings()
    host = os.environ.get("VERA_HOST", settings.host)
    port = int(os.environ.get("PORT", os.environ.get("VERA_PORT", str(settings.port))))

    uvicorn.run(
        "vera.app:app",
        host=host,
        port=port,
        log_level=os.environ.get("VERA_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
