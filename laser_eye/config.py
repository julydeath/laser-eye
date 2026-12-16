"""Settings, read from environment variables or a .env file in the repo root."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Tiny .env reader so we need no extra package. Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    # S22 Ultra running the "IP Webcam" app, e.g. http://192.168.1.23:8080
    camera_url: str = os.environ.get("LASER_EYE_CAMERA_URL", "")
    # Moondream's own cloud (free monthly credits) for the moondream finder
    moondream_api_key: str = os.environ.get("MOONDREAM_API_KEY", "")
    # Cloudflare Workers AI (free daily allocation) for Whisper speech-to-text
    cf_account_id: str = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
    cf_api_token: str = os.environ.get("CLOUDFLARE_API_TOKEN", "")
    # Local detector weights (downloaded automatically by ultralytics on first use)
    yoloe_weights: str = os.environ.get("LASER_EYE_YOLOE", "yoloe-26s-seg.pt")
    # Where the memory log and saved frames go
    data_dir: Path = Path(os.environ.get("LASER_EYE_DATA", ROOT / "runs"))
    # Things the memory loop watches for, comma separated
    watchlist: tuple[str, ...] = tuple(
        s.strip()
        for s in os.environ.get(
            "LASER_EYE_WATCHLIST", "car keys,keys,phone,tv remote,wallet,glasses"
        ).split(",")
        if s.strip()
    )


SETTINGS = Settings()
