"""Cloudflare Workers AI client (free daily allocation).

Used for two models that do not fit an 8 GB Mac:
  @cf/moondream/moondream3.1-9B-A2B   - point / detect
  @cf/openai/whisper-large-v3-turbo   - speech to text

Setup (free): create a Cloudflare account, copy the Account ID, create an API
token with the "Workers AI" permission, and put both in .env.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request

from .config import SETTINGS

MOONDREAM = "@cf/moondream/moondream3.1-9B-A2B"
WHISPER = "@cf/openai/whisper-large-v3-turbo"


class CloudflareError(RuntimeError):
    pass


def run(model: str, payload: dict, timeout: float = 60.0) -> dict:
    if not (SETTINGS.cf_account_id and SETTINGS.cf_api_token):
        raise CloudflareError("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in .env")
    url = f"https://api.cloudflare.com/client/v4/accounts/{SETTINGS.cf_account_id}/ai/run/{model}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {SETTINGS.cf_api_token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise CloudflareError(f"{model}: HTTP {e.code}: {e.read()[:300]!r}") from e
    if not body.get("success", True):
        raise CloudflareError(f"{model}: {body.get('errors')}")
    return body.get("result", body)


def jpeg_data_uri(jpeg_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()


def transcribe(audio_bytes: bytes, language: str = "en") -> str:
    result = run(WHISPER, {"audio": base64.b64encode(audio_bytes).decode(), "language": language})
    return (result.get("text") or "").strip()
