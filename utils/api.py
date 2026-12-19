import os

import httpx
from openai import OpenAI


def resolve_api_key(explicit_key: str | None = None) -> str:
    """Return an explicit key, OPENAI_API_KEY, or a local-server placeholder."""
    return explicit_key or os.getenv("OPENAI_API_KEY") or "EMPTY"


def create_client(base_url: str, api_key: str | None = None, timeout: float = 300) -> OpenAI:
    return OpenAI(
        base_url=base_url,
        api_key=resolve_api_key(api_key),
        timeout=timeout,
        http_client=httpx.Client(trust_env=False, timeout=timeout),
    )
