"""Separate extraction and judge providers. Local by default, no implicit fallback."""

import hashlib
import os
from urllib.parse import urlsplit

from octop_memory.ports.llm import OpenAICompatClient

from local_model import OllamaClient
from pure_memory.extractor import ConstrainedOllama


def client(role, provider, model, *, schema=None, constrain=False):
    if role not in ("extractor", "judge"):
        raise ValueError("Unknown role")
    if provider == "ollama":
        cls = ConstrainedOllama if constrain else OllamaClient
        return cls(model, json_schema=schema, recover_extraction=role == "extractor")
    if provider != "openai-compat" or constrain:
        raise ValueError(
            "Use ollama for --constrain-ids or choose a supported provider"
        )
    prefix = "EVAL_" + role.upper()
    url = os.environ.get(prefix + "_BASE_URL", "")
    parts = urlsplit(url)
    if (
        not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or not (
            parts.scheme == "https"
            or (
                parts.scheme == "http"
                and parts.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        )
    ):
        raise ValueError(
            f"Set {prefix}_BASE_URL to an HTTPS API base URL or local gateway"
        )
    key = prefix + "_API_KEY"
    if parts.scheme == "https" and not os.environ.get(key):
        raise ValueError(f"Set {key} before using a remote model")
    result = OpenAICompatClient(
        base_url=url, model=model, api_key_env=key, timeout_seconds=120
    )
    result.model = model
    result.endpoint_id = hashlib.sha256(url.encode()).hexdigest()[:16]
    return result
