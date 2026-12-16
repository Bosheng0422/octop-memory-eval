"""Separate extraction, reader, and judge providers with role-based parameterization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from octop_memory.ports.llm import NoopLLMClient

from memory_evals.providers.ollama import ConstrainedOllama, OllamaClient
from memory_evals.providers.tencent import DEFAULT_TENCENT_MODEL, TencentTokenHubClient

from .config import (
    ModelSpec,
    openai_transport_defaults,
    resolve_model_spec,
    validate_base_url,
)
from .metering import MeteredLLMClient
from .openai_compat import MeteredOpenAICompatClient


def _read_credential_file(path_str: str) -> str:
    cred_path = Path(path_str).expanduser()
    if not cred_path.is_file():
        raise ValueError(f"Credential file not found: {cred_path}")
    key = cred_path.read_bytes().strip().decode("ascii", errors="replace")
    if not key:
        raise ValueError(f"Credential file is empty: {cred_path}")
    return key


def build_client(
    spec: ModelSpec,
    *,
    schema: dict[str, Any] | None = None,
    metered: bool = True,
) -> Any:
    """Construct a role-specific LLMClient from a ModelSpec."""
    native = spec.role == "extractor"
    if spec.provider == "noop":
        inner: Any = NoopLLMClient()
        inner.model = spec.model or "noop"
        return MeteredLLMClient(inner, spec=spec) if metered else inner

    if spec.provider == "ollama":
        cls = ConstrainedOllama if spec.constrain_ids else OllamaClient
        inner = cls(
            spec.model,
            json_schema=schema,
            native=native,
        )
        inner.memory_reasoning = spec.reasoning
        return MeteredLLMClient(inner, spec=spec) if metered else inner

    if spec.provider == "tencent-tokenhub":
        key: str | None = None
        if spec.credential_file:
            key = _read_credential_file(spec.credential_file)
        elif spec.api_key_env:
            key = os.environ.get(spec.api_key_env)
        inner = TencentTokenHubClient(
            model=spec.model or DEFAULT_TENCENT_MODEL,
            api_key=key,
            json_schema=schema,
            native=native,
        )
        inner.memory_reasoning = spec.reasoning
        return MeteredLLMClient(inner, spec=spec) if metered else inner

    if spec.provider == "openai-compat":
        prefix = "EVAL_" + spec.role.upper()
        raw_url = spec.base_url or os.environ.get(prefix + "_BASE_URL", "")
        url = validate_base_url(raw_url, role=spec.role)
        parts = urlsplit(url)
        key_env = spec.api_key_env or (prefix + "_API_KEY")
        explicit_key: str | None = None
        if spec.credential_file:
            explicit_key = _read_credential_file(spec.credential_file)
        elif parts.scheme == "https" and not os.environ.get(key_env):
            raise ValueError(f"Set {key_env} before using a remote model")
        transport = openai_transport_defaults() if native else {}
        transport["timeout_seconds"] = spec.timeout_seconds
        inner = MeteredOpenAICompatClient(
            native=native,
            base_url=url,
            model=spec.model,
            model_heavy=spec.model_heavy,
            api_key=explicit_key,
            api_key_env=key_env,
            json_schema=schema,
            default_temperature=None if native else spec.temperature,
            default_max_tokens=None if native else spec.max_tokens,
            **transport,
        )
        inner.memory_reasoning = spec.reasoning
        return MeteredLLMClient(inner, spec=spec) if metered else inner

    raise ValueError("Use ollama for --constrain-ids or choose a supported provider")


def client(
    role: str,
    provider: str,
    model: str,
    *,
    schema: dict[str, Any] | None = None,
    constrain: bool = False,
    base_url: str | None = None,
    api_key_env: str | None = None,
    credential_file: str | None = None,
    model_heavy: str | None = None,
    metered: bool = True,
) -> Any:
    """Backward-compatible helper to construct a role-specific LLMClient."""
    overrides: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "constrain_ids": constrain,
    }
    if base_url is not None:
        overrides["base_url"] = base_url
    if api_key_env is not None:
        overrides["api_key_env"] = api_key_env
    if credential_file is not None:
        overrides["credential_file"] = credential_file
    if model_heavy is not None:
        overrides["model_heavy"] = model_heavy
    spec = resolve_model_spec(role, overrides=overrides)
    return build_client(spec, schema=schema, metered=metered)
