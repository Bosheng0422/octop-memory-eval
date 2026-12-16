"""Role-based model specification, environment resolution, and config loading."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROLES = ("extractor", "reader", "judge")
PROVIDERS = ("ollama", "openai-compat", "tencent-tokenhub", "noop")


def validate_base_url(url: str, *, role: str) -> str:
    """Validate an OpenAI-compatible base URL (HTTPS remote or local loopback)."""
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
        prefix = "EVAL_" + role.upper()
        raise ValueError(
            f"Set {prefix}_BASE_URL to an HTTPS API base URL or local gateway"
        )
    return url.rstrip("/")


@dataclass(frozen=True)
class ModelSpec:
    """Immutable, credential-free description of one role's model setup."""

    role: str
    provider: str = "ollama"
    model: str = "qwen3:4b"
    base_url: str | None = None
    api_key_env: str | None = None
    credential_file: str | None = None
    model_heavy: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float = 120.0
    constrain_ids: bool = False
    input_price_per_1m: float = 0.0
    output_price_per_1m: float = 0.0
    reasoning: str = "inherit"

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"Unknown role: {self.role!r}")
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider: {self.provider!r}")
        if self.constrain_ids and self.provider != "ollama":
            raise ValueError(
                "Use ollama for --constrain-ids or choose a supported provider"
            )
        if not isinstance(self.model, str) or not self.model.strip():
            if self.provider != "noop":
                raise ValueError(f"Model name is required for role {self.role!r}")
        if self.reasoning != "inherit":
            if self.role != "extractor":
                raise ValueError(
                    "reasoning overrides are only available for memory extraction"
                )
            from .reasoning import validate_override

            validate_override(
                self.provider, (self.model, self.model_heavy), self.reasoning
            )
        if self.base_url:
            validate_base_url(self.base_url, role=self.role)
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.input_price_per_1m < 0 or self.output_price_per_1m < 0:
            raise ValueError("Token prices must be non-negative")

    @property
    def endpoint_id(self) -> str | None:
        if not self.base_url:
            return None
        return hashlib.sha256(self.base_url.encode("utf-8")).hexdigest()[:16]

    def to_manifest(self) -> dict[str, Any]:
        """Return a sanitized dictionary safe to persist in run manifests."""
        return {
            "role": self.role,
            **({"reasoning": self.reasoning} if self.reasoning != "inherit" else {}),
            "provider": self.provider,
            "model": self.model,
            "model_heavy": self.model_heavy,
            "endpoint_id": self.endpoint_id,
            "api_key_env": self.api_key_env,
            "has_credential_file": bool(self.credential_file),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_seconds": self.timeout_seconds,
            "constrain_ids": self.constrain_ids,
            "input_price_per_1m": self.input_price_per_1m,
            "output_price_per_1m": self.output_price_per_1m,
        }


def load_model_config(path: Path) -> dict[str, dict[str, Any]]:
    """Load per-role model configuration from a TOML or JSON file."""
    config_path = Path(path)
    raw_text = config_path.read_text(encoding="utf-8")
    suffix = config_path.suffix.lower()
    if suffix == ".toml":
        data = tomllib.loads(raw_text)
    elif suffix == ".json":
        data = json.loads(raw_text)
    else:
        raise ValueError(
            f"Unsupported model config format {suffix!r}; use .toml or .json"
        )
    if not isinstance(data, dict):
        raise ValueError("Model config root must be a mapping")
    section = data.get("models", data)
    if not isinstance(section, dict):
        raise ValueError("'models' section must be a mapping")
    parsed: dict[str, dict[str, Any]] = {}
    for role in ROLES:
        block = section.get(role)
        if block is None:
            continue
        if not isinstance(block, dict):
            raise ValueError(f"Model config for {role!r} must be a mapping")
        parsed[role] = dict(block)
    return parsed


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return value


def _coerce_float(value: Any) -> float | None:
    value = _clean(value)
    return None if value is None else float(value)


def _coerce_int(value: Any) -> int | None:
    value = _clean(value)
    return None if value is None else int(value)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off", ""}:
            return False
    return bool(value)


def openai_transport_defaults():
    # Only import the optional dependency when using the Octop extractor.
    from inspect import signature

    from octop_memory.ports.llm import OpenAICompatClient

    params = signature(OpenAICompatClient).parameters
    return {
        key: params[key].default
        for key in ("timeout_seconds", "max_retries", "retry_backoff_seconds")
    }


def resolve_model_spec(
    role: str,
    *,
    overrides: Mapping[str, Any] | None = None,
    file_config: Mapping[str, Mapping[str, Any]] | None = None,
    default_provider: str = "ollama",
    default_model: str = "qwen3:4b",
) -> ModelSpec:
    """Resolve a ModelSpec with precedence: CLI overrides > config file > env > defaults."""
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role!r}")

    prefix = f"EVAL_{role.upper()}_"
    env_map: dict[str, Any] = {
        "provider": os.environ.get(prefix + "PROVIDER"),
        "model": os.environ.get(prefix + "MODEL"),
        "model_heavy": os.environ.get(prefix + "MODEL_HEAVY"),
        "base_url": os.environ.get(prefix + "BASE_URL"),
        "api_key_env": os.environ.get(prefix + "API_KEY_ENV"),
        "credential_file": os.environ.get(prefix + "CREDENTIAL_FILE"),
        "temperature": os.environ.get(prefix + "TEMPERATURE"),
        "reasoning": os.environ.get(prefix + "REASONING"),
        "max_tokens": os.environ.get(prefix + "MAX_TOKENS"),
        "timeout_seconds": os.environ.get(prefix + "TIMEOUT_SECONDS"),
        "input_price_per_1m": os.environ.get(prefix + "INPUT_PRICE_PER_1M"),
        "output_price_per_1m": os.environ.get(prefix + "OUTPUT_PRICE_PER_1M"),
    }
    file_block = dict(file_config.get(role, {})) if file_config else {}
    cli_block = dict(overrides) if overrides else {}

    def pick(field: str, default: Any = None) -> Any:
        for source in (cli_block, file_block, env_map):
            val = _clean(source.get(field))
            if val is not None:
                return val
        return default

    provider = str(pick("provider", default_provider))
    default_m = "" if provider == "noop" else default_model
    model = str(pick("model", default_m))

    default_key_env: str | None = None
    if provider == "openai-compat":
        default_key_env = f"EVAL_{role.upper()}_API_KEY"
    elif provider == "tencent-tokenhub":
        default_key_env = "TOKENHUB_API_KEY"

    timeout = 120.0
    if role == "extractor" and provider == "openai-compat":
        timeout = openai_transport_defaults()["timeout_seconds"]
    constrain_raw = pick("constrain_ids", False)
    return ModelSpec(
        role=role,
        provider=provider,
        model=model,
        base_url=pick("base_url"),
        api_key_env=pick("api_key_env", default_key_env),
        credential_file=pick("credential_file"),
        model_heavy=pick("model_heavy"),
        # Extraction parameters are owned by the installed memory library.
        reasoning=pick("reasoning", "inherit") if role == "extractor" else "inherit",
        temperature=None if role == "extractor" else _coerce_float(pick("temperature")),
        max_tokens=None if role == "extractor" else _coerce_int(pick("max_tokens")),
        timeout_seconds=float(pick("timeout_seconds", timeout)),
        constrain_ids=_coerce_bool(constrain_raw),
        input_price_per_1m=float(pick("input_price_per_1m", 0.0)),
        output_price_per_1m=float(pick("output_price_per_1m", 0.0)),
    )
