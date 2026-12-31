"""Forward the installed library's task policy without guessing vendor defaults."""

from __future__ import annotations


def validate_override(provider, models, mode):
    if mode == "inherit":
        return
    from octop_memory.ports import llm

    if mode not in getattr(llm, "REASONING_MODES", ()):
        raise ValueError("当前记忆库不支持该推理配置")
    if mode == "auto":
        return
    for model in models:
        if (
            model
            and llm.request_options(model, mode, ollama=provider == "ollama") is None
        ):
            raise ValueError("所选模型不支持该推理档位，请选择继承或服务商默认")


def supported_modes(config):
    """Offer only controls supported by the installed library and both routes."""
    from octop_memory.ports import llm

    modes = []
    for mode in getattr(llm, "REASONING_MODES", ()):
        try:
            validate_override(
                config["provider"], (config["model"], config.get("model_heavy")), mode
            )
        except ValueError:
            continue
        modes.append(mode)
    return modes


class ReasoningAdapter:
    supports_memory_reasoning = True
    memory_reasoning = "inherit"
    last_reasoning = None

    def reasoning_body(self, model, policy, *, ollama=False):
        self.last_reasoning = None
        if policy is None:
            return {}
        from octop_memory.ports.llm import LLMClientError, request_options

        body = request_options(model, policy.requested, ollama=ollama)
        # Only allowlisted controls come from the library. Do not record model replies.
        self.last_reasoning = {
            "stage": policy.stage,
            "default": policy.default,
            "override": policy.override,
            "requested": policy.requested,
            "status": "unsupported"
            if body is None
            else ("sent" if body else "provider_default"),
            "parameters": body or {},
        }
        if body is None and policy.override not in ("inherit", "auto"):
            raise LLMClientError("unsupported reasoning mode")
        return body or {}
