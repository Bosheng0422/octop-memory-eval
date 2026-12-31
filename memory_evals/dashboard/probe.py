"""User-initiated checks of model credentials and role-specific responses."""

import json
import re
from time import perf_counter

from octop_memory.ports.llm import LLMClientError

from memory_evals.evaluators.judge import SUPPORT_SCHEMA
from memory_evals.providers.ollama import ConstrainedOllama, OllamaClient
from memory_evals.providers.openai_compat import MeteredOpenAICompatClient
from memory_evals.providers.tencent import TencentTokenHubClient

TIMEOUT = 30
PROMPTS = {
    "reader": "For this connection test return only <final_answer> (b).",
    "extractor": 'This is a connection test with no input events. Return only this JSON object: {"candidates":[]}',
    "judge": 'This is a connection test. Return only this JSON object: {"supported":true,"quote":"amber","reason":"exact match"}',
}


def _client(role, cfg, secret):
    # Pass the credential explicitly. Never set process-wide environment variables.
    options = dict(
        model=cfg["model"],
        json_schema=SUPPORT_SCHEMA if role == "judge" else None,
        timeout_seconds=TIMEOUT,
    )
    if cfg["provider"] == "ollama":
        cls = ConstrainedOllama if cfg.get("constrain_ids") else OllamaClient
        return cls(**options, retry=False, native=role == "extractor")
    if cfg["provider"] == "tencent-tokenhub":
        return TencentTokenHubClient(
            **options, api_key=secret, native=role == "extractor"
        )
    return MeteredOpenAICompatClient(
        **options,
        base_url=cfg["base_url"],
        api_key=secret,
        model_heavy=cfg.get("model_heavy"),
        max_retries=0,
    )


def _valid(role, content):
    if role == "reader":
        from memory_evals.evaluators.personamem import parse_choice

        return parse_choice(content) == "(b)"
    result = json.loads(content)
    if not isinstance(result, dict):
        return False
    if role == "extractor":
        return result.get("candidates") == []
    return (
        result.get("supported") is True
        and result.get("quote") == "amber"
        and isinstance(result.get("reason"), str)
    )


def _failure(exc, provider):
    # Never return raw model output, response bodies, headers or exception strings.
    message = str(exc)
    status = re.search(r"\bHTTP(?: Error)? (\d{3})\b", message)
    if status:
        code = status[1]
        hint = {
            "400": "请求被拒绝，请检查模型和 JSON 输出格式支持。",
            "401": "鉴权失败，请检查 API Key。",
            "403": "无访问权限，请检查服务开通状态和模型授权。",
            "404": "找不到模型或接口，请检查模型名称和 API 地址。",
            "422": "接口不接受当前参数，请检查模型是否支持结构化输出。",
            "429": "触发限流或额度不足，请稍后重试。",
        }.get(code, "服务返回错误，请检查服务状态。")
        return f"HTTP {code} · {hint}"
    if isinstance(exc, TimeoutError) or "timed out" in message.lower():
        return f"等待响应超过 {TIMEOUT} 秒，请检查服务或稍后重试。"
    if "Personal Token Plan" in message:
        return "请使用标准 TokenHub API Key，个人套餐密钥不支持该接口。"
    if "token limit" in message:
        return "模型输出超出探测长度限制，请检查推理设置。"
    if isinstance(
        exc, (ValueError, TypeError, AttributeError, IndexError, KeyError)
    ) or any(
        word in message
        for word in ("empty output", "non-JSON", "response shape", "invalid completion")
    ):
        return "接口已响应，但返回内容不符合该角色的格式要求。"
    if provider == "ollama":
        return "Ollama 未正常响应，请检查本机服务及模型是否已安装。"
    return "未收到有效响应，请检查 API 地址、网络代理和模型服务状态。"


def probe_models(role, cfg, secret):
    tiers = ["light"]
    if cfg.get("model_heavy") and cfg["model_heavy"] != cfg["model"]:
        tiers.append("heavy")
    results = []
    for tier in tiers:
        start = perf_counter()
        client = None
        try:
            client = _client(role, cfg, secret)
            extra = {}
            if role == "extractor":
                from octop_memory.ports import llm

                if (
                    hasattr(llm, "policy_for")
                    and getattr(client, "supports_memory_reasoning", None) is True
                ):
                    client.memory_reasoning = cfg.get("reasoning", "inherit")
                    extra["memory_policy"] = llm.policy_for(
                        client, "candidate" if tier == "light" else "page"
                    )
            output = client.call_llm(
                PROMPTS[role],
                tier=tier,
                response_format="text" if role == "reader" else "json",
                max_tokens=128,
                temperature=0,
                **extra,
            )
            ok = _valid(role, output)
            message = "测试响应正常" if ok else "已连接，但模型未按要求返回测试结果。"
        except (
            LLMClientError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ) as exc:
            ok = False
            message = _failure(exc, cfg["provider"])
        policy = getattr(client, "last_reasoning", None)
        usage = getattr(client, "last_usage", None)
        if isinstance(policy, dict):
            status = policy["status"]
            message += {
                "sent": f" 已请求推理档位 {policy['requested']}。",
                "unsupported": " 模型未匹配推理控制参数，沿用服务商默认值。",
                "provider_default": " 已沿用服务商默认推理设置。",
            }[status]
            if isinstance(usage, dict) and usage.get("reasoning_tokens") is not None:
                message += f" 服务商报告推理 {usage['reasoning_tokens']} tokens。"
        results.append(
            dict(
                tier=tier,
                ok=ok,
                message=message,
                elapsed_ms=round((perf_counter() - start) * 1000),
            )
        )
        if not ok:
            break
    return dict(ok=all(r["ok"] for r in results), checks=results)
