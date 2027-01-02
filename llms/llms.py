"""Role-aware routing shared by inference, offline construction and resume checks."""
import asyncio
import hashlib
import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
_clients = {}
_MODEL_PATHS = {
    name: "/path/to/models/" + name
    for name in ("Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct",
                 "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")
}
_LOCAL_BUDGETS = {
    "base": ("BASE", 16384), "plan": ("PLAN", 12000),
    "gen": ("GEN_SEGMENT", 1200), "filter": ("FILTER", 1200),
}


class ModelConfigError(ValueError):
    """A deterministic routing error. Never turn this into an empty model response."""


@dataclass(frozen=True)
class ModelRoute:
    role: str
    requested: str
    served: str
    endpoint: str = field(repr=False)
    api_key: str = field(repr=False)
    max_tokens: int
    temperature: float
    top_p: Optional[float]


def _is_planning_prompt(prompt):
    if "your task is to" in prompt:
        return True
    if "revise this floor plan" in prompt or "revise this block plan" in prompt:
        return True
    return "Create a precise" in prompt and "plan" in prompt.lower()


def resolve_route(model, role, *, inferred=False):
    """Validate just this role before a cache read or an API request."""
    if role not in _LOCAL_BUDGETS:
        raise ModelConfigError(f"Unknown model role {role!r}")
    if not isinstance(model, str) or not model.strip():
        raise ModelConfigError(f"Missing model for {role}")
    if model == "gpt-4o-mini":
        served = model
        endpoint = os.getenv("GPT4O_BASE_URL", "")
        key = os.getenv("GPT4O_API_KEY", "")
        default = {"gen": "4000", "plan": "20000", "filter": "1200",
                   "base": os.getenv("GPT4O_GEN_MAX_TOKENS", "4000")}[role]
        budget_name = f"GPT4O_{role.upper()}_MAX_TOKENS"
        temp = os.getenv("GPT4O_TEMPERATURE", "0.7")
        top_p = None
    else:
        prefix = "LOOPWEAVER_" + role.upper()
        endpoint = os.getenv(prefix + "_API_BASE",
                             os.getenv("LOOPWEAVER_API_BASE", "http://127.0.0.1:8004/v1"))
        key = os.getenv(prefix + "_API_KEY", os.getenv("LOOPWEAVER_API_KEY", "EMPTY"))
        model_env = prefix + "_MODEL_ID"
        override = os.getenv(model_env, "")
        is_checkpoint = os.path.sep in model or model.startswith(".")
        if override:
            if (is_checkpoint and os.path.normpath(model) != os.path.normpath(override)
                    and os.getenv("LOOPWEAVER_ALLOW_MODEL_ALIAS") != "1"):
                raise ModelConfigError(
                    f"Explicit checkpoint for role '{role}' conflicts with {model_env}. "
                    f"Unset {model_env}, match it to the checkpoint, or set "
                    "LOOPWEAVER_ALLOW_MODEL_ALIAS=1 for an intentional override."
                )
            served = override
        elif is_checkpoint:
            served = model
        elif model in _MODEL_PATHS:
            served = _MODEL_PATHS[model]
            if inferred:
                served = os.getenv("LOOPWEAVER_API_MODEL_ID", served)
        else:
            raise ModelConfigError(
                f"Unsupported model for {role}. Pass a known alias, a checkpoint path, "
                f"or set {model_env}."
            )
        budget, default = _LOCAL_BUDGETS[role]
        if role == "gen" and os.getenv("LOOPWEAVER_BATCH_GENERATION") == "1":
            budget, default = "BATCH", 5000
        budget_name = f"LOOPWEAVER_{budget}_MAX_TOKENS"
        temp, top_p = 0.7, 0.9

    if not served.strip() or served != served.strip():
        raise ModelConfigError(f"Invalid served model ID for {role}")
    if not key or any(ch.isspace() for ch in key):
        raise ModelConfigError(f"Invalid or missing API key for {role}")
    try:
        url = urlsplit(endpoint)
        if (url.scheme not in ("http", "https") or not url.hostname or url.port == 0
                or any(ch.isspace() for ch in endpoint)):
            raise ValueError
    except ValueError:
        raise ModelConfigError(f"Invalid or missing API endpoint for {role}") from None
    try:
        max_tokens = int(os.getenv(budget_name, default))
        if max_tokens < 1:
            raise ValueError
    except ValueError:
        raise ModelConfigError(f"{budget_name} must be a positive integer") from None
    try:
        temperature = float(temp)
        if not 0 <= temperature <= 2:
            raise ValueError
    except ValueError:
        raise ModelConfigError(f"Invalid temperature for {role}") from None
    return ModelRoute(role, model, served, endpoint, key, max_tokens, temperature, top_p)


def route_fingerprint(**models):
    """Check active roles only. Never store keys in checkpoint metadata."""
    config = {}
    for role, model in models.items():
        r = resolve_route(model, role)
        config[role] = (r.requested, r.served, r.endpoint, r.max_tokens, r.temperature, r.top_p)
    if "gen" in config:
        disabled = os.getenv("LOOPWEAVER_DISABLE_REFINE") == "1"
        try:
            count = 0 if disabled else int(os.getenv("LOOPWEAVER_MAX_REFINE_ITERS", "3"))
            if count < 0:
                raise ValueError
        except ValueError:
            raise ModelConfigError("LOOPWEAVER_MAX_REFINE_ITERS must be a nonnegative integer") from None
        config["refinement"] = (disabled, count)
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def checkpoint_key(example, fingerprint):
    """Bind a checkpoint to the complete input row and the active runtime settings."""
    data = json.dumps(["v5", fingerprint, example], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()[:32]


@asynccontextmanager
async def get_client(base_url, api_key):
    """Load SDK dependencies only when making requests."""
    try:
        import httpx
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise ModelConfigError("Install the API dependencies in requirements.txt") from exc
    key = (base_url, api_key)
    if key not in _clients:
        _clients[key] = AsyncOpenAI(
            base_url=base_url, api_key=api_key,
            http_client=httpx.AsyncClient(timeout=900, trust_env=False)
        )
    yield _clients[key]


def create_retry_decorator(max_retries=8, min_wait=1, max_wait=60):
    import openai
    from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
    return retry(
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=min_wait, max=max_wait),
        retry=retry_if_exception_type((openai.APIError, asyncio.TimeoutError,
                                       TimeoutError, ConnectionError)),
        before_sleep=lambda state: logger.warning(
            "API call failed with %s, retrying in %s seconds",
            type(state.outcome.exception()).__name__, state.next_action.sleep
        )
    )


@lru_cache(maxsize=1)
def _retrying_request():
    import openai

    @create_retry_decorator()
    async def request(client, **kwargs):
        try:
            return await client.chat.completions.create(**kwargs)
        except openai.APIStatusError as exc:
            if exc.status_code in (401, 403, 404):
                raise ModelConfigError(
                    f"HTTP {exc.status_code}. Check API credentials, endpoint and served model ID."
                ) from None
            raise
    return request


async def _make_api_call(client, **kwargs):
    return await _retrying_request()(client, **kwargs)


def call_llm(model, prompt, role=None):
    return asyncio.run(async_call_llm(model, prompt, role=role))


async def async_call_llm(model, prompt, role=None):
    effective = role if role is not None else ("plan" if _is_planning_prompt(prompt) else "gen")
    route = resolve_route(model, effective, inferred=role is None)
    params = dict(model=route.served, messages=[{"role": "user", "content": prompt}],
                  max_tokens=route.max_tokens, temperature=route.temperature)
    if route.top_p is not None:
        params["top_p"] = route.top_p
    try:
        async with get_client(route.endpoint, route.api_key) as client:
            response = await _make_api_call(client, **params)
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            logger.warning("[%s] Empty model response", effective)
            return ""
        logger.info("[%s] served=%s, max_tokens=%s", effective, route.served, route.max_tokens)
        return content
    except ModelConfigError:
        raise
    except ImportError as exc:
        raise ModelConfigError("Install the API dependencies in requirements.txt") from exc
    except Exception as exc:
        logger.error("API call failed: %s", type(exc).__name__)
        return ""
