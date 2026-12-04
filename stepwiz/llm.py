"""Model router for StepWiz.

One call site for every model:  llm.call(stage, system, user, images=..., schema=...)

* Providers: local Ollama (default, everything runs on this machine) or any
  OpenAI-compatible endpoint (e.g. Gemini's) when configured in .env.
* Structured output: the Pydantic schema's JSON schema is sent to the model;
  the reply is validated, and on failure we retry once with the validation error.
* Disk cache keyed by (stage, model, prompt, images, schema) so dev iterations and
  demo recordings don't re-run slow local inference.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

T = TypeVar("T", bound=BaseModel)

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(os.getenv("STEPWIZ_CACHE", ROOT / ".cache" / "llm"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# stage -> (provider, model). Override any with env, e.g. STEPWIZ_MODEL_READ=qwen3-vl:4b
DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    # Benchmarks: eval/results/ocr_bench.md and solve_bench.md.
    # The -instruct tags matter: plain qwen3-vl:Nb is the thinking variant and ignores think=False.
    "read": ("ollama", "qwen3-vl:4b-instruct"),       # vision transcription + boxes (fits 6 GB VRAM fully)
    "read_line": ("ollama", "qwen3-vl:4b-instruct"),  # zoomed re-read of one line crop
    "ocr2": ("ollama", "glm-ocr"),            # independent second reader (OCR specialist)
    "solve": ("ollama", "qwen3:8b"),          # math reasoning model (thinking)
    "judge": ("ollama", "qwen3:8b"),          # LLM judge for unparseable steps
    "diagnose": ("ollama", "qwen3:8b"),       # bug hypotheses
    "speak": ("ollama", "qwen3:8b"),          # tutor voice
    "understand": ("ollama", "qwen3:8b"),     # reply intent / affect
}


class LLMError(RuntimeError):
    pass


def model_for(stage: str) -> tuple[str, str]:
    prov, model = DEFAULT_MODELS.get(stage, DEFAULT_MODELS["speak"])
    env_model = os.getenv(f"STEPWIZ_MODEL_{stage.upper()}")
    env_prov = os.getenv(f"STEPWIZ_PROVIDER_{stage.upper()}")
    return (env_prov or prov, env_model or model)


def _b64(img: bytes | str | Path) -> str:
    if isinstance(img, (str, Path)):
        img = Path(img).read_bytes()
    return base64.b64encode(img).decode()


def _cache_key(*parts: Any) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, bytes):
            h.update(p)
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _extract_json(text: str) -> Any:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
    if start > 0:
        text = text[start:]
    return json.loads(text)


_RESIDENT: Optional[str] = None


def _make_room(model: str) -> None:
    """Keep only one model resident on the 6 GB GPU: two partly-offloaded models are far slower
    than one swap. Set STEPWIZ_SINGLE_MODEL=0 to disable."""
    global _RESIDENT
    if os.getenv("STEPWIZ_SINGLE_MODEL", "1") == "0":
        return
    if _RESIDENT and _RESIDENT != model:
        try:
            httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": _RESIDENT, "keep_alive": 0}, timeout=30)
        except Exception:
            pass
    _RESIDENT = model


def _ollama_chat(model: str, messages: list[dict], schema: Optional[dict], temperature: float,
                 think: Optional[bool], num_ctx: int, timeout: float, num_predict: Optional[int]) -> dict:
    _make_room(model)
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
        "keep_alive": "30m",
    }
    if num_predict:
        body["options"]["num_predict"] = num_predict
    if schema is not None:
        body["format"] = schema
    if think is not None:
        body["think"] = think
    r = httpx.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    if r.status_code != 200:
        raise LLMError(f"ollama {model}: HTTP {r.status_code} {r.text[:300]}")
    msg = r.json().get("message", {})
    return {"content": msg.get("content", ""), "thinking": msg.get("thinking", "")}


def _openai_chat(model: str, messages: list[dict], schema: Optional[dict], temperature: float,
                 timeout: float, stage: str) -> dict:
    base = os.getenv(f"STEPWIZ_BASEURL_{stage.upper()}") or os.getenv("OPENAI_BASE_URL")
    key = os.getenv(f"STEPWIZ_APIKEY_{stage.upper()}") or os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not base or not key:
        raise LLMError("openai-compatible provider needs OPENAI_BASE_URL and an API key in .env")
    oa_msgs = []
    for m in messages:
        if m.get("images"):
            parts = [{"type": "text", "text": m["content"]}] + [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in m["images"]
            ]
            oa_msgs.append({"role": m["role"], "content": parts})
        else:
            oa_msgs.append({"role": m["role"], "content": m["content"]})
    body: dict[str, Any] = {"model": model, "messages": oa_msgs, "temperature": temperature}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
    r = httpx.post(f"{base.rstrip('/')}/chat/completions", json=body, timeout=timeout,
                   headers={"Authorization": f"Bearer {key}"})
    if r.status_code != 200:
        raise LLMError(f"{model}: HTTP {r.status_code} {r.text[:300]}")
    return {"content": r.json()["choices"][0]["message"]["content"], "thinking": ""}


def call(
    stage: str,
    system: str,
    user: str,
    *,
    images: Optional[list[bytes | str | Path]] = None,
    schema: Optional[Type[T]] = None,
    temperature: float = 0.0,
    think: Optional[bool] = None,
    num_ctx: int = 8192,
    timeout: float = 600.0,
    num_predict: Optional[int] = None,
    use_cache: bool = True,
    model: Optional[str] = None,
) -> T | str:
    """Run one model call. Returns a validated `schema` instance, or text if schema is None."""
    provider, default_model = model_for(stage)
    model = model or default_model
    imgs_b64 = [_b64(i) for i in (images or [])]
    json_schema = schema.model_json_schema() if schema else None
    key = _cache_key(stage, provider, model, system, user, imgs_b64, json_schema, temperature, think)
    cache_file = CACHE_DIR / f"{key}.json"
    if use_cache and cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        return schema.model_validate(raw) if schema else raw

    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if imgs_b64:
        messages[1]["images"] = imgs_b64

    last_err = ""
    for attempt in range(2):
        t0 = time.time()
        if provider == "ollama":
            out = _ollama_chat(model, messages, json_schema, temperature, think, num_ctx, timeout, num_predict)
        else:
            out = _openai_chat(model, messages, json_schema, temperature, timeout, stage)
        text = out["content"]
        _log(stage, model, time.time() - t0, attempt)
        if schema is None:
            result: Any = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            break
        try:
            data = _extract_json(text)
            result = schema.model_validate(data)
            break
        except (ValidationError, json.JSONDecodeError, ValueError) as e:
            last_err = str(e)[:800]
            messages = messages + [
                {"role": "assistant", "content": text[:4000]},
                {"role": "user", "content": f"Your JSON was invalid: {last_err}\nReturn ONLY valid JSON matching the schema."},
            ]
    else:
        raise LLMError(f"{stage}/{model}: could not get valid JSON: {last_err}")

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = result.model_dump() if isinstance(result, BaseModel) else result
        cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return result


_TIMINGS: list[dict] = []


def _log(stage: str, model: str, secs: float, attempt: int) -> None:
    _TIMINGS.append({"stage": stage, "model": model, "secs": round(secs, 2), "attempt": attempt})


def timings() -> list[dict]:
    return list(_TIMINGS)
