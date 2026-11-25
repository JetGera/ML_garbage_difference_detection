"""Jazykové modely pre P40 — len štandardná knižnica (urllib), žiadne SDK.

Neutrálna správa: {"role": "user"|"assistant", "parts": [str | (label, Path|PIL.Image)]}.
Obrázky sa pred odoslaním zmenšia na IMAGE_MAX_SIDE (rovnako pre všetky modely; P21 mal
~1 Mpx) a pošlú ako JPEG.

  gemini:<model>        Google AI Studio, kľúč v env GEMINI_API_KEY
  openai:<model>@<url>  OpenAI-kompatibilný server (vLLM na klastri), napr.
                        openai:Qwen/Qwen3-VL-32B-Instruct@http://localhost:8000
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_MAX_SIDE = 1280
TIMEOUT = int(os.environ.get("AGENT_TIMEOUT", "150"))
VERBOSE = os.environ.get("AGENT_VERBOSE") == "1"


@dataclass
class Reply:
    text: str
    model_version: str = ""
    usage: dict = field(default_factory=dict)


def _jpeg_b64(image) -> str:
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = img.convert("RGB")
    scale = min(IMAGE_MAX_SIDE / max(img.size), 1.0)
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _post(url: str, body: dict, headers: dict, retries: int = 8) -> dict:
    data = json.dumps(body).encode("utf-8")
    delay = 5.0
    for attempt in range(retries):
        request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                out = json.loads(response.read().decode("utf-8"))
            if VERBOSE:
                print(f"    call {time.perf_counter() - started:5.1f} s", flush=True)
            return out
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = delay
                try:  # Gemini posiela odporúčané čakanie v RetryInfo
                    for d in json.loads(detail).get("error", {}).get("details", []):
                        if "retryDelay" in d:
                            wait = max(wait, float(d["retryDelay"].rstrip("s")) + 1)
                except Exception:
                    pass
                print(f"    HTTP {exc.code}, čakám {wait:.0f} s ({attempt + 1}/{retries})", flush=True)
                time.sleep(wait)
                delay = min(delay * 2, 120)
                continue
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"    {type(exc).__name__} po {time.perf_counter() - started:.0f} s ({attempt + 1}/{retries})",
                  flush=True)
            if attempt < retries - 1:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise
    raise RuntimeError("unreachable")


class Gemini:
    def __init__(self, model: str, max_output_tokens: int = 8192, json_mode: bool = True) -> None:
        self.model = model
        self.key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        key_file = Path(os.environ.get("GEMINI_API_KEY_FILE", Path.home() / ".gemini_api_key"))
        if not self.key and key_file.exists():
            self.key = key_file.read_text(encoding="utf-8").strip()
        if not self.key:
            raise RuntimeError("chýba GEMINI_API_KEY alebo ~/.gemini_api_key (Google AI Studio → Get API key)")
        self.max_output_tokens = max_output_tokens
        self.json_mode = json_mode
        self.name = f"gemini:{model}"

    def chat(self, system: str, messages: list[dict]) -> Reply:
        contents = []
        for msg in messages:
            parts = []
            for part in msg["parts"]:
                if isinstance(part, str):
                    parts.append({"text": part})
                else:
                    label, image = part
                    parts.append({"text": f"[{label}]"})
                    parts.append({"inline_data": {"mime_type": "image/jpeg", "data": _jpeg_b64(image)}})
            contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": parts})
        config = {"temperature": 0, "maxOutputTokens": self.max_output_tokens}
        if self.json_mode:
            config["responseMimeType"] = "application/json"
        body = {"contents": contents, "generationConfig": config}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        out = _post(url, body, {"x-goog-api-key": self.key})
        candidates = out.get("candidates") or []
        text = ""
        if candidates:
            text = "".join(p.get("text", "") for p in candidates[0].get("content", {}).get("parts", [])
                           if not p.get("thought"))
        if not text:
            text = json.dumps({"_empty": True, "finish": candidates[0].get("finishReason") if candidates else None,
                               "prompt_feedback": out.get("promptFeedback")})
        return Reply(text, out.get("modelVersion", self.model), out.get("usageMetadata", {}))


class OpenAICompatible:
    def __init__(self, model: str, base_url: str, max_tokens: int = 2048, json_mode: bool = True,
                 sampling: dict | None = None) -> None:
        self.model = model
        # predvolene greedy (temperature 0); modely Thinking (P40f) podľa karty modelu
        # temperature 1.0, top_p 0.95, top_k 20 — nastavuje __main__ cez --sampling
        self.sampling = sampling or {"temperature": 0}
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.name = f"openai:{model}"

    def chat(self, system: str, messages: list[dict]) -> Reply:
        out_msgs = [{"role": "system", "content": system}] if system else []
        for msg in messages:
            if msg["role"] == "assistant":
                out_msgs.append({"role": "assistant", "content": "".join(p for p in msg["parts"] if isinstance(p, str))})
                continue
            content = []
            for part in msg["parts"]:
                if isinstance(part, str):
                    content.append({"type": "text", "text": part})
                else:
                    label, image = part
                    content.append({"type": "text", "text": f"[{label}]"})
                    content.append({"type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(image)}"}})
            out_msgs.append({"role": "user", "content": content})
        body = {"model": self.model, "messages": out_msgs, **self.sampling, "max_tokens": self.max_tokens}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        out = _post(f"{self.base_url}/v1/chat/completions", body, {"Authorization": f"Bearer {self.key}"})
        text = out["choices"][0]["message"].get("content") or ""
        return Reply(text, out.get("model", self.model), out.get("usage", {}))


def make_backend(spec: str, json_mode: bool = True):
    kind, _, rest = spec.partition(":")
    if kind == "gemini":
        return Gemini(rest, json_mode=json_mode)
    if kind == "openai":
        model, _, url = rest.partition("@")
        return OpenAICompatible(model, url or "http://localhost:8000", json_mode=json_mode)
    raise ValueError(f"neznámy backend {spec!r} (gemini:<model> | openai:<model>@<url>)")
