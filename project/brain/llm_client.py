import hashlib
import json
import time
import urllib.request
from pathlib import Path
from dataclasses import dataclass, field

OLLAMA_URL = "http://127.0.0.1:11434"


@dataclass
class LLMResult:
    content: str
    parsed: dict | None
    latency_s: float
    prompt_tokens: int
    output_tokens: int
    model: str
    error: str | None = None
    raw: dict = field(default_factory=dict, repr=False)


def extract_last_json(text: str):
    end = text.rfind("}")
    while end != -1:
        depth = 0
        for i in range(end, -1, -1):
            if text[i] == "}":
                depth += 1
            elif text[i] == "{":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[i:end + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        end = text.rfind("}", 0, end)
    return None


class OllamaClient:
    def __init__(self, model: str = "qwen3:8b", think: str | bool = False, temperature: float = 0.0,
                 seed: int = 0, timeout_s: float = 120.0, url: str = OLLAMA_URL, num_ctx: int = 32768,
                 structured: bool | str = True, num_predict: int = 8192, cache_dir: str | None = None):
        self.model = model
        self.think = think
        self.temperature = temperature
        self.seed = seed
        self.timeout_s = timeout_s
        self.url = url
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_hits = 0
        self.structured = structured

    def chat_json(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            **({} if self.structured == "extract" else
               {"format": schema if (schema is not None and self.structured is True) else "json"}),
            "think": self.think,
            "options": {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx,
                        "num_predict": self.num_predict},
        }
        data = json.dumps(body, sort_keys=True).encode()
        key = hashlib.sha256(data).hexdigest()
        cpath = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if cpath is not None and cpath.exists():
            hit = json.loads(cpath.read_text())
            raw, latency = hit["raw"], hit["latency_s"]
            raw["_cached"] = True
            self.cache_hits += 1
        else:
            req = urllib.request.Request(self.url + "/api/chat", data=data, headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read())
            except Exception as e:
                return LLMResult("", None, time.perf_counter() - t0, 0, 0, self.model,
                                 error=f"{type(e).__name__}: {e}")
            latency = time.perf_counter() - t0
            if cpath is not None:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_text(json.dumps({"latency_s": latency, "raw": raw}, ensure_ascii=False),
                                 encoding="utf-8", errors="replace")

        content = raw.get("message", {}).get("content", "")
        try:
            parsed, err = json.loads(content), None
        except json.JSONDecodeError as e:
            parsed, err = None, f"JSONDecodeError: {e}"
            if self.structured == "extract":
                parsed = extract_last_json(content)
                err = None if parsed is not None else "JSONDecodeError: cevapta JSON nesnesi yok"
        return LLMResult(content, parsed, latency, raw.get("prompt_eval_count", 0), raw.get("eval_count", 0),
                         self.model, error=err, raw=raw)
