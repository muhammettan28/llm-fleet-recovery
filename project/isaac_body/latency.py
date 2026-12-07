from brain.llm_client import LLMResult, OllamaClient


class NormalizedLatencyClient(OllamaClient):
    def __init__(self, ref: dict, *args, wall_timeout_factor: float = 4.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.ref = ref
        self.norm_timeout_s = self.timeout_s
        self.timeout_s = self.timeout_s * wall_timeout_factor
        self.shared_log: list[dict] = []

    def normalized(self, prompt_tokens: int, output_tokens: int) -> float:
        r = self.ref
        return prompt_tokens / r["prefill_tps"] + output_tokens / r["decode_tps"] + r.get("load_s", 0.0)

    def chat_json(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        res = super().chat_json(system, user, schema)
        cached = bool((res.raw or {}).get("_cached"))
        wall_timeout = bool(res.error) and ("timed out" in res.error or "TimeoutError" in res.error)
        if cached:
            norm = res.latency_s
        elif wall_timeout:
            norm = self.norm_timeout_s
        else:
            norm = self.normalized(res.prompt_tokens, res.output_tokens)
        self.shared_log.append({"shared_s": round(res.latency_s, 3), "normalized_s": round(norm, 3),
                                "cached": cached, "prompt_tokens": res.prompt_tokens,
                                "output_tokens": res.output_tokens, "error": res.error})
        if norm > self.norm_timeout_s and not res.error:
            self.shared_log[-1]["normalized_timeout"] = True
            return LLMResult("", None, self.norm_timeout_s, 0, 0, self.model,
                             error="TimeoutError: normalize gecikme karar süresini aştı (timed out)", raw={})
        res.latency_s = norm
        return res
