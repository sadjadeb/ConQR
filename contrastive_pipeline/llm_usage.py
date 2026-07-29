"""Track OpenAI chat-completion token usage across reformulation LLM calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class TokenUsage:
    """Accumulated prompt/completion tokens for a reformulation run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    num_calls: int = 0
    source: str = "api"  # "api" | "estimated"
    tokenizer: Optional[str] = None

    def add(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: Optional[int] = None,
    ) -> None:
        self.prompt_tokens += int(prompt_tokens or 0)
        self.completion_tokens += int(completion_tokens or 0)
        if total_tokens is None:
            total_tokens = int(prompt_tokens or 0) + int(completion_tokens or 0)
        self.total_tokens += int(total_tokens or 0)
        self.num_calls += 1

    def merge(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.num_calls += other.num_calls

    def to_summary(self, num_queries: int, method: str = "ContrastiveQR") -> Dict[str, Any]:
        n = max(int(num_queries), 1)
        return {
            "method": method,
            "source": self.source,
            "tokenizer": self.tokenizer,
            "num_queries": int(num_queries),
            "num_llm_calls": self.num_calls,
            "input_tokens": self.prompt_tokens,
            "output_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_input_per_query": round(self.prompt_tokens / n, 2),
            "avg_output_per_query": round(self.completion_tokens / n, 2),
            "avg_total_per_query": round(self.total_tokens / n, 2),
        }


class UsageTrackingLLM:
    """Wrap a querygym OpenAICompatibleClient and accumulate ``usage`` fields.

    Preserves ``.client`` / ``.model`` so methods that call the raw OpenAI
    client (e.g. CSQE) still work; those bypass tracking.
    """

    def __init__(self, inner: Any, usage: Optional[TokenUsage] = None):
        self._inner = inner
        self.client = inner.client
        self.model = inner.model
        self.usage = usage or TokenUsage(source="api")

    def chat(self, messages: List[Dict[str, str]], **kw: Any) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, **kw
        )
        u = getattr(resp, "usage", None)
        if u is not None:
            self.usage.add(
                prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(u, "completion_tokens", 0) or 0,
                total_tokens=getattr(u, "total_tokens", None),
            )
        else:
            # Still count the call even if the provider omitted usage.
            self.usage.num_calls += 1
        return resp.choices[0].message.content or ""
