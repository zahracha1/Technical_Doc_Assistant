from __future__ import annotations

from langchain_core.callbacks import BaseCallbackHandler


class TokenUsageCallback(BaseCallbackHandler):
    def __init__(self):
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _extract_counts(self, generation) -> tuple[int, int]:
        """Essaie plusieurs emplacements possibles selon la version de langchain_ollama."""
        prompt_t, completion_t = 0, 0

        # 1) Sur le message lui-même (ChatGeneration.message.response_metadata)
        message = getattr(generation, "message", None)
        meta = getattr(message, "response_metadata", None) if message else None
        if isinstance(meta, dict):
            prompt_t = meta.get("prompt_eval_count", 0) or 0
            completion_t = meta.get("eval_count", 0) or 0
            if prompt_t or completion_t:
                return prompt_t, completion_t

        # 2) Sur generation_info (autre emplacement possible)
        gen_info = getattr(generation, "generation_info", None)
        if isinstance(gen_info, dict):
            prompt_t = gen_info.get("prompt_eval_count", 0) or 0
            completion_t = gen_info.get("eval_count", 0) or 0

        return prompt_t, completion_t

    def on_llm_end(self, response, **kwargs) -> None:
        for generation_list in response.generations:
            for generation in generation_list:
                self.llm_calls += 1
                p, c = self._extract_counts(generation)
                self.prompt_tokens += p
                self.completion_tokens += c

    def as_dict(self) -> dict:
        return {
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
