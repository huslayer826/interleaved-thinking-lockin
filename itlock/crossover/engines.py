"""Generation back ends: vLLM on a GPU, MLX on Apple silicon (pilots only)."""

from __future__ import annotations

import os
from typing import Any

from itlock.models import assert_ampere_or_newer, validate_model_allowed


class VLLMEngine:
    """Greedy batched generation, plus prompt log-probabilities for the surprise test."""

    def __init__(self, model: str, max_model_len: int, gpu_mem: float = 0.90, max_num_seqs: int = 256) -> None:
        self.spec = validate_model_allowed(model)
        assert_ampere_or_newer()
        from vllm import LLM

        kw: dict[str, Any] = {}
        if self.spec.arch == "hybrid_mamba_transformer":
            kw["enable_prefix_caching"] = False
            kw["max_num_seqs"] = min(max_num_seqs, 64)
        else:
            kw["max_num_seqs"] = max_num_seqs
        self.llm = LLM(
            model=self.spec.hf_id,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem,
            trust_remote_code=self.spec.trust_remote_code,
            seed=0,
            **kw,
        )
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = max_model_len

    def _ids(self, prompts: list[str]) -> list[dict[str, list[int]]]:
        # Templates already contain any BOS token, so none is added here.
        return [{"prompt_token_ids": self.tok.encode(p, add_special_tokens=False)} for p in prompts]

    def generate(self, prompts: list[str], max_tokens: int) -> list[tuple[str, str, int]]:
        from vllm import SamplingParams

        ids = self._ids(prompts)
        sp = [
            SamplingParams(temperature=0.0, max_tokens=max(1, min(max_tokens, self.max_model_len - len(i["prompt_token_ids"]) - 8)), skip_special_tokens=False)
            for i in ids
        ]
        outs = self.llm.generate(ids, sp, use_tqdm=False)
        return [(o.outputs[0].text, str(o.outputs[0].finish_reason), len(o.outputs[0].token_ids)) for o in outs]

    def nll_after(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        """Per-token negative log-likelihood of `full[len(prefix):]` given `prefix`."""
        from vllm import SamplingParams

        out: list[list[float]] = []
        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
        for start in range(0, len(pairs), 16):
            chunk = pairs[start : start + 16]
            pre = [self.tok.encode(a, add_special_tokens=False) for a, _ in chunk]
            suf = [self.tok.encode(b[len(a) :], add_special_tokens=False) for a, b in chunk]
            res = self.llm.generate([{"prompt_token_ids": a + b} for a, b in zip(pre, suf)], sp, use_tqdm=False)
            for a, b, r in zip(pre, suf, res):
                lp = r.prompt_logprobs
                out.append([-float(lp[len(a) + k][t].logprob) for k, t in enumerate(b)])
        return out


class MLXEngine:
    """Quantised local pilot engine. Never used for reported numbers."""

    REPOS = {"gpt-oss-20b": "mlx-community/gpt-oss-20b-MXFP4-Q8"}

    def __init__(self, model: str, max_model_len: int = 32768, **_: Any) -> None:
        self.spec = validate_model_allowed(model)
        from mlx_lm import load

        self.model, self.tok = load(self.REPOS[self.spec.key])
        if self.spec.family == "gpt_oss":
            self.tok.add_eos_token("<|call|>")  # a tool call ends the turn, as in vLLM

    def generate(self, prompts: list[str], max_tokens: int) -> list[tuple[str, str, int]]:
        from mlx_lm import batch_generate

        ids = [self.tok.encode(p, add_special_tokens=False) for p in prompts]
        res = batch_generate(self.model, self.tok, ids, max_tokens=max_tokens, return_token_ids=True, completion_batch_size=int(os.environ.get("MLX_BATCH", "16")))
        return [(t, "length" if len(i) >= max_tokens else "stop", len(i)) for t, i in zip(res.texts, res.token_ids)]
