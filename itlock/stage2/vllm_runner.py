"""Stage-2 vLLM generation engine with stochastic sampling, TP support, and resumable caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable

from itlock.models import assert_ampere_or_newer, validate_model_allowed

GenerateFn = Callable[[list[str], int, float, float, int], list[tuple[str, str, int]]]


class Stage2VLLMEngine:
    """Batched vLLM engine supporting greedy and seeded stochastic decoding across 1..N GPUs."""

    def __init__(
        self,
        model: str,
        max_model_len: int = 16384,
        gpu_mem: float = 0.90,
        max_num_seqs: int = 256,
        tensor_parallel_size: int = 1,
    ) -> None:
        self.spec = validate_model_allowed(model)
        assert_ampere_or_newer()
        from vllm import LLM  # type: ignore[import-not-found]

        kw: dict[str, Any] = {}
        if self.spec.arch == "hybrid_mamba_transformer":
            kw["enable_prefix_caching"] = False
            kw["max_num_seqs"] = min(max_num_seqs, 64)
        else:
            kw["max_num_seqs"] = max_num_seqs
        if tensor_parallel_size > 1:
            kw["tensor_parallel_size"] = tensor_parallel_size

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
        return [{"prompt_token_ids": self.tok.encode(p, add_special_tokens=False)} for p in prompts]

    def generate(
        self,
        prompts: list[str],
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> list[tuple[str, str, int]]:
        from vllm import SamplingParams  # type: ignore[import-not-found]

        ids = self._ids(prompts)
        sp = [
            SamplingParams(
                temperature=temperature,
                top_p=top_p if temperature > 0.0 else 1.0,
                seed=seed,
                max_tokens=max(1, min(max_tokens, self.max_model_len - len(item["prompt_token_ids"]) - 8)),
                skip_special_tokens=False,
            )
            for item in ids
        ]
        outs = self.llm.generate(ids, sp, use_tqdm=False)
        return [
            (o.outputs[0].text, str(o.outputs[0].finish_reason), len(o.outputs[0].token_ids))
            for o in outs
        ]


class Stage2Cache:
    """Append-only resumable cache keyed by (max_tokens, temperature, top_p, seed, prompt)."""

    def __init__(
        self,
        path: Path,
        generate_fn: GenerateFn,
        chunk: int = 512,
        log_prefix: str | None = None,
    ) -> None:
        self.path = path
        self.generate_fn = generate_fn
        self.chunk = chunk
        self.log_prefix = log_prefix
        self.reused = 0
        self.done: dict[str, tuple[str, str, int]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    k, text, finish, n_tok = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                self.done[str(k)] = (str(text), str(finish), int(n_tok))

    @staticmethod
    def _key(prompt: str, max_tokens: int, temperature: float, top_p: float, seed: int) -> str:
        payload = f"{max_tokens}\0{temperature:.4f}\0{top_p:.4f}\0{seed}\0{prompt}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def __call__(
        self,
        prompts: list[str],
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> list[tuple[str, str, int]]:
        keys = [self._key(p, max_tokens, temperature, top_p, seed) for p in prompts]
        unique_pairs = dict(zip(keys, prompts))
        todo = [(k, p) for k, p in unique_pairs.items() if k not in self.done]
        self.reused += len(unique_pairs) - len(todo)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(todo), self.chunk):
            part = todo[i : i + self.chunk]
            t_c = time.time()
            outs = self.generate_fn([p for _, p in part], max_tokens, temperature, top_p, seed)
            dt_c = max(1e-6, time.time() - t_c)
            tok_c = sum(int(n_tok) for _, _, n_tok in outs)
            with self.path.open("a", encoding="utf-8") as fh:
                for (k, _), (text, finish, n_tok) in zip(part, outs):
                    self.done[k] = (text, finish, int(n_tok))
                    fh.write(json.dumps([k, text, finish, int(n_tok)], ensure_ascii=False) + "\n")
            if self.log_prefix:
                done_so_far = min(len(todo), i + len(part))
                print(
                    f"{self.log_prefix} chunk {done_so_far}/{len(todo)}: "
                    f"{len(part)} gens in {dt_c:.1f}s ({len(part) / dt_c:.2f} calls/s, {tok_c / dt_c:.1f} tok/s, "
                    f"tok={tok_c}, total_cached={len(self.done)})",
                    flush=True,
                )
        return [self.done[k] for k in keys]
