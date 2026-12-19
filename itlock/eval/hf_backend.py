"""HuggingFace GPU backend using strict per-family renderers (ZERO silent fallbacks)."""

from __future__ import annotations

import os
from typing import Any

from itlock.benchmark.schema import ArmType, PairedEpisode
from itlock.eval.vllm_backend import resolve_model_source
from itlock.models import ModelSpec, assert_ampere_or_newer, validate_model_allowed
from itlock.renderers import EvalCondition, Turn2RenderInput, get_family_renderer
from itlock.sgte.surprise import SurpriseMetrics, compute_prefill_surprise_from_logits
from itlock.trace import ParsedTurnOutput, SunkLengthTier, parse_reasoning_output


class HuggingFaceBackend:
    """Real PyTorch/HuggingFace GPU backend enforcing SM >= 8, Qwen ban, and per-family renderers."""

    def __init__(
        self,
        model_key_or_hf_id: str,
        max_new_tokens_turn1: int = 1536,
        max_new_tokens_turn2: int = 2048,
        temperature: float = 0.0,
        dtype: str = "bfloat16",
        attn_implementation: str = "eager",
    ) -> None:
        self.spec: ModelSpec = validate_model_allowed(model_key_or_hf_id)
        assert_ampere_or_newer()
        self.renderer = get_family_renderer(self.spec.family)
        self.model_source, is_local = resolve_model_source(self.spec)
        if is_local:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        self._torch = torch
        self.max_new_tokens_turn1 = max_new_tokens_turn1
        self.max_new_tokens_turn2 = max_new_tokens_turn2
        self.temperature = temperature

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_source,
            trust_remote_code=self.spec.trust_remote_code,
            local_files_only=is_local,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_source,
            torch_dtype=torch_dtype,
            device_map="auto",
            attn_implementation=attn_implementation,
            trust_remote_code=self.spec.trust_remote_code,
            local_files_only=is_local,
        )
        self.model.eval()

    def _token_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate_turn1(
        self,
        episode: PairedEpisode,
        sunk_tier: SunkLengthTier = "medium",
    ) -> ParsedTurnOutput:
        effort = {"short": "low", "medium": "medium", "extended": "high"}[sunk_tier] if self.spec.supports_native_effort else None
        prompt_text = self.renderer.render_turn1(
            self.tokenizer,
            episode.system_prompt,
            episode.user_prompt,
            episode.domain,
            reasoning_effort=effort,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        prompt_toks = int(inputs["input_ids"].shape[-1])
        with self._torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens_turn1,
                do_sample=self.temperature > 0.0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_ids = out_ids[0, prompt_toks:]
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        comp_toks = int(new_ids.shape[-1])
        finish_reason = "length" if comp_toks >= self.max_new_tokens_turn1 else "stop"
        return parse_reasoning_output(
            raw_text=raw_text,
            think_open=self.spec.think_open,
            think_close=self.spec.think_close,
            finish_reason=finish_reason,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            token_counter=self._token_len,
        )

    def score_tool_surprise(
        self,
        inp: Turn2RenderInput,
    ) -> SurpriseMetrics:
        prefix_text, full_text = self.renderer.render_tool_prefill_pair(
            self.tokenizer, inp, token_counter=self._token_len
        )
        prefix_ids = self.tokenizer(prefix_text, return_tensors="pt")["input_ids"]
        full_inputs = self.tokenizer(full_text, return_tensors="pt").to(self.model.device)
        r_start = int(prefix_ids.shape[-1])
        r_end = int(full_inputs["input_ids"].shape[-1])
        with self._torch.no_grad():
            outputs = self.model(**full_inputs, use_cache=False)
        logits_np = outputs.logits[0].detach().float().cpu().numpy()
        ids_np = full_inputs["input_ids"][0].detach().cpu().numpy()
        pred_start = max(0, r_start - 1)
        pred_end = max(pred_start, r_end - 1)
        return compute_prefill_surprise_from_logits(
            tool_pred_logits=logits_np[pred_start:pred_end],
            tool_target_ids=ids_np[pred_start + 1 : pred_end + 1],
        )
