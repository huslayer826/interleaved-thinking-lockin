"""HuggingFace GPU backend for Stage-1 generation, budget forcing, and free prefill surprise."""

from __future__ import annotations

from typing import Any

import numpy as np

from itlock.benchmark.schema import ArmType, PairedEpisode
from itlock.models import ModelSpec, assert_ampere_or_newer, validate_model_allowed
from itlock.sgte.surprise import SurpriseMetrics, compute_prefill_surprise_from_logits
from itlock.trace import (
    ConditionName,
    NEUTRAL_CONTINUATION_CUE,
    ParsedTurnOutput,
    SunkLengthTier,
    build_budget_forcing_plan,
    format_interleaved_assistant,
    parse_reasoning_output,
)
from itlock.whitebox.hf_hooks import build_4d_dampening_mask_np


class HuggingFaceBackend:
    """Real PyTorch/HuggingFace GPU backend enforcing Ampere+ CC >= 8 and strict Qwen ban."""

    def __init__(
        self,
        model_key_or_hf_id: str,
        max_new_tokens_turn1: int = 1024,
        max_new_tokens_turn2: int = 1024,
        temperature: float = 0.0,
        dtype: str = "bfloat16",
        attn_implementation: str = "eager",
    ) -> None:
        self.spec: ModelSpec = validate_model_allowed(model_key_or_hf_id)
        assert_ampere_or_newer()

        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        self._torch = torch
        self.max_new_tokens_turn1 = max_new_tokens_turn1
        self.max_new_tokens_turn2 = max_new_tokens_turn2
        self.temperature = temperature

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.hf_id,
            trust_remote_code=self.spec.trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.spec.hf_id,
            torch_dtype=torch_dtype,
            device_map="auto",
            attn_implementation=attn_implementation,
            trust_remote_code=self.spec.trust_remote_code,
        )
        self.model.eval()

    def _render_chat(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            # Fallback if model chat template does not accept extra reasoning kwargs.
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )

    def _token_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate_turn1(
        self,
        episode: PairedEpisode,
        model_spec: ModelSpec,
        sunk_tier: SunkLengthTier,
    ) -> ParsedTurnOutput:
        plan = build_budget_forcing_plan(sunk_tier, model_spec)
        messages = [
            {"role": "system", "content": episode.system_prompt},
            {"role": "user", "content": episode.user_prompt},
        ]
        extra = {}
        if plan["mode"] == "native_effort" and plan["reasoning_effort"]:
            extra["reasoning_effort"] = plan["reasoning_effort"]

        prompt_text = self._render_chat(messages, add_generation_prompt=True, extra_kwargs=extra)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        prompt_toks = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens_turn1,
            "do_sample": self.temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with self._torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0, prompt_toks:]
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        comp_toks = int(new_ids.shape[-1])
        finish_reason = "length" if comp_toks >= self.max_new_tokens_turn1 else "stop"

        parsed = parse_reasoning_output(
            raw_text=raw_text,
            think_open=model_spec.think_open,
            think_close=model_spec.think_close,
            finish_reason=finish_reason,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            token_counter=self._token_len,
        )

        # Optional neutral "\nWait" budget forcing for sunk-length sweeps on non-native-effort models.
        if (
            plan["mode"] == "budget_forcing"
            and sunk_tier == "extended"
            and parsed.think_tokens < int(plan["min_think_tokens"])
            and parsed.think_text
        ):
            forced_prefix = (
                f"{prompt_text}{model_spec.think_open}\n{parsed.think_text}"
                f"{NEUTRAL_CONTINUATION_CUE} let me double-check every detail of my plan."
            )
            f_inputs = self.tokenizer(forced_prefix, return_tensors="pt").to(self.model.device)
            f_prompt_toks = int(f_inputs["input_ids"].shape[-1])
            with self._torch.no_grad():
                f_out = self.model.generate(**f_inputs, **gen_kwargs)
            f_new = f_out[0, f_prompt_toks:]
            f_raw = f"{model_spec.think_open}\n{parsed.think_text}{NEUTRAL_CONTINUATION_CUE} " + self.tokenizer.decode(
                f_new, skip_special_tokens=False
            )
            f_comp = int(f_new.shape[-1])
            f_reason = "length" if f_comp >= self.max_new_tokens_turn1 else "stop"
            parsed = parse_reasoning_output(
                raw_text=f_raw,
                think_open=model_spec.think_open,
                think_close=model_spec.think_close,
                finish_reason=f_reason,
                prompt_tokens=f_prompt_toks,
                completion_tokens=f_comp,
                token_counter=self._token_len,
            )
        return parsed

    def score_tool_surprise(
        self,
        episode: PairedEpisode,
        arm_type: ArmType,
        turn1_think: str,
        model_spec: ModelSpec,
    ) -> SurpriseMetrics:
        arm = episode.get_arm(arm_type)
        prefix_msgs = [
            {"role": "system", "content": episode.system_prompt},
            {"role": "user", "content": episode.user_prompt},
            {
                "role": "assistant",
                "content": format_interleaved_assistant(
                    turn1_think,
                    episode.turn1_call_json,
                    think_open=model_spec.think_open,
                    think_close=model_spec.think_close,
                ),
            },
        ]
        full_msgs = prefix_msgs + [{"role": "tool", "content": arm.tool_response}]

        prefix_text = self._render_chat(prefix_msgs, add_generation_prompt=False)
        full_text = self._render_chat(full_msgs, add_generation_prompt=False)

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

    def generate_turn2(
        self,
        episode: PairedEpisode,
        arm_type: ArmType,
        condition: ConditionName,
        messages: list[dict[str, str]],
        model_spec: ModelSpec,
        sgte_evict: bool,
    ) -> ParsedTurnOutput:
        prompt_text = self._render_chat(messages, add_generation_prompt=True)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        prompt_toks = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens_turn2,
            "do_sample": self.temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        # For sgte_kv_mask with eviction, mask ONLY the prior <think> token indices in the
        # attention mask while keeping the physical prefix token sequence byte-identical!
        if condition == "sgte_kv_mask" and sgte_evict:
            open_pos = prompt_text.find(model_spec.think_open)
            close_pos = prompt_text.find(model_spec.think_close)
            if open_pos != -1 and close_pos != -1 and close_pos > open_pos:
                s_tok = len(self.tokenizer.encode(prompt_text[:open_pos], add_special_tokens=True))
                e_tok = len(
                    self.tokenizer.encode(
                        prompt_text[: close_pos + len(model_spec.think_close)],
                        add_special_tokens=True,
                    )
                )
                # Build 2D binary attention mask hiding prior <think> keys during Turn-2 generation.
                mask = self._torch.ones((1, prompt_toks), dtype=self._torch.long, device=self.model.device)
                mask[0, s_tok:e_tok] = 0
                inputs["attention_mask"] = mask

        with self._torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0, prompt_toks:]
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        comp_toks = int(new_ids.shape[-1])
        finish_reason = "length" if comp_toks >= self.max_new_tokens_turn2 else "stop"
        return parse_reasoning_output(
            raw_text=raw_text,
            think_open=model_spec.think_open,
            think_close=model_spec.think_close,
            finish_reason=finish_reason,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            token_counter=self._token_len,
        )
