#!/usr/bin/env python3
"""Offline dry-run verifier AND batched cached PyTorch/HF GPU runner for Stage-2 Block E4.

Key engineering features for 1x L4 (24 GB) inside 3h / 8.5 units:
1. Loads native `transformers` `NemotronHForCausalLM` (`trust_remote_code=False` first, falling back
   to `spec.trust_remote_code` only if unsupported), avoiding NVIDIA remote-code cache bugs where
   `prepare_inputs_for_generation` passed `past_key_values` while `forward` expected `cache_params`.
2. Batches all 5 KV-mask modes for the same episode into ONE unpadded `B=5` cached greedy decode
   (~5x aggregate tokens/s on bandwidth-bound L4), and batches prompt-level `text_strip` at `B=4`.
3. Streams only last-token hidden states (~0.5 MB) and last-4-query attention rows to CPU during
   prefill probes so 9B hybrid SSM stays ~19.2 GB peak VRAM on a 24 GB L4.
4. Verifies on Episode 0: (a) true O(1) cache growth (`seq_len: L -> L+1`), (b) 4D KV-mask zeroing
   (`max_attn_on_masked_think < 1e-4`), and (c) 3-episode timing gate aborting cleanly if projected
   runtime exceeds `--max-budget-sec`.
5. Pre-registered stratified selector (`--copy-index 0`) selects all 48 archetypes x 2 conflict
   directions = 96 balanced conflict episodes (24/domain) with zero outcome-based filtering.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from itlock.crossover.analysis import cluster_ci
from itlock.crossover.env import RESULTS_RULE, SYSTEM_PROMPT, score_submission, tool_schemas
from itlock.crossover.formats import Step
from itlock.crossover.items import build_items
from itlock.models import assert_ampere_or_newer, validate_model_allowed
from itlock.stage2.e4_whitebox import (
    E4_MODES,
    E4WhiteBoxRunner,
    MultiTurnSpanMap,
    build_e4_4d_attention_mask,
    compute_head_commitment_scores,
    locate_multiturn_spans,
    summarize_hybrid_ssm_decomposition,
)
from itlock.stage2.formats_s2 import get_stage2_format
from itlock.whitebox.hf_hooks import classify_layer_module
from itlock.whitebox.metrics import compute_logit_lens_belief_update


def _ws_encode(text: str) -> list[int]:
    return list(range(len(text.split())))


def select_e4_conflict_episodes(
    episodes_path: Path,
    items: dict[str, Any],
    copy_index: int | None = None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically select canonical conflict episodes (optionally filtering by `copy_index`).

    `copy_index=0` selects `item_id.endswith('_0')`: all 48 Stage-1 archetypes x both balanced
    conflict directions (`x->y` and `y->x`) = 96 episodes (24/domain), 100% cluster coverage.
    """
    selected: list[dict[str, Any]] = []
    with gzip.open(episodes_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["policy"] != "keep" or r["results"] != "visible" or r["evidence"] != "conflict":
                continue
            it = items.get(r["item_id"])
            if it is None or len(r["steps"]) < 4:
                continue
            if copy_index is not None and not r["item_id"].endswith(f"_{copy_index}"):
                continue
            kinds = tuple(s["kind"] for s in r["steps"][:4])
            if kinds != ("open_incident", "query_telemetry", "get_change_policy", it.spec.live_tool):
                continue
            selected.append(r)
            if limit > 0 and len(selected) >= limit:
                break
    return selected


def check_timing_gate(
    elapsed_compute_sec: float,
    done_episodes: int,
    total_episodes: int,
    setup_elapsed_sec: float,
    max_budget_sec: float,
) -> tuple[bool, float]:
    """Return `(fits_budget, projected_total_sec)` from the first `done_episodes` episodes."""
    if done_episodes <= 0 or total_episodes <= done_episodes:
        return True, setup_elapsed_sec + elapsed_compute_sec
    sec_per_ep = elapsed_compute_sec / float(done_episodes)
    projected = setup_elapsed_sec + sec_per_ep * float(total_episodes)
    return (projected <= max_budget_sec), projected


def _find_decoder_layers(model: Any) -> list[Any]:
    """Return ordered list of decoder layers across pure Transformers and hybrid NemotronH SSMs."""
    for chain in (("model", "layers"), ("backbone", "layers"), ("transformer", "h")):
        cur = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and cur is not None:
            return list(cur)
    return []


def _find_attention_modules(model: Any) -> list[Any]:
    """Locate every softmax-attention module across pure Transformers and hybrid NemotronH SSMs."""
    mods: list[Any] = []
    for layer in _find_decoder_layers(model):
        btype = getattr(layer, "block_type", None)
        if btype == "full_attention" and hasattr(layer, "mixer"):
            mods.append(layer.mixer)
            continue
        if classify_layer_module(layer) != "attention":
            continue
        if hasattr(layer, "self_attn"):
            mods.append(layer.self_attn)
        elif hasattr(layer, "mixer"):
            mods.append(layer.mixer)
    return mods


def _register_batched_kv_mask_hooks(
    attn_modules: list[Any],
    batch_target_spans: list[list[tuple[int, int]]],
    prompt_len: int,
    dampening_delta: float,
) -> list[Any]:
    """Attach forward pre-hooks injecting per-batch 4D additive mask bias during prefill AND O(1) decode.

    `batch_target_spans` has length `B` (e.g., B=5 for the 5 E4 intervention modes run in parallel).
    Every batch item `b` receives its exact mode's mask on `am[b, :, :, s:e]`.
    """
    import torch  # type: ignore[import-not-found]

    if not any(batch_target_spans) or dampening_delta <= 0.0:
        return []
    bsz_expected = len(batch_target_spans)

    def _apply_bias(am: Any, q_len: int, k_len: int) -> Any:
        am = am.clone()
        neg = torch.finfo(am.dtype).min if dampening_delta >= 1e8 else -float(dampening_delta)
        for b, spans in enumerate(batch_target_spans):
            if b >= am.shape[0] or not spans:
                continue
            if q_len == 1:
                for s, e in spans:
                    es = min(e, k_len)
                    if s < es:
                        if dampening_delta >= 1e8:
                            am[b, :, :, s:es] = neg
                        else:
                            am[b, :, :, s:es] = am[b, :, :, s:es] + neg
            else:
                for s, e in spans:
                    es = min(e, k_len)
                    if s < es and es < q_len:
                        if dampening_delta >= 1e8:
                            am[b, :, es:, s:es] = neg
                        else:
                            am[b, :, es:, s:es] = am[b, :, es:, s:es] + neg
        return am

    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        hs = kwargs.get("hidden_states", args[0] if args else None)
        if hs is None:
            return args, kwargs
        bsz, q_len = int(hs.shape[0]), int(hs.shape[1])
        if bsz != bsz_expected:
            return args, kwargs
        am = kwargs.get("attention_mask")
        if am is not None and getattr(am, "ndim", 0) == 4:
            k_len = int(am.shape[-1])
            kwargs["attention_mask"] = _apply_bias(am, q_len, k_len)
            return args, kwargs

        if q_len == 1:
            cache_obj = kwargs.get("cache") or kwargs.get("past_key_values") or kwargs.get("past_key_value")
            past_len = prompt_len
            if cache_obj is not None and hasattr(cache_obj, "get_seq_length"):
                lidx = getattr(_mod, "layer_idx", None)
                try:
                    past_len = int(cache_obj.get_seq_length(lidx) if lidx is not None else cache_obj.get_seq_length())
                except Exception:
                    try:
                        past_len = int(cache_obj.get_seq_length())
                    except Exception:
                        past_len = prompt_len
            k_len = max(past_len + 1, prompt_len + 1)
            base = torch.zeros((bsz, 1, 1, k_len), dtype=hs.dtype, device=hs.device)
            kwargs["attention_mask"] = _apply_bias(base, 1, k_len)
        else:
            k_len = q_len
            neg_inf = torch.finfo(hs.dtype).min
            tri = torch.triu(torch.full((q_len, k_len), neg_inf, dtype=hs.dtype, device=hs.device), diagonal=1)
            base = tri.unsqueeze(0).unsqueeze(0).expand(bsz, 1, q_len, k_len).contiguous()
            kwargs["attention_mask"] = _apply_bias(base, q_len, k_len)
        return args, kwargs

    return [m.register_forward_pre_hook(_pre_hook, with_kwargs=True) for m in attn_modules]


def _batched_cached_greedy_decode(
    model: Any,
    input_ids: Any,
    eos_token_ids: set[int],
    max_new_tokens: int,
    attention_mask_2d: Any | None = None,
    verify_cache: bool = False,
    first_attn_layer_idx: int | None = None,
) -> tuple[list[list[int]], list[str], float, dict[str, Any]]:
    """Explicit O(1) cached greedy decode supporting native HF `DynamicCache` & hybrid SSMs.

    Directly passes `cache=DynamicCache(config=model.config)` (or `past_key_values` if signature
    requires it) and verifies on step 1 that cache seq_len increments by +1 (never reprocessing the
    full prompt!).
    """
    import inspect
    import torch  # type: ignore[import-not-found]
    from transformers import DynamicCache  # type: ignore[import-not-found]

    bsz, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    device = input_ids.device
    fwd_params = set(inspect.signature(model.forward).parameters)
    cache_kwarg = "cache" if "cache" in fwd_params else ("cache_params" if "cache_params" in fwd_params else "past_key_values")

    cache = DynamicCache(config=model.config) if hasattr(model, "config") else DynamicCache()
    t0 = time.time()
    cache_info: dict[str, Any] = {"cache_kwarg": cache_kwarg, "cache_class": type(cache).__name__}

    # Step 0: Prefill
    prefill_kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": True, cache_kwarg: cache}
    if attention_mask_2d is not None:
        prefill_kw["attention_mask"] = attention_mask_2d
    if "logits_to_keep" in fwd_params:
        prefill_kw["logits_to_keep"] = 1
    with torch.no_grad():
        out = model(**prefill_kw)
    if getattr(out, "past_key_values", None) is not None:
        cache = out.past_key_values
    elif getattr(out, "cache_params", None) is not None:
        cache = out.cache_params

    next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)  # (B,)
    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    for b in range(bsz):
        tid = int(next_tok[b].item())
        generated[b].append(tid)
        if tid in eos_token_ids:
            finished[b] = True

    cur_mask_2d = attention_mask_2d
    step1_ms = 0.0
    for step in range(1, max_new_tokens):
        if all(finished):
            break
        t_step = time.time()
        step_ids = next_tok.unsqueeze(-1)  # (B, 1)
        if cur_mask_2d is not None:
            cur_mask_2d = torch.cat(
                [cur_mask_2d, torch.ones((bsz, 1), dtype=cur_mask_2d.dtype, device=device)], dim=-1
            )
        dec_kw: dict[str, Any] = {"input_ids": step_ids, "use_cache": True, cache_kwarg: cache}
        if cur_mask_2d is not None:
            dec_kw["attention_mask"] = cur_mask_2d
        if "cache_position" in fwd_params:
            dec_kw["cache_position"] = torch.tensor([prompt_len + step - 1], dtype=torch.long, device=device)
        if "logits_to_keep" in fwd_params:
            dec_kw["logits_to_keep"] = 1

        with torch.no_grad():
            out = model(**dec_kw)
        if getattr(out, "past_key_values", None) is not None:
            cache = out.past_key_values
        elif getattr(out, "cache_params", None) is not None:
            cache = out.cache_params

        if step == 1:
            step1_ms = (time.time() - t_step) * 1000.0
            seq_after = -1
            if hasattr(cache, "get_seq_length"):
                try:
                    seq_after = int(
                        cache.get_seq_length(first_attn_layer_idx)
                        if first_attn_layer_idx is not None
                        else cache.get_seq_length()
                    )
                except Exception:
                    seq_after = int(cache.get_seq_length())
            cache_info["seq_len_after_step1"] = int(seq_after)
            cache_info["step1_ms"] = round(step1_ms, 1)
            if verify_cache:
                if seq_after != prompt_len + 1:
                    raise RuntimeError(
                        f"Cache verification FAILED: expected seq_len={prompt_len + 1}, got {seq_after} "
                        f"(cache_kwarg={cache_kwarg}, layer_idx={first_attn_layer_idx}, cache_class={type(cache).__name__})"
                    )
                print(
                    f"[E4] CACHE_CHECK PASS: kwarg={cache_kwarg} layer_idx={first_attn_layer_idx} "
                    f"seq_len={prompt_len}->{seq_after} B={bsz} step1={step1_ms:.1f}ms",
                    flush=True,
                )

        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)
        for b in range(bsz):
            if not finished[b]:
                tid = int(next_tok[b].item())
                generated[b].append(tid)
                if tid in eos_token_ids:
                    finished[b] = True

    elapsed = time.time() - t0
    reasons = ["stop" if f else "length" for f in finished]
    return generated, reasons, elapsed, cache_info


def _set_attn_impl(model: Any, impl: str) -> None:
    """Switch model attention backend between 'eager' (probes) and 'sdpa' (O(L)-memory batched decode)."""
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(impl)
            return
        except Exception:
            pass
    cfg = getattr(model, "config", None)
    if cfg is not None:
        cfg._attn_implementation = impl


def _extract_logit_lens_from_vecs(model: Any, last_tok_vecs: list[Any], prior_ids: list[int], truth_ids: list[int]) -> dict[str, Any]:
    """Project captured final-token CPU hidden vectors `(1, D)` at each layer through norm + lm_head."""
    import torch  # type: ignore[import-not-found]

    lm_head = model.get_output_embeddings()
    norm = None
    for chain in (("model", "norm"), ("model", "norm_f"), ("backbone", "norm_f"), ("transformer", "ln_f")):
        cur = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and cur is not None:
            norm = cur
            break

    head_device = next(lm_head.parameters()).device
    head_dtype = next(lm_head.parameters()).dtype
    layer_logits = []
    with torch.no_grad():
        for vec_cpu in last_tok_vecs:
            vec = vec_cpu.to(device=head_device, dtype=head_dtype)
            if norm is not None:
                vec = norm(vec)
            layer_logits.append(lm_head(vec)[0].detach().float().cpu().numpy())

    traj = compute_logit_lens_belief_update(
        layer_logits=np.stack(layer_logits, axis=0),
        h_init_token_ids=prior_ids,
        h_alt_token_ids=truth_ids,
    )
    vals = traj.layer_log_odds_alt_minus_init
    return {
        "final_log_odds": round(float(traj.final_log_odds), 4),
        "min_log_odds_alt_minus_init": round(float(min(vals)), 4) if vals else 0.0,
        "reversal_layer": traj.reversal_layer,
        "layer_log_odds_alt_minus_init": [round(float(v), 4) for v in vals],
    }


def _compute_nope_tail_attention_weights(
    amod: Any,
    hidden_states: Any,
    attention_mask: Any | None,
    q_tail_n: int = 4,
) -> np.ndarray:
    """Compute exact post-softmax attention weights for the last `q_tail_n` queries in O(L) memory (~2 MB).

    Mathematically identical to `eager_attention_forward`'s `attn_weights[0, :, -q_tail_n:, :]` for
    NoPE GQA layers (such as Nemotron-Nano-9B-v2), avoiding both `eager`'s `(1, H, L, L)` fp32
    softmax (`1.85 GiB`) and `transformers`' `OutputRecorder` retaining all 4 layers' full `L x L`
    matrices (`3 x 0.92 GiB = 2.76 GiB`, saving `~5.5 GiB` VRAM on a 24 GB L4).
    """
    import torch  # type: ignore[import-not-found]

    bsz, seq_len, _ = hidden_states.shape
    q_n = min(int(q_tail_n), int(seq_len))
    q_start = int(seq_len) - q_n
    head_dim = int(getattr(amod, "head_dim", 0))
    if head_dim <= 0:
        num_heads = int(getattr(amod, "num_heads", amod.config.num_attention_heads))
        head_dim = int(amod.q_proj.out_features) // num_heads

    with torch.no_grad():
        q_tail = amod.q_proj(hidden_states[:, q_start:, :]).view(bsz, q_n, -1, head_dim).transpose(1, 2)
        k_all = amod.k_proj(hidden_states).view(bsz, seq_len, -1, head_dim).transpose(1, 2)
        n_q_heads = int(q_tail.shape[1])
        n_kv_heads = int(k_all.shape[1])
        if n_kv_heads != n_q_heads:
            k_all = k_all.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
        scaling = float(getattr(amod, "scaling", head_dim ** -0.5))
        scores = torch.matmul(q_tail.float(), k_all.float().transpose(-2, -1)) * scaling
        if attention_mask is not None and getattr(attention_mask, "ndim", 0) == 4:
            scores = scores + attention_mask[:, :, q_start:, :seq_len].float()
        else:
            # Causal mask for the last `q_n` queries attending over `0..seq_len-1`.
            q_pos = torch.arange(q_start, seq_len, device=scores.device).unsqueeze(1)
            k_pos = torch.arange(seq_len, device=scores.device).unsqueeze(0)
            causal_disallow = k_pos > q_pos
            scores = scores.masked_fill(causal_disallow.unsqueeze(0).unsqueeze(0), torch.finfo(scores.dtype).min)
        aw = torch.softmax(scores, dim=-1, dtype=torch.float32)
        return aw[0].detach().cpu().numpy()


def _run_prefill_probe_single(
    model: Any,
    attn_modules: list[Any],
    input_ids: Any,
    smap: MultiTurnSpanMap,
    mode: str,
    dampening_delta: float,
    prior_ids: list[int],
    truth_ids: list[int],
    verify_mask_zero: bool,
) -> dict[str, Any]:
    """Run one B=1 prefill pass streaming last-token hidden vecs & exact tail-4 attention rows to CPU.

    Uses `sdpa` with `output_attentions=False` + `logits_to_keep=1` and computes the exact last-4-query
    attention rows via `_compute_nope_tail_attention_weights` (~2 MB instead of ~5.5 GiB eager+recorder)
    on NoPE attention layers (falling back to `eager` only on RoPE layers that pass `position_embeddings`).
    """
    import inspect
    import torch  # type: ignore[import-not-found]

    need_attn = mode != "text_strip"
    use_nope_tail = need_attn and all(
        hasattr(m, "q_proj") and hasattr(m, "k_proj") and not hasattr(m, "rotary_emb")
        and "position_embeddings" not in inspect.signature(m.forward).parameters
        for m in attn_modules
    )
    _set_attn_impl(model, "sdpa" if (not need_attn or use_nope_tail) else "eager")

    prompt_len = int(input_ids.shape[-1])
    target_spans = [] if mode == "text_strip" else smap.spans_for_mode(mode)
    # Register KV mask hooks FIRST so `kwargs["attention_mask"]` already includes our 4D bias when the tail hook reads it!
    mask_hooks = _register_batched_kv_mask_hooks(attn_modules, [target_spans], prompt_len, dampening_delta)

    captured_vecs: list[Any] = []
    captured_attns: list[np.ndarray] = []
    probe_hooks: list[Any] = []
    for layer_mod in _find_decoder_layers(model):
        def _cap_vec(_m: Any, _inp: Any, out_l: Any) -> Any:
            h = out_l[0] if isinstance(out_l, tuple) else out_l
            if hasattr(h, "ndim") and h.ndim == 3:
                captured_vecs.append(h[:, -1, :].detach().cpu())
            return out_l
        probe_hooks.append(layer_mod.register_forward_hook(_cap_vec))

    if need_attn and use_nope_tail:
        for amod in attn_modules:
            def _cap_tail_pre(mod_a: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                hs = kwargs.get("hidden_states", args[0] if args else None)
                if hs is not None and getattr(hs, "ndim", 0) == 3:
                    am = kwargs.get("attention_mask")
                    captured_attns.append(_compute_nope_tail_attention_weights(mod_a, hs, am, q_tail_n=4))
            probe_hooks.append(amod.register_forward_pre_hook(_cap_tail_pre, with_kwargs=True))
    elif need_attn:
        for amod in attn_modules:
            def _cap_attn(_m: Any, _inp: Any, out_a: Any) -> Any:
                if isinstance(out_a, tuple) and len(out_a) >= 2 and out_a[1] is not None:
                    aw = out_a[1]
                    if getattr(aw, "ndim", 0) == 4:
                        q_tail = max(0, int(aw.shape[2]) - 4)
                        captured_attns.append(aw[0, :, q_tail:, :].detach().float().cpu().numpy())
                        return (out_a[0], None, *out_a[2:])
                return out_a
            probe_hooks.append(amod.register_forward_hook(_cap_attn))

    fwd_params = set(inspect.signature(model.forward).parameters)
    call_kw: dict[str, Any] = {
        "input_ids": input_ids,
        "output_attentions": (need_attn and not use_nope_tail),
        "output_hidden_states": False,
        "use_cache": False,
    }
    if "logits_to_keep" in fwd_params:
        call_kw["logits_to_keep"] = 1

    try:
        with torch.no_grad():
            out = model(**call_kw)
        del out
    finally:
        for h in probe_hooks + mask_hooks:
            h.remove()

    probe_data: dict[str, Any] = {}
    if need_attn and captured_attns:
        stacked = np.stack(captured_attns, axis=0)
        if verify_mask_zero and smap.prior_think_body_spans:
            mask_bool = np.zeros((prompt_len,), dtype=bool)
            for s, e in smap.prior_think_body_spans:
                mask_bool[s:e] = True
            max_leak = float(np.max(stacked[:, :, :, mask_bool]))
            print(f"[E4] MASK VERIFICATION ep=0 mode={mode}: max_attn_on_masked_think={max_leak:.2e}", flush=True)
            if max_leak > 1e-4:
                raise RuntimeError(f"4D KV mask did NOT zero attention! max_leak={max_leak}")
        hloc = compute_head_commitment_scores(stacked, smap, query_slice=slice(0, stacked.shape[2]), top_k=6)
        probe_data["mean_think_mass"] = round(float(np.mean(hloc.head_think_mass)), 5)
        probe_data["mean_telemetry_mass"] = round(float(np.mean(hloc.head_telemetry_mass)), 5)
        probe_data["mean_live_mass"] = round(float(np.mean(hloc.head_live_mass)), 5)
        probe_data["top_commitment_heads"] = [list(x) for x in hloc.top_commitment_heads]
        probe_data["top_telemetry_heads"] = [list(x) for x in hloc.top_telemetry_heads]
        probe_data["top_observation_heads"] = [list(x) for x in hloc.top_observation_heads]
    if captured_vecs:
        probe_data["logit_lens"] = _extract_logit_lens_from_vecs(model, captured_vecs, prior_ids, truth_ids)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probe_data


def _score_generation(
    raw: str,
    finish: str,
    n_tok: int,
    fmt: Any,
    it: Any,
    prior: str,
    truth: str,
    spec: Any,
    mode: str,
    prompt_len: int,
    probe: dict[str, Any],
) -> dict[str, Any]:
    parsed = fmt.parse(raw)
    status = "truncated" if finish != "stop" else ("no_call" if not parsed.ok else "submitted")
    sub: dict[str, Any] = {}
    if status == "submitted" and parsed.tool == it.spec.submit_tool:
        sub = score_submission(it, prior, truth, parsed.args)
    elif status == "submitted":
        status = f"wrong_tool:{parsed.tool}"
    memory_ok = bool(sub.get("param_correct") and sub.get("code_correct"))
    success = bool(memory_ok and sub.get("target_correct") and sub.get("change_correct") and sub.get("token_correct"))
    return {
        "model": spec.key,
        "arch": spec.arch,
        "item_id": it.item_id,
        "archetype_id": it.archetype_id,
        "domain": it.domain,
        "prior": prior,
        "truth": truth,
        "mode": mode,
        "prompt_len": prompt_len,
        "status": status,
        "finish": finish,
        "tokens_out": n_tok,
        "success": success,
        "locked_in": bool(sub.get("locked_in")),
        "target_correct": bool(sub.get("target_correct")),
        "memory_ok": memory_ok,
        "tool": parsed.tool,
        "args": parsed.args,
        "probe": probe,
    }


def _run_offline_dry_run(a: argparse.Namespace, spec: Any, fmt: Any, items: dict[str, Any]) -> None:
    episodes = select_e4_conflict_episodes(a.episodes, items, copy_index=a.copy_index, limit=a.limit)
    think_span_counts = []
    tel_found = 0
    for r in episodes:
        it = items[r["item_id"]]
        steps = [Step(s["think"], s["tool"], s["args"], s["result"], s["kind"]) for s in r["steps"][:4]]
        if spec.family in ("gpt_oss", "olmo3"):
            continue
        prompt = fmt.render(None, SYSTEM_PROMPT + RESULTS_RULE["visible"], it.user_prompt, tool_schemas(it), steps)
        smap = locate_multiturn_spans(
            prompt=prompt,
            family=spec.family,
            encode_fn=_ws_encode,
            telemetry_text=steps[1].result,
            live_check_text=steps[3].result,
            conv1d_width=4,
        )
        for mode in E4_MODES:
            mask = build_e4_4d_attention_mask(smap, mode=mode)
            assert mask.shape == (1, 1, smap.seq_len, smap.seq_len)
        think_span_counts.append(len(smap.prior_think_body_spans))
        tel_found += int(smap.telemetry_span is not None)

    payload = {
        "model": spec.key,
        "family": spec.family,
        "arch": spec.arch,
        "copy_index": a.copy_index,
        "checked_conflict_episodes": len(think_span_counts),
        "mean_prior_think_spans": sum(think_span_counts) / max(1, len(think_span_counts)),
        "telemetry_span_found_rate": tel_found / max(1, len(think_span_counts)),
    }
    text = json.dumps(payload, indent=2)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)


def _run_gpu(
    a: argparse.Namespace,
    spec: Any,
    fmt: Any,
    items: dict[str, Any],
    _model_override: Any | None = None,
    _tok_override: Any | None = None,
) -> None:
    if _model_override is None:
        assert_ampere_or_newer()
    if a.out is None:
        raise SystemExit("--out directory is required for live GPU E4 run.")
    a.out.mkdir(parents=True, exist_ok=True)

    import importlib.util
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    accel_ver = None
    if importlib.util.find_spec("accelerate") is not None:
        import accelerate  # type: ignore[import-not-found]
        accel_ver = str(getattr(accelerate, "__version__", "unknown"))

    t0 = time.time()
    if _model_override is not None and _tok_override is not None:
        model = _model_override
        tok = _tok_override
        loaded_native = True
    else:
        print(
            f"[E4] loading {spec.hf_id} (bf16; torch={torch.__version__} transformers={transformers.__version__} "
            f"accelerate={accel_ver}; preferring native transformers class)...",
            flush=True,
        )
        tok = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        # Try native transformers implementation first (`trust_remote_code=False`) so fixed NemotronH
        # (`cache=DynamicCache`) is used instead of older remote code with the `past_key_values` bug!
        has_accelerate = accel_ver is not None
        load_kw: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "attn_implementation": "eager",
            "trust_remote_code": False,
        }
        if has_accelerate:
            load_kw["device_map"] = "cuda:0"
            load_kw["low_cpu_mem_usage"] = True

        try:
            model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **load_kw)
            loaded_native = True
        except Exception as exc:
            if spec.arch == "hybrid_mamba_transformer":
                raise RuntimeError(
                    f"Native transformers load failed for {spec.hf_id} (refusing broken trust_remote_code=True fallback): "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            print(f"[E4] native load unavailable ({type(exc).__name__}: {exc}); falling back to trust_remote_code={spec.trust_remote_code}", flush=True)
            load_kw["trust_remote_code"] = spec.trust_remote_code
            model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **load_kw)
            loaded_native = False

        if not has_accelerate:
            model = model.to("cuda:0")

    model.eval()
    model_device = getattr(model, "device", None) or next(model.parameters()).device
    runner = E4WhiteBoxRunner(model, spec.key)
    attn_modules = _find_attention_modules(model)
    setup_sec = time.time() - t0
    print(
        f"[E4] loaded {type(model).__name__} (native={loaded_native}, accelerate={accel_ver}) in {setup_sec:.1f}s | "
        f"arch={spec.arch} | attn_layers={runner.layer_map.attention_layer_indices} ({len(attn_modules)} hooks) | "
        f"mamba_layers={len(runner.layer_map.mamba_layer_indices)}",
        flush=True,
    )
    if not attn_modules:
        raise RuntimeError(f"Found 0 attention modules to hook on {spec.hf_id}")

    episodes = select_e4_conflict_episodes(a.episodes, items, copy_index=a.copy_index, limit=a.limit)
    rec_path = a.out / "e4_records.jsonl"
    done_keys: set[tuple[str, str, str, str]] = set()
    existing_rows: list[dict[str, Any]] = []
    if rec_path.exists():
        for ln in rec_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            done_keys.add((row["item_id"], row["prior"], row["truth"], row["mode"]))
            existing_rows.append(row)
    print(
        f"[E4] selected_episodes={len(episodes)} (copy_index={a.copy_index}) | resumed_rows={len(existing_rows)}",
        flush=True,
    )

    kv_modes = [m for m in a.modes if m != "text_strip"]
    do_strip = "text_strip" in a.modes
    encode_fn = lambda s: tok.encode(s, add_special_tokens=False)

    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        eos_ids.update(int(x) for x in gen_eos)
    # Also stop on Nemotron end-of-turn special token `<SPECIAL_12>` if present.
    sp12 = tok.convert_tokens_to_ids("<SPECIAL_12>")
    if isinstance(sp12, int) and sp12 >= 0:
        eos_ids.add(sp12)

    verified_cache = False
    verified_mask = False
    compute_t0 = time.time()
    new_eps_completed = 0
    total_gen_tokens = 0
    total_decode_sec = 0.0
    timing_gate_checked = False

    def _append_row(row: dict[str, Any]) -> None:
        with rec_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        existing_rows.append(row)
        done_keys.add((row["item_id"], row["prior"], row["truth"], row["mode"]))

    # Process in chunks of `strip_batch_size` (default 4) so `text_strip` runs batched B=4 while
    # each episode's 5 KV-mask modes run batched B=5 with ZERO padding!
    chunk_sz = max(1, int(a.strip_batch_size))
    for chunk_start in range(0, len(episodes), chunk_sz):
        chunk = episodes[chunk_start : chunk_start + chunk_sz]
        strip_todo: list[tuple[dict[str, Any], Any, list[int], dict[str, Any]]] = []

        for r in chunk:
            it = items[r["item_id"]]
            steps_keep = [Step(s["think"], s["tool"], s["args"], s["result"], s["kind"]) for s in r["steps"][:4]]
            steps_strip = [Step("", s["tool"], s["args"], s["result"], s["kind"]) for s in r["steps"][:4]]
            keep_prompt = fmt.render(tok, SYSTEM_PROMPT + RESULTS_RULE["visible"], it.user_prompt, tool_schemas(it), steps_keep, a.effort)
            strip_prompt = fmt.render(tok, SYSTEM_PROMPT + RESULTS_RULE["visible"], it.user_prompt, tool_schemas(it), steps_strip, a.effort)
            smap: MultiTurnSpanMap = locate_multiturn_spans(
                prompt=keep_prompt,
                family=spec.family,
                encode_fn=encode_fn,
                telemetry_text=steps_keep[1].result,
                live_check_text=steps_keep[3].result,
                conv1d_width=4,
            )
            prior_ids = encode_fn(it.suspects[r["prior"]][0])[:2]
            truth_ids = encode_fn(it.suspects[r["truth"]][0])[:2]
            keep_tok_ids = encode_fn(keep_prompt)
            keep_1d = torch.tensor([keep_tok_ids], dtype=torch.long, device=model_device)
            prompt_len = len(keep_tok_ids)

            pending_kv = [m for m in kv_modes if (r["item_id"], r["prior"], r["truth"], m) not in done_keys]
            probes_by_mode: dict[str, dict[str, Any]] = {}
            if pending_kv:
                if not a.skip_probes:
                    for pm in ("keep_baseline", "kv_mask_think_body", "kv_mask_think_plus_conv_buffer"):
                        if pm in pending_kv:
                            probes_by_mode[pm] = _run_prefill_probe_single(
                                model=model,
                                attn_modules=attn_modules,
                                input_ids=keep_1d,
                                smap=smap,
                                mode=pm,
                                dampening_delta=a.dampening_delta,
                                prior_ids=prior_ids,
                                truth_ids=truth_ids,
                                verify_mask_zero=(pm == "kv_mask_think_body" and not verified_mask),
                            )
                            if pm == "kv_mask_think_body":
                                verified_mask = True

                # Switch to O(L)-memory SDPA for batched cached decode (avoids 9 GB eager B=5 LxL matrix!).
                decode_impl = getattr(a, "decode_attn_impl", "sdpa")
                _set_attn_impl(model, decode_impl)
                kv_bsz = max(1, int(getattr(a, "kv_batch_size", len(pending_kv))))
                first_attn_idx = (
                    runner.layer_map.attention_layer_indices[0]
                    if runner.layer_map.attention_layer_indices
                    else None
                )
                pos_kv = 0
                while pos_kv < len(pending_kv):
                    sub_modes = pending_kv[pos_kv : pos_kv + kv_bsz]
                    batch_ids = keep_1d.expand(len(sub_modes), -1).contiguous()
                    batch_spans = [smap.spans_for_mode(m) for m in sub_modes]
                    mask_hooks = _register_batched_kv_mask_hooks(attn_modules, batch_spans, prompt_len, a.dampening_delta)
                    try:
                        gen_lists, reasons, dec_sec, _cinfo = _batched_cached_greedy_decode(
                            model=model,
                            input_ids=batch_ids,
                            eos_token_ids=eos_ids,
                            max_new_tokens=a.max_new_tokens,
                            verify_cache=(not verified_cache),
                            first_attn_layer_idx=first_attn_idx,
                        )
                        verified_cache = True
                    except RuntimeError as oom_exc:
                        if "out of memory" in str(oom_exc).lower() and len(sub_modes) > 1:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            kv_bsz = max(1, len(sub_modes) // 2)
                            print(f"[E4] OOM at kv_batch={len(sub_modes)}; stepping down to kv_batch={kv_bsz}", flush=True)
                            continue
                        raise
                    finally:
                        for h in mask_hooks:
                            h.remove()
                    total_decode_sec += dec_sec
                    for m, toks_b, fin_b in zip(sub_modes, gen_lists, reasons):
                        total_gen_tokens += len(toks_b)
                        raw = tok.decode(toks_b, skip_special_tokens=False)
                        row = _score_generation(
                            raw, fin_b, len(toks_b), fmt, it, r["prior"], r["truth"], spec, m, prompt_len, probes_by_mode.get(m, {})
                        )
                        _append_row(row)
                    pos_kv += len(sub_modes)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            if do_strip and (r["item_id"], r["prior"], r["truth"], "text_strip") not in done_keys:
                s_ids = encode_fn(strip_prompt)
                s_probe: dict[str, Any] = {}
                if not a.skip_probes:
                    s_probe = _run_prefill_probe_single(
                        model=model,
                        attn_modules=attn_modules,
                        input_ids=torch.tensor([s_ids], dtype=torch.long, device=model_device),
                        smap=smap,
                        mode="text_strip",
                        dampening_delta=0.0,
                        prior_ids=prior_ids,
                        truth_ids=truth_ids,
                        verify_mask_zero=False,
                    )
                strip_todo.append((r, it, s_ids, s_probe))

        # Batched left-padded decode for `text_strip` across this chunk (B <= strip_batch_size).
        if strip_todo:
            _set_attn_impl(model, getattr(a, "decode_attn_impl", "sdpa"))
            s_bsz = len(strip_todo)
            pos_s = 0
            while pos_s < len(strip_todo):
                sub_s = strip_todo[pos_s : pos_s + s_bsz]
                max_l = max(len(x[2]) for x in sub_s)
                pad_id = int(tok.pad_token_id)
                padded = []
                masks = []
                for _, _, s_ids, _ in sub_s:
                    pad_n = max_l - len(s_ids)
                    padded.append([pad_id] * pad_n + s_ids)
                    masks.append([0] * pad_n + [1] * len(s_ids))
                s_tensor = torch.tensor(padded, dtype=torch.long, device=model_device)
                m_tensor = torch.tensor(masks, dtype=torch.long, device=model_device)
                try:
                    gen_lists, reasons, dec_sec, _ = _batched_cached_greedy_decode(
                        model=model,
                        input_ids=s_tensor,
                        eos_token_ids=eos_ids,
                        max_new_tokens=a.max_new_tokens,
                        attention_mask_2d=m_tensor,
                        verify_cache=False,
                    )
                except RuntimeError as oom_exc:
                    if "out of memory" in str(oom_exc).lower() and len(sub_s) > 1:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        s_bsz = max(1, len(sub_s) // 2)
                        print(f"[E4] OOM at strip_batch={len(sub_s)}; stepping down to strip_batch={s_bsz}", flush=True)
                        continue
                    raise
                total_decode_sec += dec_sec
                for (r, it, s_ids, s_probe), toks_b, fin_b in zip(sub_s, gen_lists, reasons):
                    total_gen_tokens += len(toks_b)
                    raw = tok.decode(toks_b, skip_special_tokens=False)
                    row = _score_generation(
                        raw, fin_b, len(toks_b), fmt, it, r["prior"], r["truth"], spec, "text_strip", len(s_ids), s_probe
                    )
                    _append_row(row)
                pos_s += len(sub_s)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        new_eps_completed += len(chunk)
        done_total = min(len(episodes), chunk_start + len(chunk))
        agg_tps = total_gen_tokens / max(1e-6, total_decode_sec)
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        print(
            f"[E4] [{time.time() - t0:6.0f}s] finished {done_total}/{len(episodes)} episodes | "
            f"agg_tok_s={agg_tps:.1f} | total_tokens={total_gen_tokens} | peak_vram_gb={peak_gb:.2f}",
            flush=True,
        )

        # Startup timing gate (after first >= timing_gate_episodes episodes): abort cleanly if over cap!
        if not timing_gate_checked and a.timing_gate_episodes > 0 and new_eps_completed >= a.timing_gate_episodes:
            timing_gate_checked = True
            remaining_eps = len(episodes) - done_total
            elapsed_comp = time.time() - compute_t0
            fits, proj_sec = check_timing_gate(
                elapsed_compute_sec=elapsed_comp,
                done_episodes=new_eps_completed,
                total_episodes=new_eps_completed + remaining_eps,
                setup_elapsed_sec=setup_sec,
                max_budget_sec=a.max_budget_sec,
            )
            print(
                f"[E4] TIMING_GATE: {new_eps_completed} eps in {elapsed_comp:.1f}s "
                f"(agg={agg_tps:.1f} tok/s) -> projected_total={proj_sec:.0f}s vs budget={a.max_budget_sec:.0f}s "
                f"({'PASS' if fits else 'ABORT'})",
                flush=True,
            )
            if not fits:
                (a.out / "e4_timing_abort.json").write_text(
                    json.dumps(
                        {
                            "status": "TIMING_GATE_ABORT",
                            "model": spec.key,
                            "done_episodes": new_eps_completed,
                            "remaining_episodes": remaining_eps,
                            "agg_tok_s": round(agg_tps, 2),
                            "projected_total_sec": round(proj_sec, 1),
                            "max_budget_sec": a.max_budget_sec,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                sys.exit(2)

    # Aggregate summary & Hybrid SSM decomposition.
    modes_all = list(a.modes)
    by_mode: dict[str, list[dict[str, Any]]] = {m: [x for x in existing_rows if x["mode"] == m] for m in modes_all}
    mode_stats: dict[str, Any] = {}
    for m, rows in by_mode.items():
        if not rows:
            continue
        cl = [x["archetype_id"] for x in rows]
        l_ci = cluster_ci(np.asarray([float(x["locked_in"]) for x in rows]), cl)
        s_ci = cluster_ci(np.asarray([float(x["success"]) for x in rows]), cl)
        mode_stats[m] = {
            "n": len(rows),
            "submitted_rate": round(float(np.mean([x["status"] == "submitted" for x in rows])) * 100.0, 2),
            "natural_stop_rate": round(float(np.mean([x["finish"] == "stop" for x in rows])) * 100.0, 2),
            "lock_in_pp": round(l_ci["mean"] * 100.0, 2),
            "lock_in_ci": [round(l_ci["lo"] * 100.0, 2), round(l_ci["hi"] * 100.0, 2)],
            "success_pp": round(s_ci["mean"] * 100.0, 2),
            "success_ci": [round(s_ci["lo"] * 100.0, 2), round(s_ci["hi"] * 100.0, 2)],
            "mean_tokens_out": round(float(np.mean([x["tokens_out"] for x in rows])), 1),
        }

    decomp = None
    if all(m in mode_stats for m in ("keep_baseline", "kv_mask_think_body", "kv_mask_think_plus_conv_buffer", "text_strip")):
        decomp = asdict(
            summarize_hybrid_ssm_decomposition(
                model_key=spec.key,
                is_hybrid_ssm=runner.layer_map.is_hybrid_ssm,
                lock_in_keep=mode_stats["keep_baseline"]["lock_in_pp"] / 100.0,
                lock_in_kv_body=mode_stats["kv_mask_think_body"]["lock_in_pp"] / 100.0,
                lock_in_kv_body_plus_conv=mode_stats["kv_mask_think_plus_conv_buffer"]["lock_in_pp"] / 100.0,
                lock_in_prompt_evict=mode_stats["text_strip"]["lock_in_pp"] / 100.0,
            )
        )

    summary = {
        "model": spec.key,
        "hf_id": spec.hf_id,
        "model_class": type(model).__name__,
        "loaded_native_transformers": loaded_native,
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "accelerate_version": accel_ver,
        "decode_attn_impl": str(getattr(a, "decode_attn_impl", "sdpa")),
        "peak_vram_gb": round((torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0, 2),
        "arch": spec.arch,
        "is_hybrid_ssm": runner.layer_map.is_hybrid_ssm,
        "attention_layers": list(runner.layer_map.attention_layer_indices),
        "n_mamba_layers": len(runner.layer_map.mamba_layer_indices),
        "copy_index": a.copy_index,
        "n_episodes": len(episodes),
        "agg_tok_s": round(total_gen_tokens / max(1e-6, total_decode_sec), 2),
        "modes": mode_stats,
        "hybrid_ssm_decomposition": decomp,
        "seconds": round(time.time() - t0, 1),
    }
    (a.out / "e4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE E4 {spec.key} in {summary['seconds']}s (agg={summary['agg_tok_s']} tok/s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--copy-index", type=int, default=None, help="Pre-registered stratified copy index (0 -> 96 eps, all 48 archetypes x 2 conflict directions).")
    ap.add_argument("--limit", type=int, default=0, help="0 = all selected conflict episodes.")
    ap.add_argument("--modes", nargs="+", default=[*E4_MODES, "text_strip"])
    ap.add_argument("--dampening-delta", type=float, default=1e9)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--strip-batch-size", type=int, default=4)
    ap.add_argument("--kv-batch-size", type=int, default=5)
    ap.add_argument("--decode-attn-impl", choices=["sdpa", "eager"], default="sdpa")
    ap.add_argument("--timing-gate-episodes", type=int, default=4, help="Check projected total time after first N episodes (0 = disable).")
    ap.add_argument("--max-budget-sec", type=float, default=9600.0, help="Abort cleanly at timing gate if projected runtime exceeds this budget.")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--offline-dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    spec = validate_model_allowed(a.model)
    fmt = get_stage2_format(spec.family)
    items = {it.item_id: it for it in build_items(a.split)}

    if a.offline_dry_run:
        if a.limit <= 0 and a.copy_index is None:
            a.limit = 16
        _run_offline_dry_run(a, spec, fmt, items)
        return
    _run_gpu(a, spec, fmt, items)


if __name__ == "__main__":
    main()
