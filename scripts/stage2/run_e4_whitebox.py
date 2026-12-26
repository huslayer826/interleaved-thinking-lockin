#!/usr/bin/env python3
"""Offline dry-run verifier AND live PyTorch/HF GPU runner for Stage-2 Block E4 white-box interventions.

Supports:
- `--offline-dry-run`: zero GPU, verifies exact multi-turn span localization and 4D KV masks on
  real Stage-1 transcripts.
- Live GPU mode (no `--offline-dry-run`): loads an allowlisted non-Qwen HF CausalLM on SM >= 8.0
  with `attn_implementation="eager"` and `bfloat16`, runs all 5 additive 4D KV-mask modes plus
  prompt-level `text_strip` on saved Turn-5 conflict episodes, extracts per-head attention mass
  (CAI/TAI/OAI) and layer-wise logit-lens belief updates, verifies mask non-leakage on episode 0,
  and checkpoints every episode to `<out>/e4_records.jsonl` for clean resume.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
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
        if classify_layer_module(layer) != "attention":
            continue
        if hasattr(layer, "self_attn"):
            mods.append(layer.self_attn)
        elif hasattr(layer, "mixer"):
            mods.append(layer.mixer)
    return mods


def _register_kv_mask_hooks(
    attn_modules: list[Any],
    target_spans: list[tuple[int, int]],
    prompt_len: int,
    dampening_delta: float,
) -> list[Any]:
    """Attach forward pre-hooks injecting exact 4D additive mask bias during prefill AND KV-cached decode."""
    import torch  # type: ignore[import-not-found]

    if not target_spans or dampening_delta <= 0.0:
        return []

    def _apply_bias(am: Any, q_len: int, k_len: int) -> Any:
        am = am.clone()
        neg = torch.finfo(am.dtype).min if dampening_delta >= 1e8 else -float(dampening_delta)
        if q_len == 1:
            # Autoregressive decode step: new query is strictly after the entire prompt.
            for s, e in target_spans:
                es = min(e, k_len)
                if s < es:
                    if dampening_delta >= 1e8:
                        am[:, :, :, s:es] = neg
                    else:
                        am[:, :, :, s:es] = am[:, :, :, s:es] + neg
        else:
            # Prefill pass: causal post-span masking (`q >= e` cannot attend to `[s, e)`).
            for s, e in target_spans:
                es = min(e, k_len)
                if s < es and es < q_len:
                    if dampening_delta >= 1e8:
                        am[:, :, es:, s:es] = neg
                    else:
                        am[:, :, es:, s:es] = am[:, :, es:, s:es] + neg
        return am

    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        hs = kwargs.get("hidden_states", args[0] if args else None)
        if hs is None:
            return args, kwargs
        q_len = int(hs.shape[1])
        am = kwargs.get("attention_mask")
        if am is not None and getattr(am, "ndim", 0) == 4:
            k_len = int(am.shape[-1])
            kwargs["attention_mask"] = _apply_bias(am, q_len, k_len)
            return args, kwargs

        # Construct causal 4D mask when HF passes `attention_mask=None` (batch_size=1 unpadded).
        if q_len == 1:
            pkv = kwargs.get("past_key_values") or kwargs.get("past_key_value")
            past_len = prompt_len
            if pkv is not None and hasattr(pkv, "get_seq_length"):
                try:
                    past_len = int(pkv.get_seq_length())
                except Exception:
                    past_len = prompt_len
            k_len = max(past_len + 1, prompt_len + 1)
            base = torch.zeros((hs.shape[0], 1, 1, k_len), dtype=hs.dtype, device=hs.device)
            kwargs["attention_mask"] = _apply_bias(base, 1, k_len)
        else:
            k_len = q_len
            neg_inf = torch.finfo(hs.dtype).min
            tri = torch.triu(torch.full((q_len, k_len), neg_inf, dtype=hs.dtype, device=hs.device), diagonal=1)
            base = tri.unsqueeze(0).unsqueeze(0).expand(hs.shape[0], 1, q_len, k_len)
            kwargs["attention_mask"] = _apply_bias(base, q_len, k_len)
        return args, kwargs

    return [m.register_forward_pre_hook(_pre_hook, with_kwargs=True) for m in attn_modules]


def _extract_logit_lens_from_vecs(model: Any, last_tok_vecs: list[Any], prior_ids: list[int], truth_ids: list[int]) -> dict[str, Any]:
    """Project captured final-token CPU hidden vectors `(1, D)` at each layer through norm + lm_head.

    Captures only the last token per layer (~0.5 MB total vs. ~1.9 GB for full `output_hidden_states`),
    allowing 9B hybrid SSM E4 probes to fit comfortably on a 24 GB L4 GPU.
    """
    import torch  # type: ignore[import-not-found]

    lm_head = model.get_output_embeddings()
    norm = None
    for chain in (("model", "norm"), ("backbone", "norm_f"), ("transformer", "ln_f")):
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
    return {
        "final_log_odds": round(float(traj.final_log_odds), 4),
        "peak_init_log_odds": round(float(traj.peak_init_log_odds), 4),
        "reversal_layer": traj.reversal_layer,
        "layer_log_odds": [round(float(v), 4) for v in traj.layer_log_odds],
    }


def _run_offline_dry_run(a: argparse.Namespace, spec: Any, fmt: Any, items: dict[str, Any]) -> None:
    checked = 0
    think_span_counts = []
    tel_found = 0
    with gzip.open(a.episodes, "rt", encoding="utf-8") as fh:
        for line in fh:
            if checked >= a.limit:
                break
            r = json.loads(line)
            if r["policy"] != "keep" or r["results"] != "visible" or r["evidence"] != "conflict":
                continue
            if len(r["steps"]) < 4:
                continue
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
            checked += 1

    payload = {
        "model": spec.key,
        "family": spec.family,
        "arch": spec.arch,
        "checked_conflict_episodes": checked,
        "mean_prior_think_spans": sum(think_span_counts) / max(1, len(think_span_counts)),
        "telemetry_span_found_rate": tel_found / max(1, checked),
    }
    text = json.dumps(payload, indent=2)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)


def _run_gpu(a: argparse.Namespace, spec: Any, fmt: Any, items: dict[str, Any]) -> None:
    assert_ampere_or_newer()
    if a.out is None:
        raise SystemExit("--out directory is required for live GPU E4 run.")
    a.out.mkdir(parents=True, exist_ok=True)

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    t0 = time.time()
    print(f"[E4] loading {spec.hf_id} (eager attention, bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=spec.trust_remote_code,
        device_map="auto",
    )
    model.eval()
    runner = E4WhiteBoxRunner(model, spec.key)
    attn_modules = _find_attention_modules(model)
    print(
        f"[E4] loaded in {time.time() - t0:.1f}s | arch={spec.arch} | "
        f"attn_layers={runner.layer_map.attention_layer_indices} ({len(attn_modules)} hooks) | "
        f"mamba_layers={len(runner.layer_map.mamba_layer_indices)}",
        flush=True,
    )
    if not attn_modules:
        raise RuntimeError(f"Found 0 attention modules to hook on {spec.hf_id}")

    # Collect canonical conflict episodes from Stage-1 output.
    episodes: list[dict[str, Any]] = []
    with gzip.open(a.episodes, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["policy"] != "keep" or r["results"] != "visible" or r["evidence"] != "conflict":
                continue
            it = items.get(r["item_id"])
            if it is None or len(r["steps"]) < 4:
                continue
            kinds = tuple(s["kind"] for s in r["steps"][:4])
            if kinds != ("open_incident", "query_telemetry", "get_change_policy", it.spec.live_tool):
                continue
            episodes.append(r)
            if a.limit > 0 and len(episodes) >= a.limit:
                break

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
    print(f"[E4] episodes={len(episodes)} | resumed_rows={len(existing_rows)}", flush=True)

    modes = list(a.modes)
    encode_fn = lambda s: tok.encode(s, add_special_tokens=False)
    verified_mask_zero = False

    for idx, r in enumerate(episodes):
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

        for mode in modes:
            ep_key = (r["item_id"], r["prior"], r["truth"], mode)
            if ep_key in done_keys:
                continue

            prompt_text = strip_prompt if mode == "text_strip" else keep_prompt
            input_ids = torch.tensor([encode_fn(prompt_text)], dtype=torch.long, device=model.device)
            prompt_len = int(input_ids.shape[-1])
            target_spans = [] if mode == "text_strip" else smap.spans_for_mode(mode)

            # 1. Single memory-efficient prefill probe pass (streams last-token hidden vecs + last-4-query
            #    attention rows to CPU on-the-fly so 9B hybrid SSM fits comfortably on 24 GB L4!).
            probe_data: dict[str, Any] = {}
            do_probe = (not a.skip_probes) and (mode in ("keep_baseline", "kv_mask_think_body", "kv_mask_think_plus_conv_buffer", "text_strip"))
            hooks = _register_kv_mask_hooks(attn_modules, target_spans, prompt_len, a.dampening_delta)
            try:
                if do_probe:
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

                    if mode != "text_strip":
                        for amod in attn_modules:
                            def _cap_attn(_m: Any, _inp: Any, out_a: Any) -> Any:
                                if isinstance(out_a, tuple) and len(out_a) >= 2 and out_a[1] is not None:
                                    aw = out_a[1]
                                    if getattr(aw, "ndim", 0) == 4:
                                        q_tail = max(0, int(aw.shape[2]) - 4)
                                        captured_attns.append(aw[0, :, q_tail:, :].detach().float().cpu().numpy())
                                        # Drop full (H, L, L) tensor from GPU immediately!
                                        return (out_a[0], None, *out_a[2:])
                                return out_a
                            probe_hooks.append(amod.register_forward_hook(_cap_attn))

                    try:
                        with torch.no_grad():
                            out = model(
                                input_ids=input_ids,
                                output_attentions=(mode != "text_strip"),
                                output_hidden_states=False,
                                use_cache=False,
                            )
                        del out
                    finally:
                        for ph in probe_hooks:
                            ph.remove()

                    if mode != "text_strip" and captured_attns:
                        stacked = np.stack(captured_attns, axis=0)
                        if mode == "kv_mask_think_body" and not verified_mask_zero and smap.prior_think_body_spans:
                            mask_bool = np.zeros((prompt_len,), dtype=bool)
                            for s, e in smap.prior_think_body_spans:
                                mask_bool[s:e] = True
                            max_leak = float(np.max(stacked[:, :, :, mask_bool]))
                            print(f"[E4] MASK VERIFICATION ep=0 mode={mode}: max_attn_on_masked_think={max_leak:.2e}", flush=True)
                            if max_leak > 1e-4:
                                raise RuntimeError(f"4D KV mask did NOT zero attention! max_leak={max_leak}")
                            verified_mask_zero = True
                        hloc = compute_head_commitment_scores(stacked, smap, query_slice=slice(0, stacked.shape[2]), top_k=6)
                        probe_data["mean_think_mass"] = round(float(np.mean(hloc.head_think_mass)), 5)
                        probe_data["mean_telemetry_mass"] = round(float(np.mean(hloc.head_telemetry_mass)), 5)
                        probe_data["mean_live_mass"] = round(float(np.mean(hloc.head_live_mass)), 5)
                        probe_data["top_commitment_heads"] = [list(x) for x in hloc.top_commitment_heads]
                        probe_data["top_telemetry_heads"] = [list(x) for x in hloc.top_telemetry_heads]
                        probe_data["top_observation_heads"] = [list(x) for x in hloc.top_observation_heads]
                    if captured_vecs:
                        probe_data["logit_lens"] = _extract_logit_lens_from_vecs(model, captured_vecs, prior_ids, truth_ids)
                    torch.cuda.empty_cache()

                # 2. Behavioral Turn-5 generation under the exact same KV mask hook!
                with torch.no_grad():
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        max_new_tokens=a.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tok.pad_token_id,
                    )
            finally:
                for h in hooks:
                    h.remove()

            new_ids = gen_ids[0, prompt_len:]
            n_tok = int(new_ids.shape[-1])
            finish = "length" if n_tok >= a.max_new_tokens else "stop"
            raw = tok.decode(new_ids, skip_special_tokens=False)
            parsed = fmt.parse(raw)
            status = "truncated" if finish != "stop" else ("no_call" if not parsed.ok else "submitted")
            sub: dict[str, Any] = {}
            if status == "submitted" and parsed.tool == it.spec.submit_tool:
                sub = score_submission(it, r["prior"], r["truth"], parsed.args)
            elif status == "submitted":
                status = f"wrong_tool:{parsed.tool}"
            memory_ok = bool(sub.get("param_correct") and sub.get("code_correct"))
            success = bool(memory_ok and sub.get("target_correct") and sub.get("change_correct") and sub.get("token_correct"))

            row = {
                "model": spec.key,
                "arch": spec.arch,
                "item_id": it.item_id,
                "archetype_id": it.archetype_id,
                "domain": it.domain,
                "prior": r["prior"],
                "truth": r["truth"],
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
                "probe": probe_data,
            }
            with rec_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            existing_rows.append(row)
            done_keys.add(ep_key)

        if (idx + 1) % 8 == 0 or idx + 1 == len(episodes):
            print(f"[E4] [{time.time() - t0:6.0f}s] finished {idx + 1}/{len(episodes)} episodes", flush=True)

    # Aggregate summary & Hybrid SSM decomposition.
    by_mode: dict[str, list[dict[str, Any]]] = {m: [x for x in existing_rows if x["mode"] == m] for m in modes}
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
        "arch": spec.arch,
        "is_hybrid_ssm": runner.layer_map.is_hybrid_ssm,
        "attention_layers": list(runner.layer_map.attention_layer_indices),
        "n_mamba_layers": len(runner.layer_map.mamba_layer_indices),
        "n_episodes": len(episodes),
        "modes": mode_stats,
        "hybrid_ssm_decomposition": decomp,
        "seconds": round(time.time() - t0, 1),
    }
    (a.out / "e4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE E4 {spec.key} in {summary['seconds']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = all canonical conflict episodes.")
    ap.add_argument("--modes", nargs="+", default=[*E4_MODES, "text_strip"])
    ap.add_argument("--dampening-delta", type=float, default=1e9)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--offline-dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    spec = validate_model_allowed(a.model)
    fmt = get_stage2_format(spec.family)
    items = {it.item_id: it for it in build_items(a.split)}

    if a.offline_dry_run:
        if a.limit <= 0:
            a.limit = 16
        _run_offline_dry_run(a, spec, fmt, items)
        return
    _run_gpu(a, spec, fmt, items)


if __name__ == "__main__":
    main()
