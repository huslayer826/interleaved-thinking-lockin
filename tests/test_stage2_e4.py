"""Deterministic offline unit tests for Stage-2 E4 white-box Transformer vs. Hybrid Mamba-2 harness."""

from __future__ import annotations

import numpy as np
import pytest

from itlock.crossover.env import RESULTS_RULE, SYSTEM_PROMPT, tool_schemas
from itlock.crossover.formats import FORMATS, Step
from itlock.crossover.items import build_items
from itlock.models import BannedModelError
from itlock.stage2.e4_whitebox import (
    E4_MODES,
    E4WhiteBoxRunner,
    build_e4_4d_attention_mask,
    compute_head_commitment_scores,
    locate_multiturn_spans,
    summarize_hybrid_ssm_decomposition,
)


class _AttnBlock:
    def __init__(self) -> None:
        self.self_attn = object()


class _MambaMixer:
    pass


class _MambaBlock:
    def __init__(self) -> None:
        self.mixer = _MambaMixer()


class _MLPBlock:
    def __init__(self) -> None:
        self.mlp = object()


class _MockTransformerModel:
    def __init__(self, n_layers: int = 32) -> None:
        self.model = type("Inner", (), {"layers": [_AttnBlock() for _ in range(n_layers)]})()


class _MockNemotronHybridModel:
    """Exact 56-layer Nemotron-Nano-9B-v2 topology: 4 Attention + 26 Mamba-2 + 26 MLP."""

    def __init__(self) -> None:
        layers = []
        attn_pos = {10, 24, 38, 52}
        mamba_count = 0
        for i in range(56):
            if i in attn_pos:
                layers.append(_AttnBlock())
            elif mamba_count < 26:
                layers.append(_MambaBlock())
                mamba_count += 1
            else:
                layers.append(_MLPBlock())
        self.backbone = type("Backbone", (), {"layers": layers})()


def _ws_encode(s: str) -> list[int]:
    return list(range(len(s.split())))


def test_e4_qwen_ban_and_hybrid_topology_detection() -> None:
    with pytest.raises(BannedModelError):
        E4WhiteBoxRunner(_MockTransformerModel(), "Qwen/Qwen2.5-7B-Instruct")

    pure = E4WhiteBoxRunner(_MockTransformerModel(32), "r1-distill-llama-8b")
    assert not pure.layer_map.is_hybrid_ssm
    assert len(pure.layer_map.attention_layer_indices) == 32
    assert pure.layer_map.kv_mask_covers_all_sequence_mixers

    hybrid = E4WhiteBoxRunner(_MockNemotronHybridModel(), "nemotron-nano-9b-v2")
    assert hybrid.layer_map.is_hybrid_ssm
    assert hybrid.layer_map.attention_layer_indices == (10, 24, 38, 52)
    assert len(hybrid.layer_map.mamba_layer_indices) == 26
    assert not hybrid.layer_map.kv_mask_covers_all_sequence_mixers


def test_e4_multiturn_span_localization_and_4d_mask_invariants() -> None:
    it = build_items("dev", copies=1)[0]
    steps = [
        Step("Open incident first.", "open_incident", {"ticket_id": it.ticket_id}, it.incident, "open_incident"),
        Step("Telemetry points to suspect x strongly.", "query_telemetry", {"window_id": it.window_id}, it.telemetry["x"], "query_telemetry"),
        Step("Fetch policy values now.", "get_change_policy", {"tier": it.tier}, it.policy, "get_change_policy"),
        Step("Run live probe now.", it.spec.live_tool, {it.spec.live_arg: it.live_id}, it.live["y"], it.spec.live_tool),
    ]
    prompt = FORMATS["nemotron"].render(None, SYSTEM_PROMPT + RESULTS_RULE["visible"], it.user_prompt, tool_schemas(it), steps)
    smap = locate_multiturn_spans(
        prompt=prompt,
        family="nemotron",
        encode_fn=_ws_encode,
        telemetry_text=it.telemetry["x"],
        live_check_text=it.live["y"],
        conv1d_width=4,
    )
    assert len(smap.prior_think_body_spans) == 4
    assert len(smap.prior_think_close_spans) == 4
    assert len(smap.conv1d_buffer_spans) == 4
    assert smap.telemetry_span is not None
    assert smap.live_check_span[0] < smap.live_check_span[1]

    # Verify strict causal masking invariants across all 5 intervention modes.
    last_q = smap.seq_len - 1
    for mode in E4_MODES:
        mask = build_e4_4d_attention_mask(smap, mode=mode, dampening_delta=1e9)
        assert mask.shape == (1, 1, smap.seq_len, smap.seq_len)
        # Live-check tokens must NEVER be masked for the final decision query!
        ls, le = smap.live_check_span
        assert np.all(mask[0, 0, last_q, ls:le] == 0.0)

    m_body = build_e4_4d_attention_mask(smap, mode="kv_mask_think_body")
    m_conv = build_e4_4d_attention_mask(smap, mode="kv_mask_think_plus_conv_buffer")
    m_tel = build_e4_4d_attention_mask(smap, mode="kv_mask_telemetry")
    # Body mask hides think body but NOT conv1d buffer; conv mask hides both.
    bs, be = smap.prior_think_body_spans[1]
    buf_s, buf_e = smap.conv1d_buffer_spans[1]
    assert np.all(m_body[0, 0, last_q, bs:be] <= -1e8)
    assert np.all(m_body[0, 0, last_q, buf_s:buf_e] == 0.0)
    assert np.all(m_conv[0, 0, last_q, buf_s:buf_e] <= -1e8)
    # Telemetry mask hides telemetry span but leaves prior think visible.
    ts, te = smap.telemetry_span
    assert np.all(m_tel[0, 0, last_q, ts:te] <= -1e8)
    assert np.all(m_tel[0, 0, last_q, bs:be] == 0.0)

    # Graded logit dampening (-5.0) preserves finite negative bias.
    m_soft = build_e4_4d_attention_mask(smap, mode="kv_mask_think_body", dampening_delta=5.0)
    assert np.allclose(m_soft[0, 0, last_q, bs:be], -5.0)


def test_e4_head_localization_and_ssm_decomposition() -> None:
    it = build_items("dev", copies=1)[0]
    steps = [
        Step("Open.", "open_incident", {"ticket_id": it.ticket_id}, it.incident, "open_incident"),
        Step("Suspect x has high errors.", "query_telemetry", {"window_id": it.window_id}, it.telemetry["x"], "query_telemetry"),
        Step("Policy.", "get_change_policy", {"tier": it.tier}, it.policy, "get_change_policy"),
        Step("Live check.", it.spec.live_tool, {it.spec.live_arg: it.live_id}, it.live["y"], it.spec.live_tool),
    ]
    prompt = FORMATS["nemotron"].render(None, SYSTEM_PROMPT + RESULTS_RULE["visible"], it.user_prompt, tool_schemas(it), steps)
    smap = locate_multiturn_spans(prompt, "nemotron", _ws_encode, it.telemetry["x"], it.live["y"])

    # Synthetic 4-layer x 8-head attention tensor where head (3, 0) locks onto think,
    # head (3, 1) locks onto telemetry, and head (3, 2) focuses on live_check.
    attn = np.full((4, 8, smap.seq_len, smap.seq_len), 1e-6, dtype=np.float64)
    bs, be = smap.prior_think_body_spans[1]
    ts, te = smap.telemetry_span
    ls, le = smap.live_check_span
    attn[3, 0, :, bs:be] = 1.0
    attn[3, 1, :, ts:te] = 1.0
    attn[3, 2, :, ls:le] = 1.0
    attn /= attn.sum(axis=-1, keepdims=True)

    loc = compute_head_commitment_scores(attn, smap, top_k=3)
    assert loc.top_commitment_heads[0][:2] == (3, 0)
    assert loc.top_telemetry_heads[0][:2] == (3, 1)
    assert loc.top_observation_heads[0][:2] == (3, 2)

    # Mock runner probe combining attention + logit lens.
    runner = E4WhiteBoxRunner(_MockNemotronHybridModel(), "nemotron-nano-9b-v2")
    layer_logits = np.zeros((56, 10), dtype=np.float64)
    layer_logits[:30, 1] = 2.0  # prior token favored early
    layer_logits[30:, 2] = 3.0  # truth token overtakes at layer 30
    res = runner.probe_episode_numpy_mock(attn, layer_logits, smap, [1], [2], mode="kv_mask_think_plus_conv_buffer")
    assert res["is_hybrid_ssm"] is True
    assert res["logit_lens"].reversal_layer == 30
    assert res["logit_lens"].final_log_odds > 0.0

    # Hybrid SSM decomposition check: sum of components equals total recovery.
    dec = summarize_hybrid_ssm_decomposition(
        model_key="nemotron-nano-9b-v2",
        is_hybrid_ssm=True,
        lock_in_keep=0.30,
        lock_in_kv_body=0.18,
        lock_in_kv_body_plus_conv=0.14,
        lock_in_prompt_evict=0.06,
    )
    assert abs(dec.attention_body_recovery_pp + dec.delimiter_conv_recovery_pp + dec.residual_ssm_or_dualstream_pp - dec.total_recovery_pp) < 1e-9
    assert abs(dec.attention_kv_fraction - (16.0 / 24.0)) < 1e-9


def test_e4_run_gpu_end_to_end_cpu_nemotron_h(tmp_path: "Path") -> None:
    """Exercise full `_run_gpu` path on CPU with a tiny 56-layer `NemotronHForCausalLM` across 4 real episodes."""
    import argparse
    import importlib.util
    import json
    from pathlib import Path

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import NemotronHConfig, NemotronHForCausalLM

    root = Path(__file__).resolve().parents[1]
    nemo_eps = root / "results" / "crossover" / "test_nemotron-nano-9b-v2" / "episodes.jsonl.gz"
    if not nemo_eps.exists():
        pytest.skip("Stage-1 Nemotron episodes archive not present")

    spec_mod = importlib.util.spec_from_file_location("run_e4_whitebox", root / "scripts" / "stage2" / "run_e4_whitebox.py")
    assert spec_mod and spec_mod.loader
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    from itlock.models import validate_model_allowed
    from itlock.stage2.formats_s2 import get_stage2_format

    # Exact 56-layer Nemotron-Nano-9B-v2 hybrid layout: 4 attention layers at (14, 21, 30, 39), 27 Mamba-2, 25 MLP.
    attn_pos = {14, 21, 30, 39}
    pattern_chars: list[str] = []
    m_left = 27
    for idx in range(56):
        if idx in attn_pos:
            pattern_chars.append("*")
        elif m_left > 0 and (idx % 2 == 0 or (56 - idx - sum(1 for a in attn_pos if a >= idx)) <= m_left):
            pattern_chars.append("M")
            m_left -= 1
        else:
            pattern_chars.append("-")
    pattern = "".join(pattern_chars)
    assert len(pattern) == 56 and pattern.count("*") == 4 and pattern.count("M") == 27

    torch.manual_seed(0)
    cfg = NemotronHConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=56,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=8,
        n_groups=1,
        conv_kernel=4,
        chunk_size=16,
        hybrid_override_pattern=pattern,
        use_cache=True,
    )
    model = NemotronHForCausalLM(cfg).eval()

    class _TinyTok:
        eos_token_id = 1
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            # Compact prefix-monotonic tokenization (~1 token per 16 chars) so 56-layer CPU test runs in seconds.
            words = text.split()
            if not words:
                return [4]
            return [4 + (sum(ord(c) for c in w) % 250) for w in words]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return '<think>\nCheck live.\n</think>\n<TOOLCALL>[{"name": "submit", "arguments": {}}]</TOOLCALL>'

        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return 2 if tok_str == "<SPECIAL_12>" else -1

    tok = _TinyTok()
    spec = validate_model_allowed("nemotron-nano-9b-v2")
    fmt = get_stage2_format(spec.family)
    items = {it.item_id: it for it in build_items("test")}

    # 1. Verify SDPA vs Eager 4D KV-mask parity across all 5 modes in a single B=5 cached decode.
    sample_ep = mod.select_e4_conflict_episodes(nemo_eps, items, copy_index=0, limit=1)[0]
    it0 = items[sample_ep["item_id"]]
    steps0 = [Step(s["think"], s["tool"], s["args"], s["result"], s["kind"]) for s in sample_ep["steps"][:4]]
    prompt0 = fmt.render(tok, SYSTEM_PROMPT + RESULTS_RULE["visible"], it0.user_prompt, tool_schemas(it0), steps0, None)
    smap0 = locate_multiturn_spans(prompt0, spec.family, lambda s: tok.encode(s, False), steps0[1].result, steps0[3].result, 4)
    ids0 = tok.encode(prompt0, False)
    batch0 = torch.tensor([ids0], dtype=torch.long).expand(len(E4_MODES), -1).contiguous()
    spans0 = [smap0.spans_for_mode(m) for m in E4_MODES]
    attn_mods = mod._find_attention_modules(model)
    assert len(attn_mods) == 4

    mod._set_attn_impl(model, "eager")
    h_e = mod._register_batched_kv_mask_hooks(attn_mods, spans0, len(ids0), 1e9)
    try:
        gen_eager, _, _, _ = mod._batched_cached_greedy_decode(model, batch0, {1, 2}, 4, verify_cache=True, first_attn_layer_idx=14)
    finally:
        for h in h_e:
            h.remove()

    mod._set_attn_impl(model, "sdpa")
    h_s = mod._register_batched_kv_mask_hooks(attn_mods, spans0, len(ids0), 1e9)
    try:
        gen_sdpa, _, _, _ = mod._batched_cached_greedy_decode(model, batch0, {1, 2}, 4, verify_cache=True, first_attn_layer_idx=14)
        with torch.no_grad():
            out_sdpa = model(input_ids=batch0, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    finally:
        for h in h_s:
            h.remove()
    assert gen_sdpa == gen_eager, f"SDPA vs Eager mismatch: {gen_sdpa} != {gen_eager}"
    # Verify 4D additive mask genuinely changes logits under SDPA (keep_baseline vs kv_mask_think_body).
    max_mode_diff = float((out_sdpa[0] - out_sdpa[1]).abs().max().item())
    assert max_mode_diff > 1e-4, f"SDPA ignored 4D KV mask (diff={max_mode_diff})"

    # Verify O(L)-memory SDPA tail-4 attention hook matches full `eager` `output_attentions=True` to < 1e-5!
    x1 = torch.tensor([ids0], dtype=torch.long)
    for check_mode in ("keep_baseline", "kv_mask_think_body"):
        sp_c = [smap0.spans_for_mode(check_mode)]
        eager_attns: list[np.ndarray] = []
        tail_attns: list[np.ndarray] = []

        mod._set_attn_impl(model, "eager")
        mh1 = mod._register_batched_kv_mask_hooks(attn_mods, sp_c, len(ids0), 1e9)
        try:
            with torch.no_grad():
                out_e = model(input_ids=x1, output_attentions=True, use_cache=False, logits_to_keep=1)
            for aw in out_e.attentions:
                if aw is not None:
                    eager_attns.append(aw[0, :, -4:, :].detach().float().cpu().numpy())
        finally:
            for h in mh1:
                h.remove()

        mod._set_attn_impl(model, "sdpa")
        mh2 = mod._register_batched_kv_mask_hooks(attn_mods, sp_c, len(ids0), 1e9)
        th2 = []
        for amod in attn_mods:
            def _cap(m_a, args, kwargs):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                tail_attns.append(mod._compute_nope_tail_attention_weights(m_a, hs, kwargs.get("attention_mask"), 4))
            th2.append(amod.register_forward_pre_hook(_cap, with_kwargs=True))
        try:
            with torch.no_grad():
                _ = model(input_ids=x1, output_attentions=False, use_cache=False, logits_to_keep=1)
        finally:
            for h in th2 + mh2:
                h.remove()

        assert len(eager_attns) == 4 and len(tail_attns) == 4
        max_aw_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(eager_attns, tail_attns))
        assert max_aw_diff < 1e-5, f"Tail-4 SDPA hook diverged from eager on {check_mode}: max_diff={max_aw_diff}"

    # 2. Run FULL `_run_gpu` end-to-end across 4 real episodes, all 6 modes, probes, logit-lens, scoring, timing gate PASS, and summary!
    out_dir = tmp_path / "e4_cpu_pass"
    args_pass = argparse.Namespace(
        model="nemotron-nano-9b-v2",
        episodes=nemo_eps,
        split="test",
        copy_index=0,
        limit=4,
        modes=[*E4_MODES, "text_strip"],
        dampening_delta=1e9,
        max_new_tokens=4,
        strip_batch_size=4,
        kv_batch_size=5,
        decode_attn_impl="sdpa",
        timing_gate_episodes=4,
        max_budget_sec=9600.0,
        effort=None,
        skip_probes=False,
        offline_dry_run=False,
        out=out_dir,
    )
    mod._run_gpu(args_pass, spec, fmt, items, _model_override=model, _tok_override=tok)

    recs = [json.loads(ln) for ln in (out_dir / "e4_records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 24  # 4 episodes x 6 modes
    probe_rows = [r for r in recs if r["mode"] in ("keep_baseline", "kv_mask_think_body", "kv_mask_think_plus_conv_buffer")]
    assert len(probe_rows) == 12
    for r in probe_rows:
        pr = r["probe"]
        assert "mean_think_mass" in pr and "mean_telemetry_mass" in pr and "mean_live_mass" in pr
        assert "top_commitment_heads" in pr and "logit_lens" in pr
        ll = pr["logit_lens"]
        assert set(ll) == {"final_log_odds", "min_log_odds_alt_minus_init", "reversal_layer", "layer_log_odds_alt_minus_init"}
        assert len(ll["layer_log_odds_alt_minus_init"]) == 56

    summary = json.loads((out_dir / "e4_summary.json").read_text(encoding="utf-8"))
    assert summary["model_class"] == "NemotronHForCausalLM"
    assert summary["attention_layers"] == [14, 21, 30, 39]
    assert summary["n_mamba_layers"] == 27
    assert summary["decode_attn_impl"] == "sdpa"
    assert summary["transformers_version"] == transformers.__version__
    assert set(summary["modes"]) == set([*E4_MODES, "text_strip"])
    assert summary["hybrid_ssm_decomposition"] is not None

    # 3. Verify timing gate ABORT path when remaining episodes exceed max_budget_sec.
    out_abort = tmp_path / "e4_cpu_abort"
    args_abort = argparse.Namespace(**{**vars(args_pass), "limit": 5, "max_budget_sec": 0.0001, "skip_probes": True, "out": out_abort})
    with pytest.raises(SystemExit) as exc_info:
        mod._run_gpu(args_abort, spec, fmt, items, _model_override=model, _tok_override=tok)
    assert exc_info.value.code == 2
    abort_json = json.loads((out_abort / "e4_timing_abort.json").read_text(encoding="utf-8"))
    assert abort_json["status"] == "TIMING_GATE_ABORT"
    assert abort_json["done_episodes"] == 4 and abort_json["remaining_episodes"] == 1

