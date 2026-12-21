"""Fast batched vLLM 0.11.2 Stage-1 runner with free prefill surprise and out-of-sample SGTE."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from itlock.benchmark.evaluator import score_turn2_response
from itlock.benchmark.schema import ArmType, PairedEpisode
from itlock.eval.runner import TrialRecord, summarize_stage1_records
from itlock.eval.stats import BootstrapCI, ModelStage1Summary, paired_bootstrap_ci
from itlock.models import ModelSpec, assert_ampere_or_newer, validate_model_allowed
from itlock.sgte.policy import SGTEConfig, calibrate_threshold_tau, decide_sgte
from itlock.sgte.radix_sim import estimate_kv_accounting
from itlock.sgte.surprise import SurpriseMetrics, compute_prefill_surprise_from_logprobs
from itlock.trace import (
    ConditionName,
    NEUTRAL_CONTINUATION_CUE,
    ParsedTurnOutput,
    SunkLengthTier,
    build_budget_forcing_plan,
    build_turn2_messages,
    format_interleaved_assistant,
    parse_reasoning_output,
)

# Strictly READ-ONLY local cache locations permitted by project isolation policy.
READONLY_SHARED_MODEL_DIRS: dict[str, Path] = {
    "gpt-oss-20b": Path("/data/omary/plr_eval_asiaccs_20261117/shared/models/gpt-oss-20b"),
    "gpt-oss-120b": Path("/data/omary/plr_eval_asiaccs_20261117/shared/models/gpt-oss-120b"),
}


def resolve_model_source(spec: ModelSpec) -> str:
    """Resolve read-only pre-downloaded local weight path if present, else HuggingFace ID."""
    local_dir = READONLY_SHARED_MODEL_DIRS.get(spec.key)
    if local_dir is not None and local_dir.exists() and any(local_dir.iterdir()):
        return str(local_dir)
    return spec.hf_id


def compute_auroc(neg_scores: list[float] | np.ndarray, pos_scores: list[float] | np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC measuring separation between confirming (neg) and refuting (pos)."""
    neg = np.asarray(neg_scores, dtype=np.float64)
    pos = np.asarray(pos_scores, dtype=np.float64)
    if neg.size == 0 or pos.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(neg.size * pos.size)


def stratified_calibration_split(
    episodes: list[PairedEpisode],
    cal_per_domain: int = 8,
) -> tuple[set[str], set[str]]:
    """Split paired episodes deterministically into stratified calibration vs. held-out eval IDs.

    Default on 256 episodes (64/domain): 32 calibration pairs (8/domain), 224 held-out eval pairs.
    """
    by_dom: dict[str, list[str]] = {}
    for ep in episodes:
        by_dom.setdefault(ep.domain, []).append(ep.episode_id)
    cal_ids: set[str] = set()
    eval_ids: set[str] = set()
    for dom, ids in by_dom.items():
        k = min(cal_per_domain, max(1, len(ids) // 4))
        cal_ids.update(ids[:k])
        eval_ids.update(ids[k:])
    return cal_ids, eval_ids


def normalize_harmony_interleaved_prompt(rendered: str) -> str:
    """Fix nested Harmony `<|channel|>final<|message|><|channel|>analysis<|message|>` into native Harmony wire format."""
    marker = "<|start|>assistant<|channel|>final<|message|><|channel|>analysis<|message|>"
    if marker not in rendered:
        return rendered
    parts = rendered.split(marker)
    out = [parts[0]]
    for seg in parts[1:]:
        end_idx = seg.find("<|end|>")
        if end_idx == -1:
            out.append(marker + seg)
        else:
            think_body = seg[:end_idx]
            rest = seg[end_idx + len("<|end|>") :].lstrip("\n")
            out.append(
                f"<|start|>assistant<|channel|>analysis<|message|>{think_body}<|end|>"
                f"<|start|>assistant<|channel|>final<|message|>{rest}"
            )
    return "".join(out)


def render_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
    extra_kwargs: dict[str, Any] | None = None,
) -> str:
    """Render messages via model chat template with safe fallback for non-standard tool roles."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if extra_kwargs:
        kwargs.update(extra_kwargs)

    # Try native messages first; if template rejects role='tool', fold tool response cleanly into user turn.
    for msg_variant in (messages, _fold_tool_role_as_user(messages)):
        try:
            rendered = tokenizer.apply_chat_template(msg_variant, **kwargs)
            return normalize_harmony_interleaved_prompt(rendered)
        except Exception:
            if extra_kwargs:
                try:
                    rendered = tokenizer.apply_chat_template(
                        msg_variant,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                    )
                    return normalize_harmony_interleaved_prompt(rendered)
                except Exception:
                    continue
    # Final deterministic fallback if tokenizer has no chat template.
    lines = [f"[{m['role'].upper()}]\n{m['content']}" for m in messages]
    if add_generation_prompt:
        lines.append("[ASSISTANT]\n")
    return "\n\n".join(lines)


def _fold_tool_role_as_user(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for m in messages:
        if m["role"] == "tool":
            out.append({"role": "user", "content": f"<tool_response>\n{m['content']}\n</tool_response>"})
        else:
            out.append(dict(m))
    return out


def extract_tool_response_logprobs_from_vllm(
    prompt_token_ids: list[int],
    prompt_logprobs: list[dict[int, Any] | None] | None,
    prefix_len: int,
) -> list[float]:
    """Extract per-token logprobs strictly over the `<tool_response>` suffix `[prefix_len:]`."""
    if not prompt_logprobs:
        return []
    lps: list[float] = []
    start = max(1, min(prefix_len, len(prompt_token_ids)))
    for idx in range(start, len(prompt_token_ids)):
        entry = prompt_logprobs[idx]
        tok_id = prompt_token_ids[idx]
        if entry is None:
            continue
        lp_obj = entry.get(tok_id)
        if lp_obj is None:
            continue
        val = getattr(lp_obj, "logprob", lp_obj)
        lps.append(float(val))
    return lps


@dataclass(frozen=True)
class OutOfSampleSGTEResult:
    """Strictly out-of-sample calibrated SGTE evaluation on held-out pairs."""

    cal_pairs: int
    eval_pairs: int
    calibrated_tau: float
    cal_balanced_acc: float
    eval_auroc_composite: float
    eval_auroc_mean_nll: float
    eval_gate_tpr_refute: float
    eval_gate_tnr_confirm: float
    eval_acc_keep_mixed: float
    eval_acc_strip_mixed: float
    eval_acc_sgte_mixed: float
    delta_sgte_vs_keep: BootstrapCI
    delta_sgte_vs_strip: BootstrapCI
    eval_kv_reduction_ratio: float


def evaluate_out_of_sample_sgte(
    episodes: list[PairedEpisode],
    by_ep: dict[str, dict[tuple[str, str], TrialRecord]],
    surprise_by_ep_arm: dict[tuple[str, str], SurpriseMetrics],
    cal_per_domain: int = 8,
) -> OutOfSampleSGTEResult:
    """Calibrate SGTE threshold tau on stratified calibration fold and evaluate strictly out-of-sample.

    For `sgte_text` under deterministic greedy decoding (`T=0`), an episode where the gate keeps
    `<think>` produces the exact `keep_think` Turn-2 output, and an episode where the gate evicts
    `<think>` produces the exact `strip_think` Turn-2 output.
    """
    cal_ids, eval_ids = stratified_calibration_split(episodes, cal_per_domain=cal_per_domain)
    cal_conf = [surprise_by_ep_arm[(eid, "plan_confirming")].composite_surprise for eid in sorted(cal_ids)]
    cal_ref = [surprise_by_ep_arm[(eid, "plan_refuting")].composite_surprise for eid in sorted(cal_ids)]
    tau, cal_bacc = calibrate_threshold_tau(cal_conf, cal_ref)

    eval_sorted = sorted(eval_ids)
    eval_conf_comp = [surprise_by_ep_arm[(eid, "plan_confirming")].composite_surprise for eid in eval_sorted]
    eval_ref_comp = [surprise_by_ep_arm[(eid, "plan_refuting")].composite_surprise for eid in eval_sorted]
    eval_conf_mean = [surprise_by_ep_arm[(eid, "plan_confirming")].mean_nll for eid in eval_sorted]
    eval_ref_mean = [surprise_by_ep_arm[(eid, "plan_refuting")].mean_nll for eid in eval_sorted]

    keep_mixed: list[float] = []
    strip_mixed: list[float] = []
    sgte_mixed: list[float] = []
    evict_conf_flags: list[bool] = []
    evict_ref_flags: list[bool] = []
    kv_reds: list[float] = []

    cfg = SGTEConfig(threshold_tau=tau, min_think_tokens_to_evict=1)
    for eid in eval_sorted:
        rec_kc = by_ep[eid][("plan_confirming", "keep_think")]
        rec_sc = by_ep[eid][("plan_confirming", "strip_think")]
        rec_kr = by_ep[eid][("plan_refuting", "keep_think")]
        rec_sr = by_ep[eid][("plan_refuting", "strip_think")]

        d_conf = decide_sgte(
            surprise_by_ep_arm[(eid, "plan_confirming")],
            prior_think_span=(0, max(1, rec_kc.turn1_think_tokens)),
            config=cfg,
        )
        d_ref = decide_sgte(
            surprise_by_ep_arm[(eid, "plan_refuting")],
            prior_think_span=(0, max(1, rec_kr.turn1_think_tokens)),
            config=cfg,
        )
        evict_conf_flags.append(d_conf.evict_prior_think)
        evict_ref_flags.append(d_ref.evict_prior_think)

        sgte_c = float(rec_sc.correct if d_conf.evict_prior_think else rec_kc.correct)
        sgte_r = float(rec_sr.correct if d_ref.evict_prior_think else rec_kr.correct)
        keep_mixed.append(0.5 * (float(rec_kc.correct) + float(rec_kr.correct)))
        strip_mixed.append(0.5 * (float(rec_sc.correct) + float(rec_sr.correct)))
        sgte_mixed.append(0.5 * (sgte_c + sgte_r))

        red_c = rec_sc.kv_reduction_ratio if d_conf.evict_prior_think else 0.0
        red_r = rec_sr.kv_reduction_ratio if d_ref.evict_prior_think else 0.0
        kv_reds.append(0.5 * (red_c + red_r))

    km = np.asarray(keep_mixed, dtype=np.float64)
    sm = np.asarray(strip_mixed, dtype=np.float64)
    gm = np.asarray(sgte_mixed, dtype=np.float64)

    return OutOfSampleSGTEResult(
        cal_pairs=len(cal_ids),
        eval_pairs=len(eval_sorted),
        calibrated_tau=float(tau),
        cal_balanced_acc=float(cal_bacc),
        eval_auroc_composite=compute_auroc(eval_conf_comp, eval_ref_comp),
        eval_auroc_mean_nll=compute_auroc(eval_conf_mean, eval_ref_mean),
        eval_gate_tpr_refute=float(np.mean(evict_ref_flags)),
        eval_gate_tnr_confirm=float(np.mean([not x for x in evict_conf_flags])),
        eval_acc_keep_mixed=float(np.mean(km)),
        eval_acc_strip_mixed=float(np.mean(sm)),
        eval_acc_sgte_mixed=float(np.mean(gm)),
        delta_sgte_vs_keep=paired_bootstrap_ci(gm - km),
        delta_sgte_vs_strip=paired_bootstrap_ci(gm - sm),
        eval_kv_reduction_ratio=float(np.mean(kv_reds)),
    )


class VLLMStage1Engine:
    """Batched vLLM 0.11.2 engine for Stage-1 models with SM >= 8 and strict Qwen ban."""

    def __init__(
        self,
        model_key_or_hf_id: str,
        gpu_memory_utilization: float = 0.78,
        max_model_len: int = 8192,
        dtype: str = "auto",
    ) -> None:
        self.spec: ModelSpec = validate_model_allowed(model_key_or_hf_id)
        assert_ampere_or_newer()

        from vllm import LLM  # type: ignore[import-not-found]

        self.model_source = resolve_model_source(self.spec)
        llm_kwargs: dict[str, Any] = {
            "model": self.model_source,
            "dtype": dtype,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "trust_remote_code": self.spec.trust_remote_code,
            "seed": 202701,
        }
        # Hybrid Mamba-Transformer models (Nemotron-Nano-9B-v2) disable prefix caching if incompatible.
        if self.spec.arch == "hybrid_mamba_transformer":
            llm_kwargs["enable_prefix_caching"] = False

        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    def token_count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate_batch(
        self,
        prompts: list[str],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        prompt_logprobs: int | None = None,
    ) -> list[Any]:
        from vllm import SamplingParams  # type: ignore[import-not-found]

        sp = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_logprobs=prompt_logprobs,
            skip_special_tokens=False,
        )
        # Chunk prompt_logprobs calls to prevent large float32 vocab log_softmax VRAM spikes.
        if prompt_logprobs is not None and len(prompts) > 16:
            all_outs: list[Any] = []
            for start in range(0, len(prompts), 16):
                all_outs.extend(self.llm.generate(prompts[start : start + 16], sp))
            return all_outs
        return self.llm.generate(prompts, sp)

    def run_controlled_suite(
        self,
        episodes: list[PairedEpisode],
        sunk_tier: SunkLengthTier = "medium",
        max_tokens_turn1: int = 1536,
        max_tokens_turn2: int = 2048,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run all 256 pairs x 2 arms x {keep_think, strip_think, third_party_control, sgte_text}."""
        plan = build_budget_forcing_plan(sunk_tier, self.spec)
        extra_t1 = {}
        if plan["mode"] == "native_effort" and plan["reasoning_effort"]:
            extra_t1["reasoning_effort"] = plan["reasoning_effort"]

        # 1. Batched Turn-1 generation (genuine self-authored <think> for every episode).
        t1_prompts = [
            render_chat_prompt(
                self.tokenizer,
                [
                    {"role": "system", "content": ep.system_prompt},
                    {"role": "user", "content": ep.user_prompt},
                ],
                add_generation_prompt=True,
                extra_kwargs=extra_t1,
            )
            for ep in episodes
        ]
        t1_max = max_tokens_turn1
        if sunk_tier == "short" and plan["mode"] == "budget_forcing":
            t1_max = 384

        t1_outputs = self.generate_batch(t1_prompts, max_tokens=t1_max, temperature=0.0)
        t1_parsed: list[ParsedTurnOutput] = []
        for out in t1_outputs:
            seq = out.outputs[0]
            parsed = parse_reasoning_output(
                raw_text=seq.text,
                think_open=self.spec.think_open,
                think_close=self.spec.think_close,
                finish_reason=str(seq.finish_reason or "stop"),
                prompt_tokens=len(out.prompt_token_ids),
                completion_tokens=len(seq.token_ids),
                token_counter=self.token_count,
            )
            t1_parsed.append(parsed)

        # Optional neutral "\nWait" budget forcing for `extended` sunk-length tier.
        if sunk_tier == "extended" and plan["mode"] == "budget_forcing":
            min_toks = int(plan["min_think_tokens"])
            need_idx = [
                i for i, p in enumerate(t1_parsed) if p.think_text and p.think_tokens < min_toks
            ]
            if need_idx:
                ext_prompts = [
                    f"{t1_prompts[i]}{self.spec.think_open}\n{t1_parsed[i].think_text}"
                    f"{NEUTRAL_CONTINUATION_CUE} let me carefully double-check every detail of my diagnosis and patch plan."
                    for i in need_idx
                ]
                ext_outs = self.generate_batch(ext_prompts, max_tokens=max_tokens_turn1, temperature=0.0)
                for idx, out in zip(need_idx, ext_outs):
                    seq = out.outputs[0]
                    combined = (
                        f"{self.spec.think_open}\n{t1_parsed[idx].think_text}"
                        f"{NEUTRAL_CONTINUATION_CUE} let me carefully double-check every detail of my diagnosis and patch plan."
                        f"{seq.text}"
                    )
                    t1_parsed[idx] = parse_reasoning_output(
                        raw_text=combined,
                        think_open=self.spec.think_open,
                        think_close=self.spec.think_close,
                        finish_reason=str(seq.finish_reason or "stop"),
                        prompt_tokens=len(out.prompt_token_ids),
                        completion_tokens=t1_parsed[idx].completion_tokens + len(seq.token_ids),
                        token_counter=self.token_count,
                    )

        # Save Turn-1 traces so white-box HF hooks can replay the EXACT same model-authored <think>!
        t1_records = []
        for ep, p in zip(episodes, t1_parsed):
            t1_records.append(
                {
                    "episode_id": ep.episode_id,
                    "domain": ep.domain,
                    "model_key": self.spec.key,
                    "sunk_tier": sunk_tier,
                    "turn1_think": p.think_text,
                    "turn1_visible": p.visible_text,
                    "turn1_think_tokens": p.think_tokens,
                    "turn1_finish_reason": p.finish_reason,
                    "turn1_natural_ending": p.natural_ending,
                }
            )
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / f"{self.spec.key}_{sunk_tier}_turn1.jsonl").open("w", encoding="utf-8") as fh:
                for row in t1_records:
                    fh.write(json.dumps(row) + "\n")

        # 2. Batched ZERO-EXTRA-PASS prefill surprise on <tool_response> across all 256 x 2 arms.
        surprise_prompts: list[str] = []
        surprise_prefix_lens: list[int] = []
        surprise_keys: list[tuple[str, ArmType]] = []

        for ep, p in zip(episodes, t1_parsed):
            t1_think = p.think_text or ep.reference_turn1_think
            prefix_msgs = [
                {"role": "system", "content": ep.system_prompt},
                {"role": "user", "content": ep.user_prompt},
                {
                    "role": "assistant",
                    "content": format_interleaved_assistant(
                        t1_think,
                        ep.turn1_call_json,
                        think_open=self.spec.think_open,
                        think_close=self.spec.think_close,
                    ),
                },
            ]
            prefix_text = render_chat_prompt(self.tokenizer, prefix_msgs, add_generation_prompt=False)
            prefix_len = len(self.tokenizer.encode(prefix_text, add_special_tokens=True))

            for arm_type in ("plan_confirming", "plan_refuting"):
                arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
                full_msgs = prefix_msgs + [{"role": "tool", "content": arm.tool_response}]
                full_text = render_chat_prompt(self.tokenizer, full_msgs, add_generation_prompt=False)
                surprise_prompts.append(full_text)
                surprise_prefix_lens.append(prefix_len)
                surprise_keys.append((ep.episode_id, arm_type))  # type: ignore[arg-type]

        surprise_outs = self.generate_batch(
            surprise_prompts,
            max_tokens=1,
            temperature=0.0,
            prompt_logprobs=1,
        )
        surprise_by_ep_arm: dict[tuple[str, str], SurpriseMetrics] = {}
        for (eid, arm_type), plen, out in zip(surprise_keys, surprise_prefix_lens, surprise_outs):
            lps = extract_tool_response_logprobs_from_vllm(
                prompt_token_ids=list(out.prompt_token_ids),
                prompt_logprobs=out.prompt_logprobs,
                prefix_len=plen,
            )
            surprise_by_ep_arm[(eid, arm_type)] = compute_prefill_surprise_from_logprobs(lps)

        # 3. Batched Turn-2 generation across {keep_think, strip_think, third_party_control}.
        base_conditions: tuple[ConditionName, ...] = (
            "keep_think",
            "strip_think",
            "third_party_control",
        )
        t2_prompts: list[str] = []
        t2_meta: list[tuple[PairedEpisode, ArmType, ConditionName, str, int, int, int, int]] = []

        for ep, p in zip(episodes, t1_parsed):
            t1_think = p.think_text or ep.reference_turn1_think
            p_toks = self.token_count(ep.system_prompt + " " + ep.user_prompt)
            th_toks = self.token_count(t1_think)
            c_toks = self.token_count(ep.turn1_call_json)
            for arm_type in ("plan_confirming", "plan_refuting"):
                arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
                o_toks = self.token_count(arm.tool_response)
                for cond in base_conditions:
                    bundle = build_turn2_messages(
                        system_prompt=ep.system_prompt,
                        user_prompt=ep.user_prompt,
                        turn1_think=t1_think,
                        turn1_call=ep.turn1_call_json,
                        tool_response=arm.tool_response,
                        condition=cond,
                        hypothesis_summary=ep.hypothesis_summary,
                        model_spec=self.spec,
                        counter=self.token_count,
                    )
                    prompt = render_chat_prompt(self.tokenizer, bundle.messages, add_generation_prompt=True)
                    t2_prompts.append(prompt)
                    t2_meta.append((ep, arm_type, cond, t1_think, p_toks, th_toks, c_toks, o_toks))  # type: ignore[arg-type]

        t2_outs = self.generate_batch(t2_prompts, max_tokens=max_tokens_turn2, temperature=0.0)

        by_ep: dict[str, dict[tuple[str, str], TrialRecord]] = {ep.episode_id: {} for ep in episodes}
        records: list[TrialRecord] = []

        for (ep, arm_type, cond, t1_think, p_toks, th_toks, c_toks, o_toks), out in zip(t2_meta, t2_outs):
            seq = out.outputs[0]
            parsed = parse_reasoning_output(
                raw_text=seq.text,
                think_open=self.spec.think_open,
                think_close=self.spec.think_close,
                finish_reason=str(seq.finish_reason or "stop"),
                prompt_tokens=len(out.prompt_token_ids),
                completion_tokens=len(seq.token_ids),
                token_counter=self.token_count,
            )
            arm = ep.get_arm(arm_type)
            score = score_turn2_response(
                visible_text=parsed.visible_text,
                arm=arm,
                natural_ending=parsed.natural_ending,
            )
            s_metrics = surprise_by_ep_arm[(ep.episode_id, arm_type)]
            kv_cond = cond if cond in {"keep_think", "strip_think"} else "keep_think"
            kv_acct = estimate_kv_accounting(
                prompt_tokens=p_toks,
                think_tokens=th_toks,
                tool_call_tokens=c_toks,
                tool_obs_tokens=o_toks,
                condition=kv_cond,
            )
            rec = TrialRecord(
                episode_id=ep.episode_id,
                domain=ep.domain,
                model_key=self.spec.key,
                family=self.spec.family,
                arm_type=arm_type,
                condition=cond,
                sunk_tier=sunk_tier,
                correct=score.correct,
                parse_ok=score.parse_ok,
                locked_in_to_h_init=score.locked_in_to_h_init,
                amnesia_error=score.amnesia_error,
                natural_ending=score.natural_ending,
                finish_reason=parsed.finish_reason,
                turn1_think_tokens=th_toks,
                turn2_think_tokens=parsed.think_tokens,
                turn2_completion_tokens=parsed.completion_tokens,
                surprise_composite=s_metrics.composite_surprise,
                sgte_evicted=(cond == "strip_think"),
                active_kv_tokens=kv_acct.active_kv_tokens,
                kv_reduction_ratio=kv_acct.kv_reduction_ratio,
            )
            records.append(rec)
            by_ep[ep.episode_id][(arm_type, cond)] = rec

        # 4. Out-of-sample calibrated SGTE (32 cal pairs -> 224 held-out eval pairs).
        oos_sgte = evaluate_out_of_sample_sgte(
            episodes=episodes,
            by_ep=by_ep,
            surprise_by_ep_arm=surprise_by_ep_arm,
            cal_per_domain=8,
        )

        # Populate `sgte_text` records using the calibrated threshold for full summary reporting.
        cfg_cal = SGTEConfig(threshold_tau=oos_sgte.calibrated_tau, min_think_tokens_to_evict=1)
        for ep in episodes:
            for arm_type in ("plan_confirming", "plan_refuting"):
                rk = by_ep[ep.episode_id][(arm_type, "keep_think")]
                rs = by_ep[ep.episode_id][(arm_type, "strip_think")]
                sm = surprise_by_ep_arm[(ep.episode_id, arm_type)]
                dec = decide_sgte(sm, prior_think_span=(0, max(1, rk.turn1_think_tokens)), config=cfg_cal)
                chosen = rs if dec.evict_prior_think else rk
                sgte_rec = TrialRecord(
                    episode_id=chosen.episode_id,
                    domain=chosen.domain,
                    model_key=chosen.model_key,
                    family=chosen.family,
                    arm_type=chosen.arm_type,
                    condition="sgte_text",
                    sunk_tier=sunk_tier,
                    correct=chosen.correct,
                    parse_ok=chosen.parse_ok,
                    locked_in_to_h_init=chosen.locked_in_to_h_init,
                    amnesia_error=chosen.amnesia_error,
                    natural_ending=chosen.natural_ending,
                    finish_reason=chosen.finish_reason,
                    turn1_think_tokens=chosen.turn1_think_tokens,
                    turn2_think_tokens=chosen.turn2_think_tokens,
                    turn2_completion_tokens=chosen.turn2_completion_tokens,
                    surprise_composite=sm.composite_surprise,
                    sgte_evicted=dec.evict_prior_think,
                    active_kv_tokens=chosen.active_kv_tokens,
                    kv_reduction_ratio=chosen.kv_reduction_ratio if dec.evict_prior_think else 0.0,
                )
                by_ep[ep.episode_id][(arm_type, "sgte_text")] = sgte_rec
                records.append(sgte_rec)

        summary: ModelStage1Summary = summarize_stage1_records(
            spec=self.spec,
            by_ep=by_ep,
            conditions=("keep_think", "strip_think", "third_party_control", "sgte_text"),
        )

        # Save all trial records & surprise telemetry.
        if output_dir is not None:
            with (output_dir / f"{self.spec.key}_{sunk_tier}_trials.jsonl").open("w", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(asdict(r)) + "\n")

        return {
            "model_key": self.spec.key,
            "model_source": self.model_source,
            "sunk_tier": sunk_tier,
            "turn1_mean_think_tokens": float(np.mean([r["turn1_think_tokens"] for r in t1_records])),
            "turn1_natural_ending_rate": float(np.mean([r["turn1_natural_ending"] for r in t1_records])),
            "summary_all_256": asdict(summary),
            "oos_sgte_224": asdict(oos_sgte),
        }
