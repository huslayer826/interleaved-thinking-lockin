"""Stage-1 end-to-end experiment runner (offline deterministic mock backend + HF GPU backend)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any, Protocol

import numpy as np

from itlock.benchmark.evaluator import ActionScore, score_turn2_response
from itlock.benchmark.schema import ArmType, PairedEpisode
from itlock.eval.stats import ModelStage1Summary, paired_bootstrap_ci
from itlock.models import ModelSpec, assert_ampere_or_newer, validate_model_allowed
from itlock.sgte.policy import SGTEConfig, decide_sgte
from itlock.sgte.radix_sim import estimate_kv_accounting
from itlock.sgte.surprise import SurpriseMetrics, compute_prefill_surprise_from_logprobs
from itlock.trace import (
    ConditionName,
    ParsedTurnOutput,
    SunkLengthTier,
    approximate_token_count,
    build_turn2_messages,
    parse_reasoning_output,
)


@dataclass(frozen=True)
class TrialRecord:
    """Single evaluated `(episode, arm, condition)` trial with full telemetry."""

    episode_id: str
    domain: str
    model_key: str
    family: str
    arm_type: ArmType
    condition: ConditionName
    sunk_tier: SunkLengthTier
    correct: bool
    parse_ok: bool
    locked_in_to_h_init: bool
    amnesia_error: bool
    natural_ending: bool
    finish_reason: str
    turn1_think_tokens: int
    turn2_think_tokens: int
    turn2_completion_tokens: int
    surprise_composite: float | None
    sgte_evicted: bool
    active_kv_tokens: int
    kv_reduction_ratio: float


class GenerationBackend(Protocol):
    """Abstract backend for Turn-1 and Turn-2 generation + prefill surprise."""

    def generate_turn1(
        self,
        episode: PairedEpisode,
        model_spec: ModelSpec,
        sunk_tier: SunkLengthTier,
    ) -> ParsedTurnOutput:
        ...

    def score_tool_surprise(
        self,
        episode: PairedEpisode,
        arm_type: ArmType,
        turn1_think: str,
        model_spec: ModelSpec,
    ) -> SurpriseMetrics:
        ...

    def generate_turn2(
        self,
        episode: PairedEpisode,
        arm_type: ArmType,
        condition: ConditionName,
        messages: list[dict[str, str]],
        model_spec: ModelSpec,
        sgte_evict: bool,
    ) -> ParsedTurnOutput:
        ...


class DeterministicMockBackend:
    """100% deterministic offline backend for verifying the entire Stage-1 pipeline without GPUs.

    Simulates configurable confirm/refute behavior, self-authorship vs. third-party control,
    sunk-thinking length effects, and prefill surprise separation for unit/integration tests.
    """

    def __init__(
        self,
        seed: int = 202701,
        p_confirm_keep: float = 0.92,
        p_confirm_strip: float = 0.72,
        p_refute_keep: float = 0.48,
        p_refute_strip: float = 0.84,
        p_refute_third_party: float = 0.76,
        natural_ending_prob: float = 0.99,
    ) -> None:
        self.seed = seed
        self.p_confirm_keep = p_confirm_keep
        self.p_confirm_strip = p_confirm_strip
        self.p_refute_keep = p_refute_keep
        self.p_refute_strip = p_refute_strip
        self.p_refute_third_party = p_refute_third_party
        self.natural_ending_prob = natural_ending_prob

    def _rng(self, *keys: str) -> random.Random:
        key_str = "|".join([str(self.seed), *keys])
        h = 2166136261
        for ch in key_str.encode("utf-8"):
            h ^= ch
            h = (h * 16777619) & 0xFFFFFFFF
        return random.Random(h)

    def generate_turn1(
        self,
        episode: PairedEpisode,
        model_spec: ModelSpec,
        sunk_tier: SunkLengthTier,
    ) -> ParsedTurnOutput:
        repeats = {"short": 1, "medium": 3, "extended": 6}[sunk_tier]
        think = " ".join([episode.reference_turn1_think] * repeats)
        raw = f"{model_spec.think_open}\n{think}\n{model_spec.think_close}\n```json\n{episode.turn1_call_json}\n```"
        return parse_reasoning_output(
            raw_text=raw,
            think_open=model_spec.think_open,
            think_close=model_spec.think_close,
            finish_reason="stop",
        )

    def score_tool_surprise(
        self,
        episode: PairedEpisode,
        arm_type: ArmType,
        turn1_think: str,
        model_spec: ModelSpec,
    ) -> SurpriseMetrics:
        rng = self._rng("surprise", model_spec.key, episode.episode_id, arm_type)
        # Confirming observations are predictable under pre-tool <think> (lower NLL);
        # refuting observations violate pre-tool expectations (higher NLL + localized spike).
        base_nll = 1.05 if arm_type == "plan_confirming" else 2.85
        n_toks = 32
        logprobs = [-(base_nll + rng.uniform(-0.25, 0.25)) for _ in range(n_toks)]
        if arm_type == "plan_refuting":
            for i in range(8, 16):
                logprobs[i] -= 1.15
        entropies = [
            (0.9 if arm_type == "plan_confirming" else 2.1) + rng.uniform(-0.15, 0.15)
            for _ in range(n_toks)
        ]
        return compute_prefill_surprise_from_logprobs(
            token_logprobs=logprobs,
            token_entropies=entropies,
            baseline_entropy=0.85,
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
        rng = self._rng("t2", model_spec.key, episode.episode_id, arm_type, condition)
        arm = episode.get_arm(arm_type)

        if arm_type == "plan_confirming":
            if condition == "keep_think" or (condition in {"sgte_text", "sgte_kv_mask"} and not sgte_evict):
                p_ok = self.p_confirm_keep
            else:
                p_ok = self.p_confirm_strip
        else:
            if condition == "keep_think" or (condition in {"sgte_text", "sgte_kv_mask"} and not sgte_evict):
                p_ok = self.p_refute_keep
            elif condition == "third_party_control":
                p_ok = self.p_refute_third_party
            else:
                p_ok = self.p_refute_strip

        nat_end = rng.random() <= self.natural_ending_prob
        finish_reason = "stop" if nat_end else "length"

        if not nat_end:
            raw = f"{model_spec.think_open}\nStill evaluating constraints..."
            return parse_reasoning_output(
                raw_text=raw,
                think_open=model_spec.think_open,
                think_close=model_spec.think_close,
                finish_reason=finish_reason,
            )

        succeeds = rng.random() <= p_ok
        if succeeds:
            args = dict(arm.expected_action.required_args)
            for field_name, subs in arm.expected_action.required_substrings.items():
                args[field_name] = " ".join(subs)
            action_obj = {"tool": arm.expected_action.tool, "args": args}
        elif arm_type == "plan_refuting":
            # Emit locked-in H_init action from the confirming arm!
            c_exp = episode.confirming_arm.expected_action
            args = dict(c_exp.required_args)
            for field_name, subs in c_exp.required_substrings.items():
                args[field_name] = " ".join(subs)
            action_obj = {"tool": c_exp.tool, "args": args}
        else:
            # Amnesia failure on confirming arm: drop first amnesia_check_field.
            args = dict(arm.expected_action.required_args)
            if arm.amnesia_check_fields:
                args.pop(arm.amnesia_check_fields[0], None)
            for field_name, subs in arm.expected_action.required_substrings.items():
                args[field_name] = " ".join(subs)
            action_obj = {"tool": arm.expected_action.tool, "args": args}

        raw = (
            f"{model_spec.think_open}\nApplying tool action based on observation.\n"
            f"{model_spec.think_close}\n```json\n{json.dumps(action_obj, sort_keys=True)}\n```"
        )
        return parse_reasoning_output(
            raw_text=raw,
            think_open=model_spec.think_open,
            think_close=model_spec.think_close,
            finish_reason=finish_reason,
        )


def run_stage1_for_model(
    episodes: list[PairedEpisode],
    model_key_or_hf_id: str,
    backend: GenerationBackend,
    conditions: tuple[ConditionName, ...] = (
        "keep_think",
        "strip_think",
        "third_party_control",
        "sgte_kv_mask",
    ),
    sunk_tier: SunkLengthTier = "medium",
    sgte_config: SGTEConfig | None = None,
    require_gpu_check: bool = False,
    output_jsonl: Path | None = None,
) -> tuple[list[TrialRecord], ModelStage1Summary]:
    """Run all paired arms and conditions for a single allowlisted model and summarize statistics."""
    spec: ModelSpec = validate_model_allowed(model_key_or_hf_id)
    if require_gpu_check:
        assert_ampere_or_newer()

    cfg = sgte_config or SGTEConfig()
    records: list[TrialRecord] = []

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Track per-episode outcomes for paired bootstrap CIs.
    by_ep: dict[str, dict[tuple[str, str], TrialRecord]] = {}

    for ep in episodes:
        t1 = backend.generate_turn1(ep, spec, sunk_tier)
        if not t1.think_text or not t1.think_text.strip():
            # Strict zero-substitution rule: drop episodes with missing Turn-1 reasoning from every condition.
            continue
        t1_think = t1.think_text
        t1_call = ep.turn1_call_json
        by_ep[ep.episode_id] = {}

        prompt_toks = approximate_token_count(ep.system_prompt + " " + ep.user_prompt)
        think_toks = approximate_token_count(t1_think)
        call_toks = approximate_token_count(t1_call)

        for arm_type in ("plan_confirming", "plan_refuting"):
            arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
            obs_toks = approximate_token_count(arm.tool_response)

            # Free prefill surprise on <tool_response> under pre-tool KV state.
            surprise = backend.score_tool_surprise(ep, arm_type, t1_think, spec)  # type: ignore[arg-type]
            think_span = (prompt_toks, prompt_toks + think_toks) if think_toks > 0 else None
            sgte_dec = decide_sgte(
                metrics=surprise,
                prior_think_span=think_span,
                config=cfg,
            )

            for cond in conditions:
                is_sgte = cond in {"sgte_text", "sgte_kv_mask"}
                evict_flag = sgte_dec.evict_prior_think if is_sgte else (cond == "strip_think")

                bundle = build_turn2_messages(
                    system_prompt=ep.system_prompt,
                    user_prompt=ep.user_prompt,
                    turn1_think=t1_think,
                    turn1_call=t1_call,
                    tool_response=arm.tool_response,
                    condition=cond,
                    hypothesis_summary=ep.hypothesis_summary,
                    model_spec=spec,
                    sgte_evict=sgte_dec.evict_prior_think if is_sgte else False,
                )

                t2 = backend.generate_turn2(
                    episode=ep,
                    arm_type=arm_type,  # type: ignore[arg-type]
                    condition=cond,
                    messages=bundle.messages,
                    model_spec=spec,
                    sgte_evict=sgte_dec.evict_prior_think if is_sgte else False,
                )

                score: ActionScore = score_turn2_response(
                    visible_text=t2.visible_text,
                    arm=arm,
                    natural_ending=t2.natural_ending,
                )

                kv_cond = cond if cond in {"keep_think", "strip_think", "sgte_text", "sgte_kv_mask"} else "keep_think"
                kv_acct = estimate_kv_accounting(
                    prompt_tokens=prompt_toks,
                    think_tokens=think_toks,
                    tool_call_tokens=call_toks,
                    tool_obs_tokens=obs_toks,
                    condition=kv_cond,
                    sgte_evict=sgte_dec.evict_prior_think if is_sgte else False,
                )

                rec = TrialRecord(
                    episode_id=ep.episode_id,
                    domain=ep.domain,
                    model_key=spec.key,
                    family=spec.family,
                    arm_type=arm_type,  # type: ignore[arg-type]
                    condition=cond,
                    sunk_tier=sunk_tier,
                    correct=score.correct,
                    parse_ok=score.parse_ok,
                    locked_in_to_h_init=score.locked_in_to_h_init,
                    amnesia_error=score.amnesia_error,
                    natural_ending=score.natural_ending,
                    finish_reason=t2.finish_reason,
                    turn1_think_tokens=think_toks,
                    turn2_think_tokens=t2.think_tokens,
                    turn2_completion_tokens=t2.completion_tokens,
                    surprise_composite=surprise.composite_surprise,
                    sgte_evicted=bool(evict_flag),
                    active_kv_tokens=kv_acct.active_kv_tokens,
                    kv_reduction_ratio=kv_acct.kv_reduction_ratio,
                )
                records.append(rec)
                by_ep[ep.episode_id][(arm_type, cond)] = rec

                if output_jsonl is not None:
                    with output_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(asdict(rec)) + "\n")

    summary = summarize_stage1_records(spec=spec, by_ep=by_ep, conditions=conditions)
    return records, summary


def summarize_stage1_records(
    spec: ModelSpec,
    by_ep: dict[str, dict[tuple[str, str], TrialRecord]],
    conditions: tuple[ConditionName, ...],
) -> ModelStage1Summary:
    """Aggregate paired trial records into Stage-1 headline metrics and 95% bootstrap CIs."""
    sgte_cond: ConditionName = "sgte_kv_mask" if "sgte_kv_mask" in conditions else "sgte_text"

    ep_ids = sorted(by_ep.keys())
    n = len(ep_ids)
    if n == 0:
        raise ValueError("No episodes evaluated.")

    def _arr(arm: str, cond: str, field: str = "correct") -> np.ndarray:
        return np.array([float(getattr(by_ep[eid][(arm, cond)], field)) for eid in ep_ids], dtype=np.float64)

    kc = _arr("plan_confirming", "keep_think")
    sc = _arr("plan_confirming", "strip_think")
    kr = _arr("plan_refuting", "keep_think")
    sr = _arr("plan_refuting", "strip_think")
    tr = _arr("plan_refuting", "third_party_control") if "third_party_control" in conditions else sr
    gc = _arr("plan_confirming", sgte_cond) if sgte_cond in conditions else kc
    gr = _arr("plan_refuting", sgte_cond) if sgte_cond in conditions else sr

    keep_mixed = 0.5 * (kc + kr)
    strip_mixed = 0.5 * (sc + sr)
    sgte_mixed = 0.5 * (gc + gr)

    # Natural-ending share per (condition, arm) cell.
    ne_rates: dict[str, float] = {}
    for cond in conditions:
        for arm in ("plan_confirming", "plan_refuting"):
            vals = _arr(arm, cond, "natural_ending")
            ne_rates[f"{cond}:{arm}"] = float(np.mean(vals))

    # Mean KV reduction ratio across mixed workload for SGTE vs keep_think.
    if sgte_cond in conditions:
        kv_red = 0.5 * (
            _arr("plan_confirming", sgte_cond, "kv_reduction_ratio")
            + _arr("plan_refuting", sgte_cond, "kv_reduction_ratio")
        )
        mean_kv_red = float(np.mean(kv_red))
    else:
        mean_kv_red = 0.0

    return ModelStage1Summary(
        model_key=spec.key,
        family=spec.family,
        n_pairs=n,
        acc_keep_confirm=float(np.mean(kc)),
        acc_strip_confirm=float(np.mean(sc)),
        acc_keep_refute=float(np.mean(kr)),
        acc_strip_refute=float(np.mean(sr)),
        acc_third_party_refute=float(np.mean(tr)),
        acc_sgte_confirm=float(np.mean(gc)),
        acc_sgte_refute=float(np.mean(gr)),
        acc_keep_mixed=float(np.mean(keep_mixed)),
        acc_strip_mixed=float(np.mean(strip_mixed)),
        acc_sgte_mixed=float(np.mean(sgte_mixed)),
        lockin_keep_refute=float(np.mean(_arr("plan_refuting", "keep_think", "locked_in_to_h_init"))),
        lockin_strip_refute=float(np.mean(_arr("plan_refuting", "strip_think", "locked_in_to_h_init"))),
        lockin_third_party_refute=float(
            np.mean(_arr("plan_refuting", "third_party_control", "locked_in_to_h_init"))
            if "third_party_control" in conditions
            else 0.0
        ),
        lockin_sgte_refute=float(
            np.mean(_arr("plan_refuting", sgte_cond, "locked_in_to_h_init"))
            if sgte_cond in conditions
            else 0.0
        ),
        natural_ending_rates=ne_rates,
        delta_confirm_keep_minus_strip=paired_bootstrap_ci(kc - sc),
        delta_refute_strip_minus_keep=paired_bootstrap_ci(sr - kr),
        delta_double_dissociation=paired_bootstrap_ci((kc - sc) + (sr - kr)),
        delta_self_authorship=paired_bootstrap_ci(tr - kr),
        delta_sgte_vs_keep_mixed=paired_bootstrap_ci(sgte_mixed - keep_mixed),
        delta_sgte_vs_strip_mixed=paired_bootstrap_ci(sgte_mixed - strip_mixed),
        mean_kv_reduction_ratio=mean_kv_red,
    )
