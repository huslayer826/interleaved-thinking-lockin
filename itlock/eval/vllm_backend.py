"""Fast vLLM 0.11.2 helpers, strict zero-fallback model resolver, and out-of-sample SGTE metrics."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np

from itlock.benchmark.schema import PairedEpisode
from itlock.eval.stats import BootstrapCI, paired_bootstrap_ci
from itlock.models import ModelSpec, assert_ampere_or_newer, validate_model_allowed
from itlock.sgte.policy import SGTEConfig, calibrate_threshold_tau, decide_sgte
from itlock.sgte.surprise import SurpriseMetrics

# Strictly READ-ONLY local cache locations permitted by project isolation policy.
READONLY_SHARED_MODEL_DIRS: dict[str, Path] = {
    "gpt-oss-20b": Path("/data/omary/plr_eval_asiaccs_20261117/shared/models/gpt-oss-20b"),
    "gpt-oss-120b": Path("/data/omary/plr_eval_asiaccs_20261117/shared/models/gpt-oss-120b"),
}


def resolve_model_source(spec: ModelSpec) -> tuple[str, bool]:
    """Resolve read-only pre-downloaded local weight path if present, else HuggingFace ID.

    Returns `(model_path_or_hf_id, is_local_offline)`. When `is_local_offline` is True,
    callers should load with `HF_HUB_OFFLINE=1` to guarantee strictly read-only local loading.
    """
    local_dir = READONLY_SHARED_MODEL_DIRS.get(spec.key)
    if local_dir is not None and local_dir.exists() and any(local_dir.iterdir()):
        return (str(local_dir), True)
    return (spec.hf_id, False)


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
    """Split paired episodes deterministically into stratified calibration vs. held-out eval IDs."""
    by_dom: dict[str, list[str]] = {}
    for ep in episodes:
        by_dom.setdefault(ep.domain, []).append(ep.episode_id)
    cal_ids: set[str] = set()
    eval_ids: set[str] = set()
    for _, ids in by_dom.items():
        k = min(cal_per_domain, max(1, len(ids) // 4))
        cal_ids.update(ids[:k])
        eval_ids.update(ids[k:])
    return cal_ids, eval_ids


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
    """Strictly out-of-sample calibrated SGTE evaluation vs. keep, strip, and matched random eviction."""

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
    eval_acc_random_matched_mixed: float
    delta_sgte_vs_keep: BootstrapCI
    delta_sgte_vs_strip: BootstrapCI
    delta_sgte_vs_random_matched: BootstrapCI
    eval_kv_reduction_ratio: float


def evaluate_out_of_sample_sgte(
    episodes: list[PairedEpisode],
    by_ep: dict[str, dict[tuple[str, str], Any]],
    surprise_by_ep_arm: dict[tuple[str, str], SurpriseMetrics],
    cal_per_domain: int = 8,
    seed: int = 202701,
) -> OutOfSampleSGTEResult:
    """Calibrate SGTE threshold tau on stratified calibration fold and evaluate strictly out-of-sample.

    Also computes a matched-eviction-rate random thought eviction baseline (expected accuracy under
    uniform random eviction at the exact same overall eviction rate as SGTE) for clean comparison.
    """
    active_eps = [ep for ep in episodes if ep.episode_id in by_ep]
    cal_ids, eval_ids = stratified_calibration_split(active_eps, cal_per_domain=cal_per_domain)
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

        t1_tok = max(1, int(rec_kc["turn1_think_tokens"] if isinstance(rec_kc, dict) else rec_kc.turn1_think_tokens))
        kc_ok = float(rec_kc["correct"] if isinstance(rec_kc, dict) else rec_kc.correct)
        sc_ok = float(rec_sc["correct"] if isinstance(rec_sc, dict) else rec_sc.correct)
        kr_ok = float(rec_kr["correct"] if isinstance(rec_kr, dict) else rec_kr.correct)
        sr_ok = float(rec_sr["correct"] if isinstance(rec_sr, dict) else rec_sr.correct)
        sc_kv = float(rec_sc["kv_reduction_ratio"] if isinstance(rec_sc, dict) else rec_sc.kv_reduction_ratio)
        sr_kv = float(rec_sr["kv_reduction_ratio"] if isinstance(rec_sr, dict) else rec_sr.kv_reduction_ratio)

        d_conf = decide_sgte(surprise_by_ep_arm[(eid, "plan_confirming")], prior_think_span=(0, t1_tok), config=cfg)
        d_ref = decide_sgte(surprise_by_ep_arm[(eid, "plan_refuting")], prior_think_span=(0, t1_tok), config=cfg)
        evict_conf_flags.append(d_conf.evict_prior_think)
        evict_ref_flags.append(d_ref.evict_prior_think)

        sgte_c = sc_ok if d_conf.evict_prior_think else kc_ok
        sgte_r = sr_ok if d_ref.evict_prior_think else kr_ok
        keep_mixed.append(0.5 * (kc_ok + kr_ok))
        strip_mixed.append(0.5 * (sc_ok + sr_ok))
        sgte_mixed.append(0.5 * (sgte_c + sgte_r))

        red_c = sc_kv if d_conf.evict_prior_think else 0.0
        red_r = sr_kv if d_ref.evict_prior_think else 0.0
        kv_reds.append(0.5 * (red_c + red_r))

    # Matched-rate random eviction baseline: exact analytical expectation p_evict * strip + (1 - p_evict) * keep.
    p_evict = 0.5 * (float(np.mean(evict_conf_flags)) + float(np.mean(evict_ref_flags)))
    km = np.asarray(keep_mixed, dtype=np.float64)
    sm = np.asarray(strip_mixed, dtype=np.float64)
    gm = np.asarray(sgte_mixed, dtype=np.float64)
    rm = p_evict * sm + (1.0 - p_evict) * km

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
        eval_acc_random_matched_mixed=float(np.mean(rm)),
        delta_sgte_vs_keep=paired_bootstrap_ci(gm - km, seed=seed),
        delta_sgte_vs_strip=paired_bootstrap_ci(gm - sm, seed=seed),
        delta_sgte_vs_random_matched=paired_bootstrap_ci(gm - rm, seed=seed),
        eval_kv_reduction_ratio=float(np.mean(kv_reds)),
    )


class VLLMEngineWrapper:
    """Thin vLLM 0.11.2 engine wrapper enforcing Qwen ban, SM >= 8.0, read-only local offline loading, and skip_special_tokens=False."""

    def __init__(
        self,
        model_key_or_hf_id: str,
        gpu_memory_utilization: float = 0.78,
        max_model_len: int = 8192,
        dtype: str = "auto",
    ) -> None:
        self.spec: ModelSpec = validate_model_allowed(model_key_or_hf_id)
        assert_ampere_or_newer()

        self.model_source, self.is_local_offline = resolve_model_source(self.spec)
        if self.is_local_offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        from vllm import LLM  # type: ignore[import-not-found]

        llm_kwargs: dict[str, Any] = {
            "model": self.model_source,
            "dtype": dtype,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "trust_remote_code": self.spec.trust_remote_code,
            "seed": 202701,
        }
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
        if prompt_logprobs is not None and len(prompts) > 16:
            all_outs: list[Any] = []
            for start in range(0, len(prompts), 16):
                all_outs.extend(self.llm.generate(prompts[start : start + 16], sp))
            return all_outs
        return self.llm.generate(prompts, sp)
