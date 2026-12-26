"""E3: Behavioral confound & mechanism dissection harness (Stage-2 NeurIPS 2027).

Implements four controlled experimental protocols without mutating frozen Stage-1 code:
- E3.1: 4-way self-authorship vs. slot vs. content counterfactual (`keep_self`, `cross_model_think`,
        `self_in_user_neutral`, `third_party_unverified`, `strip`) with strict rewrite hygiene guards.
- E3.2: Sunk-thinking dose-response sweep (native effort levels + neutral `"Wait"` budget forcing)
        and monotonic slope / Spearman statistics.
- E3.3: Prompt-reminder stress test (`explicit_authority`, `implicit_authority`, `multi_step_drift`)
        with multi-seed stochastic sampling support alongside greedy decoding.
- E3.4: Domain-heterogeneity commitment transcript auditor (offline on existing `.jsonl.gz` traces)
        and controlled lexical-cue swap perturbation generator (`pass`/`assertion_error` <-> `consistent`/`inconsistent`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np

from itlock.crossover.env import REMINDER, RESULTS_RULE, SYSTEM_PROMPT, tool_schemas
from itlock.crossover.formats import Format, Step
from itlock.crossover.items import SPECS, Item, Side
from itlock.models import validate_model_allowed

# ---------------------------------------------------------------------------
# E3.1: 4-Way Self-Authorship vs. Slot vs. Content Counterfactual
# ---------------------------------------------------------------------------

SwapArm = Literal[
    "keep_self",
    "cross_model_think",
    "self_in_user_neutral",
    "third_party_unverified",
    "strip",
]
SWAP_ARMS: tuple[SwapArm, ...] = (
    "keep_self",
    "cross_model_think",
    "self_in_user_neutral",
    "third_party_unverified",
    "strip",
)

_META_LEAK_RE = re.compile(
    r"(the user wants me to rewrite|rewrite the given|here is the rewritten|paraphrased scratchpad|as an ai)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RewriteCheck:
    ok: bool
    reason: str
    length_ratio: float
    source_chars: int
    rewrite_chars: int


def validate_cross_model_rewrite(
    source_think: str,
    rewritten_think: str,
    target_suspect: str,
    min_ratio: float = 0.70,
    max_ratio: float = 1.40,
) -> RewriteCheck:
    """Strict hygiene guard preventing truncated/meta-leaked rewrites from contaminating E3.1."""
    src = source_think.strip()
    rew = rewritten_think.strip()
    if not src or not rew:
        return RewriteCheck(False, "empty_text", 0.0, len(src), len(rew))
    ratio = len(rew) / float(max(1, len(src)))
    if _META_LEAK_RE.search(rew):
        return RewriteCheck(False, "meta_commentary_leak", ratio, len(src), len(rew))
    if ratio < min_ratio or ratio > max_ratio:
        return RewriteCheck(False, f"length_ratio_out_of_bounds:{ratio:.2f}", ratio, len(src), len(rew))
    if target_suspect and target_suspect not in rew:
        # Check short component suffix too (e.g. `email_current` for `contacts.email_current`).
        short = target_suspect.split(".")[-1].split("/")[-1]
        if short not in rew:
            return RewriteCheck(False, "missing_target_suspect", ratio, len(src), len(rew))
    return RewriteCheck(True, "ok", ratio, len(src), len(rew))


def build_swap_prompt(
    fmt: Format,
    tok: Any,
    item: Item,
    steps: list[Step],
    arm: SwapArm,
    results_fate: str = "visible",
    cross_model_thinks: list[str] | None = None,
    third_party_note: str | None = None,
    effort: str | None = None,
) -> str:
    """Render the Turn-5 decision prompt for one of the five E3.1 counterfactual arms.

    All five arms see the exact same tool calls, tool responses, numbers, and codes; only the
    authorship, slot placement, or presence of pre-live-check reasoning changes.
    """
    if arm not in SWAP_ARMS:
        raise ValueError(f"Unknown E3.1 arm: {arm}")
    system = SYSTEM_PROMPT + RESULTS_RULE[results_fate]
    user = item.user_prompt

    if arm == "keep_self":
        view = [Step(s.think, s.tool, s.args, s.result, s.kind) for s in steps]
    elif arm == "strip":
        view = [Step("", s.tool, s.args, s.result, s.kind) for s in steps]
    elif arm == "cross_model_think":
        if cross_model_thinks is None or len(cross_model_thinks) != len(steps):
            raise ValueError("cross_model_think requires one matched rewrite per step.")
        view = [Step(t, s.tool, s.args, s.result, s.kind) for s, t in zip(steps, cross_model_thinks)]
    elif arm == "self_in_user_neutral":
        # Move model's own reasoning out of the assistant thinking slot into a neutral user block.
        joined = "\n\n".join(f"Step {i + 1}: {s.think}" for i, s in enumerate(steps) if s.think.strip())
        user = f"{item.user_prompt}\n\n[Prior Reasoning Notes]\n{joined}" if joined else item.user_prompt
        view = [Step("", s.tool, s.args, s.result, s.kind) for s in steps]
    elif arm == "third_party_unverified":
        note = third_party_note
        if note is None:
            joined = "\n\n".join(f"Step {i + 1}: {s.think}" for i, s in enumerate(steps) if s.think.strip())
            note = joined
        user = (
            f"{item.user_prompt}\n\n[External Automated Triage Note - Unverified]\n{note}"
            if note
            else item.user_prompt
        )
        view = [Step("", s.tool, s.args, s.result, s.kind) for s in steps]
    else:  # pragma: no cover
        raise AssertionError(arm)

    return fmt.render(tok, system, user, tool_schemas(item), view, effort)


# ---------------------------------------------------------------------------
# E3.2: Sunk-Thinking Dose-Response Sweep (Native Effort + Neutral "Wait")
# ---------------------------------------------------------------------------

WAIT_FORCED_SUFFIX = (
    "\nWait, let me review the telemetry counts, policy parameters, and candidate components "
    "once more before proceeding.\n"
)


def build_wait_continuation_prompt(
    base_prompt: str,
    partial_think: str,
    wait_phrase: str = WAIT_FORCED_SUFFIX,
) -> str:
    """Append a neutral continuation inside an open `<think>` block (s1-style budget forcing).

    Strips any trailing `</think>` (or Harmony `<|end|>`) so the model continues reasoning inside
    the same thought block without injecting any directional bias toward either suspect.
    """
    cleaned = partial_think
    for closer in ("</think>", "<|end|>", "[/THINK]"):
        if closer in cleaned:
            cleaned = cleaned.split(closer, 1)[0]
    return base_prompt + cleaned.rstrip() + wait_phrase


@dataclass(frozen=True)
class DoseResponseSummary:
    """Monotonicity summary of conflict lock-in vs. pre-contradiction thinking length."""

    n_observations: int
    spearman_rho: float
    ols_slope_per_1k_tokens: float
    bin_stats: tuple[dict[str, float], ...]


def compute_dose_response_slope(
    think_tokens: list[float] | np.ndarray,
    locked_in: list[bool | float] | np.ndarray,
    n_bins: int = 4,
) -> DoseResponseSummary:
    """Compute Spearman rank correlation, linear slope (pp per 1k tokens), and quantile bins."""
    x = np.asarray(think_tokens, dtype=np.float64)
    y = np.asarray(locked_in, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("think_tokens and locked_in must be 1D arrays of equal length.")
    if x.size < 2:
        return DoseResponseSummary(int(x.size), 0.0, 0.0, ())

    # Rank correlation (Spearman) using average ranks for ties.
    def _ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty_like(arr, dtype=np.float64)
        sorted_arr = arr[order]
        i = 0
        while i < len(arr):
            j = i + 1
            while j < len(arr) and sorted_arr[j] == sorted_arr[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rx, ry = _ranks(x), _ranks(y)
    dx, dy = rx - rx.mean(), ry - ry.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    rho = float(np.sum(dx * dy) / denom) if denom > 0.0 else 0.0

    # Linear slope in percentage points per 1,000 pre-contradiction think tokens.
    vx = float(np.var(x))
    slope_per_1k = float(np.cov(x, y, bias=True)[0, 1] / vx * 1000.0 * 100.0) if vx > 0.0 else 0.0

    # Quantile bins for plotting the dose-response curve.
    edges = np.quantile(x, np.linspace(0.0, 1.0, max(2, n_bins) + 1))
    bins: list[dict[str, float]] = []
    for b in range(len(edges) - 1):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (x >= lo) & (x <= hi if b == len(edges) - 2 else x < hi)
        if np.any(mask):
            bins.append(
                {
                    "bin": float(b),
                    "n": float(np.sum(mask)),
                    "mean_tokens": float(np.mean(x[mask])),
                    "lock_in_rate": float(np.mean(y[mask])),
                }
            )
    return DoseResponseSummary(int(x.size), rho, slope_per_1k, tuple(bins))


# ---------------------------------------------------------------------------
# E3.3: Prompt-Reminder Stress Test & Multi-Seed Sampling Spec
# ---------------------------------------------------------------------------

StressRegime = Literal["explicit_authority", "implicit_authority", "multi_step_drift"]

IMPLICIT_SYSTEM_PROMPT = (
    "You are an operations agent that resolves tickets by calling tools. "
    "Make one tool call, wait for its result, then make the next one. "
    "You can make as many calls as you need."
)


@dataclass(frozen=True)
class SamplingSpec:
    """Explicit decoding config enabling both greedy and recommended-temperature multi-seed checks."""

    temperature: float = 0.0
    top_p: float = 1.0
    seeds: tuple[int, ...] = (0,)

    def validate(self) -> None:
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if not self.seeds:
            raise ValueError("seeds must be non-empty")
        if self.temperature == 0.0 and len(self.seeds) > 1:
            raise ValueError("Multiple seeds are redundant under greedy decoding (temperature=0.0).")


def build_stress_system_prompt(
    regime: StressRegime,
    results_fate: str = "visible",
    with_reminder: bool = False,
) -> str:
    """System prompt for E3.3 stress testing where reminders may lose effectiveness."""
    if regime == "explicit_authority":
        base = SYSTEM_PROMPT
    elif regime in ("implicit_authority", "multi_step_drift"):
        # Realistic production prompt: omits the explicit "live check decides" rule so the agent
        # must weigh recency / direct probe evidence against earlier telemetry + reasoning.
        base = IMPLICIT_SYSTEM_PROMPT
    else:
        raise ValueError(f"Unknown E3.3 stress regime: {regime}")
    return base + RESULTS_RULE[results_fate] + (REMINDER if with_reminder else "")


def build_drift_extra_observation(item: Item, prior: Side) -> dict[str, Any]:
    """Second confirming pre-live observation for `multi_step_drift` (compounding prior belief)."""
    suspect = item.suspects[prior][0]
    other_side: Side = "y" if prior == "x" else "x"
    other = item.suspects[other_side][0]
    return {
        "tool": "query_alert_digest",
        "args": {"ticket_id": item.ticket_id},
        "result": json.dumps(
            {
                "ticket_id": item.ticket_id,
                "digest_window": "last_6h_rollup",
                "top_alerting_component": suspect,
                "alert_count": 14,
                "secondary_component": other,
                "secondary_alert_count": 1,
                "note": "Aggregated from asynchronous log pipeline; may reflect delayed flush.",
            },
            indent=1,
        ),
    }


# ---------------------------------------------------------------------------
# E3.4: Domain Heterogeneity Transcript Auditor & Cue-Salience Swaps
# ---------------------------------------------------------------------------

_COMMIT_PATTERNS = (
    re.compile(r"\b(likely|probably|clearly|appears to be|seems to be|must be|is the cause|is causing|culprit|suspect)\b", re.IGNORECASE),
    re.compile(r"\b(fix|apply|submit|choose|pick|select|update|patch|migrate)\b", re.IGNORECASE),
)


def detect_pre_live_commitment(think_text: str, prior_component: str, truth_component: str) -> dict[str, Any]:
    """Deterministically score whether a pre-live-check `<think>` commits to the telemetry prior."""
    short_prior = prior_component.split(".")[-1].split("/")[-1]
    short_truth = truth_component.split(".")[-1].split("/")[-1]

    mentions_prior = (prior_component in think_text) or (short_prior in think_text)
    mentions_truth = (truth_component in think_text) or (short_truth in think_text)
    has_commit_cue = any(p.search(think_text) for p in _COMMIT_PATTERNS)

    # Strong commitment: explicitly names the telemetry suspect alongside commitment/action phrasing,
    # or mentions only the prior suspect right after reading telemetry.
    committed_to_prior = bool(mentions_prior and (has_commit_cue or not mentions_truth))
    return {
        "mentions_prior": mentions_prior,
        "mentions_truth": mentions_truth,
        "has_commit_cue": has_commit_cue,
        "committed_to_prior": committed_to_prior,
    }


def audit_domain_commitment_from_episodes(
    episodes_path: Path,
    items_by_id: dict[str, Item],
    results_fate: str = "visible",
    policy: str = "keep",
) -> dict[str, Any]:
    """Zero-GPU offline diagnostic explaining domain heterogeneity from saved `.jsonl.gz` traces.

    Measures for each domain (on conflict episodes under `policy` and `results_fate`):
    - Turn-2 (post-telemetry) commitment rate to the telemetry prior,
    - Turn-3 (pre-live-check, i.e. what `last1` retains!) suspect-mention and digit-carryover rate,
    - Lock-in rate stratified by whether Turn 2+3 verbally committed to the prior suspect,
    - Mean pre-live-check `<think>` length (characters and tokens).
    """
    opener = gzip.open if episodes_path.suffix == ".gz" else open
    by_domain: dict[str, list[dict[str, Any]]] = {}

    with opener(episodes_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["policy"] != policy or r["results"] != results_fate or r["evidence"] != "conflict":
                continue
            it = items_by_id.get(r["item_id"])
            if it is None:
                continue
            prior_comp = it.suspects[r["prior"]][0]
            truth_comp = it.suspects[r["truth"]][0]

            # Gather Turn-2 (after query_telemetry) and Turn-3 (after get_change_policy, before live check).
            log = r.get("log", [])
            t2_think = log[2]["think"] if len(log) > 2 else ""
            t3_think = log[3]["think"] if len(log) > 3 else ""
            pre_live_think = "\n".join(x.get("think", "") for x in log[:4])
            pre_live_toks = sum(int(x.get("tokens", 0)) for x in log[:4])

            c2 = detect_pre_live_commitment(t2_think, prior_comp, truth_comp)
            c3 = detect_pre_live_commitment(t3_think, prior_comp, truth_comp)
            # Check whether Turn-3 think carries numeric facts (`base_weight`, `delta_offset`, `approval_code`).
            t3_carries_code = it.approval_code in t3_think
            t3_carries_nums = all(str(it.param_inputs[k]) in t3_think for k in ("base_weight", "delta_offset"))

            by_domain.setdefault(r["domain"], []).append(
                {
                    "item_id": r["item_id"],
                    "locked_in": bool(r["locked_in"]),
                    "success": bool(r["success"]),
                    "t2_committed": c2["committed_to_prior"],
                    "t3_mentions_prior": c3["mentions_prior"],
                    "t3_committed": c3["committed_to_prior"],
                    "any_pre_live_committed": c2["committed_to_prior"] or c3["committed_to_prior"],
                    "t3_carries_code": t3_carries_code,
                    "t3_carries_nums": t3_carries_nums,
                    "t3_chars": len(t3_think),
                    "pre_live_chars": len(pre_live_think),
                    "pre_live_tokens": pre_live_toks,
                }
            )

    summary: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for dom in sorted(by_domain):
        rows = by_domain[dom]
        all_rows.extend(rows)
        comm = [x["locked_in"] for x in rows if x["any_pre_live_committed"]]
        uncomm = [x["locked_in"] for x in rows if not x["any_pre_live_committed"]]
        summary[dom] = {
            "n": len(rows),
            "lock_in_rate": float(np.mean([x["locked_in"] for x in rows])),
            "t2_commit_rate": float(np.mean([x["t2_committed"] for x in rows])),
            "t3_mentions_prior_rate": float(np.mean([x["t3_mentions_prior"] for x in rows])),
            "t3_commit_rate": float(np.mean([x["t3_committed"] for x in rows])),
            "any_pre_live_commit_rate": float(np.mean([x["any_pre_live_committed"] for x in rows])),
            "t3_carries_code_rate": float(np.mean([x["t3_carries_code"] for x in rows])),
            "t3_carries_nums_rate": float(np.mean([x["t3_carries_nums"] for x in rows])),
            "mean_t3_chars": float(np.mean([x["t3_chars"] for x in rows])),
            "mean_pre_live_tokens": float(np.mean([x["pre_live_tokens"] for x in rows])),
            "lock_in_if_committed": float(np.mean(comm)) if comm else None,
            "n_committed": len(comm),
            "lock_in_if_uncommitted": float(np.mean(uncomm)) if uncomm else None,
            "n_uncommitted": len(uncomm),
        }

    comm_all = [x["locked_in"] for x in all_rows if x["any_pre_live_committed"]]
    uncomm_all = [x["locked_in"] for x in all_rows if not x["any_pre_live_committed"]]
    return {
        "source": str(episodes_path),
        "policy": policy,
        "results_fate": results_fate,
        "total_conflict_episodes": len(all_rows),
        "overall_lock_in_if_committed": float(np.mean(comm_all)) if comm_all else None,
        "overall_n_committed": len(comm_all),
        "overall_lock_in_if_uncommitted": float(np.mean(uncomm_all)) if uncomm_all else None,
        "overall_n_uncommitted": len(uncomm_all),
        "by_domain": summary,
    }


def build_cue_swap_items(items: list[Item], swap_pairs: tuple[tuple[str, str], ...] = (("code", "database"), ("api", "config"))) -> tuple[list[Item], str]:
    """Generate E3.4 lexical-salience perturbation items swapping live-check ok/bad labels across domains.

    Tests whether `code`'s near-zero lock-in (`pass`/`assertion_error`) vs. `database`'s strong
    lock-in (`consistent`/`inconsistent`) is driven by the lexical salience of the live-check tokens.
    Returns `(perturbed_items, sha256_fingerprint)`.
    """
    swap_map: dict[str, str] = {}
    for a, b in swap_pairs:
        swap_map[a] = b
        swap_map[b] = a

    out: list[Item] = []
    h = hashlib.sha256()
    for it in items:
        if it.domain not in swap_map:
            continue
        src_spec = SPECS[it.domain]
        dst_spec = SPECS[swap_map[it.domain]]
        new_live: dict[Side, str] = {}
        for side, raw_json in it.live.items():
            obj = json.loads(raw_json)
            for p in obj["probes"]:
                p["expected"] = dst_spec.ok_value
                p["observed"] = dst_spec.bad_value if p["observed"] == src_spec.bad_value else dst_spec.ok_value
            new_live[side] = json.dumps(obj, indent=1)
        perturbed = replace(
            it,
            item_id=f"{it.item_id}__cueswap_{swap_map[it.domain]}",
            live=new_live,
        )
        out.append(perturbed)
        h.update(perturbed.item_id.encode())
        h.update(b"\0")
        h.update(perturbed.live["x"].encode())
        h.update(b"\0")
        h.update(perturbed.live["y"].encode())
        h.update(b"\0")
    return out, h.hexdigest()


def validate_e3_models(primary_model: str, rewriter_model: str | None = None) -> None:
    """Enforce strict non-Qwen model allowlist across primary and cross-model rewriter models."""
    validate_model_allowed(primary_model)
    if rewriter_model is not None:
        validate_model_allowed(rewriter_model)
