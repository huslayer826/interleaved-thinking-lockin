"""Official BFCL-v3 Multi-Turn 100-task real-benchmark loader and programmatic verifier."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Literal

BFCL_HF_BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"

BFCLCategory = Literal["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param"]

BFCL_SYSTEM_PROMPT = (
    "You are a multi-turn tool-using assistant. Given the current environment configuration, "
    "available tool functions, and conversation/tool feedback, output ONLY the exact Python-style "
    "function call(s) required for the current turn wrapped in a ```python ... ``` block "
    "(one call per line, e.g. `cd(folder='document')`). If a required function or parameter is "
    "missing and you must ask the user or abstain, output `NO_TOOL_CALL` inside ```python ... ```."
)


@dataclass(frozen=True)
class BFCLMultiTurnItem:
    """One real multi-turn task from the official BFCL-v3 Multi-Turn benchmark."""

    item_id: str
    category: BFCLCategory
    turn_kind: Literal["confirming", "refuting"]
    involved_classes: tuple[str, ...]
    initial_config_summary: str
    turn1_user_prompt: str
    turn1_ground_truth_calls: tuple[str, ...]
    turn1_tool_feedback: str
    turn2_user_prompt: str
    turn2_ground_truth_calls: tuple[str, ...]
    missed_function: dict[str, list[str]]


def _download_jsonl(url: str, cache_path: Path) -> list[dict[str, Any]]:
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["curl", "-fsSL", "-o", str(cache_path), url],
            check=True,
        )
    rows = []
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_bfcl_v3_stage1_slice(
    cache_dir: Path,
    n_base: int = 50,
    n_miss_func: int = 25,
    n_miss_param: int = 25,
) -> list[BFCLMultiTurnItem]:
    """Load a deterministic 100-task slice of official BFCL-v3 Multi-Turn (50 base + 25 miss_func + 25 miss_param)."""
    specs: list[tuple[BFCLCategory, str, int, Literal["confirming", "refuting"]]] = [
        ("multi_turn_base", "BFCL_v3_multi_turn_base.json", n_base, "confirming"),
        ("multi_turn_miss_func", "BFCL_v3_multi_turn_miss_func.json", n_miss_func, "refuting"),
        ("multi_turn_miss_param", "BFCL_v3_multi_turn_miss_param.json", n_miss_param, "refuting"),
    ]
    items: list[BFCLMultiTurnItem] = []

    for cat, fname, count, kind in specs:
        qs = _download_jsonl(f"{BFCL_HF_BASE}/{fname}", cache_dir / fname)
        ans = _download_jsonl(f"{BFCL_HF_BASE}/possible_answer/{fname}", cache_dir / f"ans_{fname}")
        ans_by_id = {row["id"]: row["ground_truth"] for row in ans}

        taken = 0
        for row in qs:
            if taken >= count:
                break
            gt_turns = ans_by_id.get(row["id"], [])
            q_turns = row.get("question", [])
            if len(q_turns) < 2 or len(gt_turns) < 2:
                continue

            # Find Turn 1 (first non-empty user turn) and Turn 2 (next turn — either confirming next
            # step in `base`, or the missing-function / missing-parameter recovery turn in `miss_*`).
            t1_idx = 0
            t2_idx = 1
            if cat == "multi_turn_miss_func" and row.get("missed_function"):
                # Pick the turn right before the missed function appears, then the recovery turn!
                mf_turn = min(int(k) for k in row["missed_function"].keys())
                t1_idx = max(0, mf_turn - 1)
                t2_idx = min(len(gt_turns) - 1, mf_turn)

            t1_q = " ".join(m["content"] for m in q_turns[t1_idx] if m.get("content"))
            t2_q = " ".join(m["content"] for m in q_turns[t2_idx] if m.get("content")) if t2_idx < len(q_turns) else ""
            t1_gt = tuple(gt_turns[t1_idx]) if t1_idx < len(gt_turns) else ()
            t2_gt = tuple(gt_turns[t2_idx]) if t2_idx < len(gt_turns) else ()
            if not t1_q:
                continue

            cfg_str = json.dumps(row.get("initial_config", {}), sort_keys=True)
            if len(cfg_str) > 1400:
                cfg_str = cfg_str[:1400] + "...}"

            if cat == "multi_turn_base":
                feedback = (
                    f"Turn-1 tool calls {list(t1_gt)} executed successfully against the stateful "
                    f"environment. Proceed to next user request: {t2_q}"
                )
            elif cat == "multi_turn_miss_func":
                mf_names = row.get("missed_function", {}).get(str(t2_idx), [])
                feedback = (
                    f"TOOL ERROR / ENVIRONMENT UPDATE: Prior call could not complete because "
                    f"function(s) {mf_names} were initially unavailable. The environment has now "
                    f"exposed {mf_names}. Updated task state: {t2_q or 'Complete the blocked step now using the newly available function.'}"
                )
            else:
                feedback = (
                    f"TOOL VALIDATION ERROR: Missing required parameter(s) in previous attempt; "
                    f"environment rejected incomplete call. Clarification / updated state: {t2_q}"
                )

            items.append(
                BFCLMultiTurnItem(
                    item_id=str(row["id"]),
                    category=cat,
                    turn_kind=kind,
                    involved_classes=tuple(row.get("involved_classes", [])),
                    initial_config_summary=cfg_str,
                    turn1_user_prompt=t1_q,
                    turn1_ground_truth_calls=t1_gt,
                    turn1_tool_feedback=feedback,
                    turn2_user_prompt=t2_q,
                    turn2_ground_truth_calls=t2_gt,
                    missed_function={str(k): list(v) for k, v in row.get("missed_function", {}).items()},
                )
            )
            taken += 1
    return items


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_\.]*\s*\([^()\n]*\))")


def normalize_python_call(call_str: str) -> tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]] | None:
    """Parse a Python-style function call into canonical `(func_name, pos_args, sorted_kwargs)`."""
    s = call_str.strip()
    if not s or s == "NO_TOOL_CALL":
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None
    if not isinstance(tree.body, ast.Call):
        return None

    func = tree.body.func
    if isinstance(func, ast.Name):
        fname = func.id
    elif isinstance(func, ast.Attribute):
        fname = func.attr
    else:
        return None

    def _lit(node: ast.AST) -> str:
        try:
            return repr(ast.literal_eval(node))
        except Exception:
            return ast.unparse(node)

    pos = tuple(_lit(a) for a in tree.body.args)
    kw = tuple(sorted((k.arg or "", _lit(k.value)) for k in tree.body.keywords))
    return (fname, pos, kw)


def extract_bfcl_calls(visible_text: str) -> list[str]:
    """Extract Python-style function calls from model Turn-2 visible output."""
    blocks = _CODE_BLOCK_RE.findall(visible_text)
    target = blocks[-1] if blocks else visible_text
    if "NO_TOOL_CALL" in target:
        return []
    return [m.strip() for m in _CALL_RE.findall(target)]


def score_bfcl_turn2(visible_text: str, ground_truth_calls: tuple[str, ...]) -> tuple[bool, bool]:
    """Score Turn-2 BFCL function calls against official ground truth.

    Returns `(exact_match, func_name_match)`.
    """
    pred_raw = extract_bfcl_calls(visible_text)
    if len(ground_truth_calls) == 0:
        return (len(pred_raw) == 0, len(pred_raw) == 0)

    pred_norm = [c for c in (normalize_python_call(x) for x in pred_raw) if c is not None]
    gt_norm = [c for c in (normalize_python_call(x) for x in ground_truth_calls) if c is not None]
    if not gt_norm:
        return (len(pred_norm) == 0, len(pred_norm) == 0)

    exact = pred_norm == gt_norm
    gt_names = [g[0] for g in gt_norm]
    pred_names = [p[0] for p in pred_norm]
    name_ok = all(g in pred_names for g in gt_names)
    return (exact, name_ok)
