#!/usr/bin/env python3
"""Automated Claim & Number Audit for Paper 3 (AIF @ ICLR 2027).

Cross-checks every quantitative claim in `paper/main.tex` against committed JSON result files
under `results/` and fails on any mismatch (>0.15 pp rounding tolerance), banned model mentions
(`Qwen`), or missing source artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any


def _load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    tex_path = root / "paper" / "main.tex"
    if not tex_path.exists():
        print(f"ERROR: {tex_path} does not exist yet.", file=sys.stderr)
        return 1

    tex = tex_path.read_text(encoding="utf-8")
    errors: list[str] = []

    # 1. Strict zero-Qwen policy check (case-insensitive, excluding bibliography titles only if explicitly audited).
    if re.search(r"\bqwen\b|\bqwq\b|\btongyi\b", tex, re.IGNORECASE):
        errors.append("POLICY VIOLATION: Found banned model name (Qwen/QwQ/Tongyi) in paper/main.tex.")

    # 2. Verify zero internal job/code identifiers leaked into manuscript.
    for leak in ("676441", "676442", "676438", "it-ow-", "au-ow-", "ar-fr-", "/data/omary", "/Users/omar"):
        if leak in tex:
            errors.append(f"HYGIENE VIOLATION: Internal identifier '{leak}' found in paper/main.tex.")

    # 3. Verify every committed result JSON referenced in manifest matches declared macros or numbers.
    manifest_path = root / "paper" / "claims_manifest.json"
    if not manifest_path.exists():
        errors.append("MISSING MANIFEST: paper/claims_manifest.json is required for 0-mismatch verification.")
    else:
        manifest = _load_json(manifest_path)
        for claim in manifest.get("claims", []):
            src = root / claim["source_json"]
            if not src.exists():
                errors.append(f"MISSING SOURCE JSON: {claim['source_json']} for claim '{claim['id']}'")
                continue
            data = _load_json(src)
            # Traverse dotted key path
            cur: Any = data
            try:
                for key in claim["json_path"].split("."):
                    cur = cur[key]
            except Exception as exc:
                errors.append(f"BAD JSON PATH '{claim['json_path']}' in {claim['source_json']}: {exc}")
                continue
            expected_val = float(cur) * float(claim.get("scale", 1.0))
            expected_str = claim["expected_tex_substring"]
            if expected_str not in tex:
                errors.append(
                    f"CLAIM MISMATCH [{claim['id']}]: substring '{expected_str}' not found in paper/main.tex "
                    f"(raw JSON value scaled = {expected_val:.4f})."
                )
            # Also verify numeric consistency between expected_tex_substring and expected_val
            nums = re.findall(r"[-+]?\d+\.\d+", expected_str)
            if nums and "numeric_index" in claim:
                parsed_num = float(nums[int(claim["numeric_index"])])
                tol = float(claim.get("tol", 0.15))
                if abs(parsed_num - expected_val) > tol:
                    errors.append(
                        f"ROUNDING MISMATCH [{claim['id']}]: TeX shows {parsed_num}, JSON gives {expected_val:.4f} (tol={tol})."
                    )

    if errors:
        print(f"AUDIT FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(f"AUDIT PASSED: 0 mismatches across {len(_load_json(manifest_path).get('claims', []))} verified claims.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
