"""Offline CLI to build, verify zero Stage-1 overlap, and fingerprint Stage-2 Crossover-v2 datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from itlock.stage2.e2_crossover_v2 import (
    assert_disjoint_from_stage1,
    build_stage2_items,
    fingerprint_v2,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and fingerprint fresh Stage-2 Crossover-v2 items (zero GPU).")
    ap.add_argument("--out", type=Path, default=Path("results/stage2_offline/e2_crossover_v2_manifest.json"))
    args = ap.parse_args()

    assert_disjoint_from_stage1()
    manifest: dict[str, object] = {"disjoint_from_stage1": True, "splits": {}}
    for split in ("dev", "test"):
        for mode in ("standard_5turn", "extended_7turn"):
            items = build_stage2_items(split=split, copies=2, horizon_mode=mode)  # type: ignore[arg-type]
            key = f"{split}_{mode}"
            by_dom: dict[str, int] = {}
            for it in items:
                by_dom[it.domain] = by_dom.get(it.domain, 0) + 1
            manifest["splits"][key] = {  # type: ignore[index]
                "n_tickets": len(items),
                "n_paired_episodes_per_cell": len(items) * 4,
                "by_domain": by_dom,
                "sha256": fingerprint_v2(items),
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
