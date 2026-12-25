#!/usr/bin/env python3
"""Run the crossover benchmark for one model and write one JSON record per episode."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

from itlock.crossover.env import RESULTS, tool_schemas
from itlock.crossover.formats import FORMATS
from itlock.crossover.items import build_items, fingerprint
from itlock.crossover.rollout import make_episodes, make_transplants, run, to_record
from itlock.models import validate_model_allowed


def surprise_records(engine, fmt, episodes, effort) -> list[dict]:
    """NLL of the live-check text under kept and stripped reasoning. The text is the same in both arms."""
    from itlock.crossover.rollout import POLICIES, Episode, ready_for_transplant

    todo, pairs = [], []
    mark = "\u241e"
    for e in episodes:
        if e.policy.name != "keep" or not ready_for_transplant(e):
            continue
        for pol in ("keep", "strip"):
            probe = Episode(e.item, e.prior, e.truth, POLICIES[pol], e.results, steps=e.steps[:4])
            view = probe.view()
            live = view[-1].result
            view[-1] = type(view[-1])(view[-1].think, view[-1].tool, view[-1].args, mark, view[-1].kind)
            text = fmt.render(engine.tok, probe.system(), e.item.user_prompt, tool_schemas(e.item), view, effort)
            # Harmony JSON-escapes tool results, so escape the live text the same way.
            shown = json.dumps(live, ensure_ascii=False)[1:-1] if f'"{mark}"' in text else live
            prefix = text.split(mark)[0]
            todo.append((e, pol))
            pairs.append((prefix, prefix + shown))
    nll = engine.nll_after(pairs)
    return [
        {
            "item_id": e.item.item_id,
            "archetype_id": e.item.archetype_id,
            "prior": e.prior,
            "truth": e.truth,
            "evidence": "agree" if e.prior == e.truth else "conflict",
            "results": e.results,
            "context": pol,
            "nll": [round(v, 5) for v in x],
        }
        for (e, pol), x in zip(todo, nll)
    ]


class Cache:
    """Greedy generations saved as they finish, so an interrupted run resumes without repeating work."""

    def __init__(self, path: Path, generate, chunk: int = 512) -> None:
        self.path, self.generate, self.chunk, self.reused = path, generate, chunk, 0
        self.done: dict[str, tuple[str, str, int]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    k, *v = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a crash
                self.done[k] = tuple(v)

    def __call__(self, prompts: list[str], max_tokens: int) -> list[tuple[str, str, int]]:
        keys = [hashlib.sha256(f"{max_tokens}\0{p}".encode()).hexdigest() for p in prompts]
        todo = [(k, p) for k, p in dict(zip(keys, prompts)).items() if k not in self.done]
        self.reused += len(set(keys)) - len(todo)
        for i in range(0, len(todo), self.chunk):
            part = todo[i : i + self.chunk]
            outs = self.generate([p for _, p in part], max_tokens)
            with self.path.open("a", encoding="utf-8") as fh:
                for (k, _), o in zip(part, outs):
                    self.done[k] = o
                    fh.write(json.dumps([k, *o], ensure_ascii=False) + "\n")
        return [self.done[k] for k in keys]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N items per domain")
    ap.add_argument("--skip", type=int, default=0, help="leave out the first N items per domain")
    ap.add_argument("--policies", nargs="+", default=["keep", "strip", "last1", "keep_remind"])
    ap.add_argument("--results", nargs="+", choices=RESULTS, default=list(RESULTS), help="fate of old tool results")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--engine", choices=["vllm", "mlx"], default="vllm")
    ap.add_argument("--transplant", action="store_true")
    ap.add_argument("--surprise", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    spec = validate_model_allowed(a.model)
    fmt = FORMATS[spec.family]
    items = build_items(a.split, a.copies)
    if a.limit or a.skip:
        seen: dict[str, int] = {}
        kept = []
        for it in items:
            seen[it.domain] = seen.get(it.domain, 0) + 1
            if a.skip < seen[it.domain] <= a.skip + (a.limit or len(items)):
                kept.append(it)
        items = kept

    from itlock.crossover import engines

    engine = (engines.VLLMEngine if a.engine == "vllm" else engines.MLXEngine)(a.model, max_model_len=a.max_model_len, gpu_mem=a.gpu_mem)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def tick(turn: int, n: int) -> None:
        print(f"[{time.time() - t0:7.0f}s] turn {turn}: {n} generations", flush=True)

    def dump(eps, name: str) -> None:
        path = a.out / f"{name}.jsonl.gz"
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            for e in eps:
                fh.write(json.dumps(to_record(e, spec.key), ensure_ascii=False) + "\n")
        tmp.rename(path)
        print(f"wrote {path} ({len(eps)} episodes)", flush=True)

    cache = Cache(a.out / "cache.jsonl", engine.generate)
    gen = lambda prompts: cache(prompts, a.max_tokens)
    eps = make_episodes(items, a.policies, a.results)
    run(eps, fmt, engine.tok, gen, a.max_steps, a.effort, tick)
    dump(eps, "episodes")

    if a.transplant:
        tr = make_transplants(eps)
        run(tr, fmt, engine.tok, gen, a.max_steps - 4, a.effort, tick)
        dump(tr, "transplant")
    if a.surprise:
        rows = surprise_records(engine, fmt, eps, a.effort)
        with gzip.open(a.out / "surprise.jsonl.gz", "wt", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"wrote surprise ({len(rows)} rows)", flush=True)

    stamp = Path("COMMIT")  # written when the code is pushed to a VM without a git checkout
    commit = stamp.read_text().strip() if stamp.exists() else subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    versions = {}
    for mod in ("vllm", "transformers", "torch", "mlx_lm"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    meta = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "hf_id": spec.hf_id,
        "off_template": fmt.off_template,
        "fingerprint": fingerprint(items),
        "n_items": len(items),
        "commit": commit,
        "reused_generations": cache.reused,
        "versions": versions,
        "host": platform.platform(),
        "seconds": round(time.time() - t0, 1),
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
