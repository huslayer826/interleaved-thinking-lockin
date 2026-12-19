# Paper 3 Status — The Interleaved-Thinking Paradox (NeurIPS 2027)

- **Last Updated**: 2026-12-19 04:36 EST
- **Repository**: `huslayer826/interleaved-thinking-lockin` (private, standalone)
- **Cluster Dir**: `/data/omary/neurips27_interleaved_thinking/` (currently 1.7 MB used)
- **Deployed Immutable Snapshot**: `/data/omary/neurips27_interleaved_thinking/snapshots/29107c6`
- **Slurm Prefix**: `it-*`
- **Current Stage**: **Stage 1 RUNNING (`it-s1-oss20b` active on `GPU44`; remaining 4 models awaiting HF cache path / `/data/omary` quota headroom)**

## Running
- `676167` `it-s1-oss20b` (`gpt-oss-20b`, read-only local cache, `GPU44`, NVIDIA A40 SM 8.6): loaded in 17.5s (13.72 GiB), actively executing 256-pair controlled suite + native-effort sunk-length sweep + 100-task BFCL-v3 Multi-Turn slice.

## Diagnosed & Resolved
- Initial batch (`675871–675875`) hit `Disk quota exceeded` on `/data/omary` after downloading 13 GB of `Olmo-3-7B-Think` into `hf_cache`, causing Slurm `JobLaunchFailure (0:53)` on subsequent launches.
- Deleted our duplicate 13 GB `hf_cache` inside `/data/omary/neurips27_interleaved_thinking/hf_cache` (restored `/data/omary` writability; total Paper 3 footprint = 1.7 MB) and cleaned up orphaned `it-wb-*` jobs `675876–675878`.

## Blockers / Decisions Needed
- `/data/omary` has ~12–13 GB of ZFS quota headroom remaining (insufficient to duplicate ~76 GB of HF weights for `Olmo-3-7B-Think`, `R1-Distill-Llama-8B`, `Nemotron-Nano-9B-v2`, and `Phi-4-reasoning`). Need either:
  1. The read-only path to any already-downloaded HF cache on GAIVI for those 4 models, OR
  2. Approval to cache HF weights under `/home/o/omary/.cache/huggingface` (or `/data/omary` after freeing space) while keeping all Paper 3 code, logs, and results strictly under `/data/omary/neurips27_interleaved_thinking/`.

## GAIVI Queue / GPU State
- All `au-*` A40 jobs finished; `GPU44` has 2 additional A40 GPUs completely idle right now.

## Next Step
Inspect `it-s1-oss20b` (`676167`) results in ~12 minutes, and launch the remaining 4 Stage-1 models + 3 white-box runs as soon as the HF cache path / quota headroom is confirmed.
