# Negative / experimental results on AC922 (6×V100-16GB, POWER9)

These experiments were run on the same AC922 + 6×V100-16GB + DeepSeek-V4.1-Flash-1214 UD-IQ1_M
setup. They are kept because "what did not help" is useful to whoever tries next. All are
reversible; production runs the best configuration only.

| Experiment | Result | Verdict |
|---|---|---|
| `cudaHostAlloc` instead of pageable RAM + `cudaHostRegister` (`ram-hostalloc-experiment.patch`) | 4-prompt c1 pooled 57.5 tok/s vs 56.3–58.9 (v0.18); 63.8 GiB pinned via `cudaHostAlloc` (log: "CUDA-pinned through host VMM"), no gain | Not kept. Maya's 1.8× host-alloc win on GLM does not reproduce on Basalt's DeepSeek RAM tier (already ATS/host-VMM pinned). |
| NVLink2 peer access (`BASALT_PEER_NO_P2P=0`) | **30/30 ordered pairs enabled** after the DMA+UVA integrity probe; quality gate 20/20; c1 65.99 (reps 64.37/65.99/69.82) vs flagsA 69.81 (69.81/64.22/70.10) — **no single-stream gain** | Not kept for c1. P2P works correctly on AC922 (useful finding: Volta direct copies are safe here after the probe), but Basalt's DeepSeek decode exchanges peer rows through mapped host staging (`PeerExperts` h_x_/h_out_), so P2P only affects prefill/feature paths. |
| Per-island NUMA RAM tier (`numa-islands-experiment.patch`, `BASALT_NUMA_ISLANDS=1`) | 40 layers bound: node0 19 / node8 21; quality gate 20/20; c1 65.26 vs flagsA 69.81 (-6.5%), c4 29.03 vs 36.23, c8 31.81 vs 37.67; mean power 550 W vs 576 W | Rejected in this form. CPU pool's 43 workers are global, so once a layer's RAM is bound to node8, node0 workers hit remote memory; a full fix needs per-socket CPU pools and per-node peer/main staging. Patch kept for future work. |
| `--draft-experts 64` on top of flagsA | start fails: `CUDA0 KV pool cannot back the first position (0 bytes available, 35651584 needed)` | Not possible with `--kv fp16` + `--peer-reserve-mib 128` holding VRAM; would need to give back KV/peer VRAM. |
| Lossless flag bundle on rp010 (`--exp dspark_moe_grouped=1 --suffix-draft 2 --pool-workers 88`) | c1 61.15 vs rp010 62.68; quality 20/20 | Not kept as a bundle; `pool-workers 88` breaks the L3-group pinning (>44 logical cores) and `suffix-draft 2` added no gain on the 4-prompt benchmark. |
| `--route-tail-skip 5` on rp010 | c1 61.38 vs rp010 62.68; quality 20/20 | Not kept (R=5 dropped only a few misses after route-prior 0.1 already trimmed them). |
| `--expert-cache 480` on top of flagsA | start refused: `--expert-cache 480: only 10 per layer fit (1.90 GiB free, 0 MiB reserve); use a smaller value or auto` | The auto planner already fills the main card's copy tier to the limit the prompt/KV headroom allows (10/layer in flagsA); the 1.9 GiB "free" is not usable for more copy slots. |
| Exact + lossless flags isolated (v0.18, 2026-12-31) | exact 56.32 → **60.82** c1 (+8.0%; reps 59.04/62.08/60.82), c4 32.74→35.02, c8 34.00→36.19, prefill 8K 857.5→882.0, 32K 1075.3→1104.8, quality 19/20 L1_PROD (same `incident` miss). Exact bundle: `--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1` (no `--route-prior`/`--route-tail-skip`). | Kept as the best lossless config. Lossy rp0.1+ts3 add +14.8% on top (→69.81, 20/20). |
