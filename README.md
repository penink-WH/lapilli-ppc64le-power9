# 763B MoE LLM on IBM POWER9 + 6×V100-16GB — Lapilli/Basalt ppc64le port

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform: ppc64le](https://img.shields.io/badge/platform-ppc64le%20%2F%20POWER9-blue.svg)](#)
[![GPU: 6× V100-16GB](https://img.shields.io/badge/GPU-6%C3%97%20Tesla%20V100--SXM2--16GB-76b900.svg)](#)
[![Model: DeepSeek-V4.1-Flash-1214](https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214%20(763B)-purple.svg)](#)
[![GPURanked: PR #2](https://img.shields.io/badge/GPURanked-community%20receipt%20PR%20%232-orange.svg)](https://github.com/GPURanked/recipes/pull/2)

> **TL;DR:** We ported the Basalt/Lapilli V100 inference engine to **IBM POWER9 (ppc64le)** and ran
> **DeepSeek-V4.1-Flash-1214 (763B parameters, Unsloth UD-IQ1_M)** on a used **IBM Power System AC922**
> with **6× Tesla V100-SXM2-16GB (96 GB total GPU memory)** — no modern GPUs, no cloud.
> On the 6-GPU peer layout with the right NUMA placement: **55.5 / 82.8 / 53.0 tok/s decode**
> (conversation / structured / prose; token-weighted **~73 tok/s**), **571 tok/s prefill @4K**,
> **757 tok/s prefill @16K**. Under GPURanked's fixed natural-v1 benchmark: **52.92 tok/s c=1 decode**,
> **867 tok/s prefill @8K**, **1,093 tok/s prefill @32K**, quality gate **L1_PROD 20/20**.
>
> **Update 2026-12-29 — v0.18 port + single-stream tuning:** on Lapilli v0.18 the same box now runs
> **69.81 tok/s c=1** (GPURanked natural-v1, reps 69.81 / 64.22 / 70.10; quality gate **L1_PROD 20/20**)
> with `--max-running 1 --route-prior 0.1 --route-tail-skip 3 --peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1`.
> `--route-prior 0.1` and `--route-tail-skip 3` are **lossy routing flags** (they change expert routing; the exact
> run stays at 56.32 tok/s on v0.18 / 52.92 on the v0.17 receipt). See [2b](#2b-v018-port--single-stream-tuning-2026-12-29)
> and [experiments/](experiments/README.md) for what did **not** help (NVLink2 P2P, per-island NUMA, `cudaHostAlloc`).

📌 **If this report or patch helps you, please ⭐ star this repo** — it helps other POWER9/V100 and
budget-local-LLM people find it. [Report](REPORT.md) · [Patch](patches/lapilli-ppc64le.patch) ·
[Raw benchmarks](benchmarks/) · [GPURanked submission](https://github.com/GPURanked/recipes/pull/2)

![Lapilli ppc64le / AC922 6×V100 banner](assets/social-preview.png)

---

## Results at a glance

**Hardware:** IBM Power System AC922 — 2× POWER9 22-core SMT4 (44 cores / 176 hardware threads),
126 GB host DRAM (213 GiB visible with GPU NUMA nodes), 6× Tesla V100-SXM2-16GB (96 GB total),
AlmaLinux 8.10 ppc64le, CUDA 12.4.131 (the last ppc64le CUDA toolkit), driver 550.54.15, GCC 13.3.1.

**Model:** [`DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
(763.2B total parameters, 40 layers, 384 routed experts + 1 shared, top-6 routing) via
[Unsloth `UD-IQ1_M`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) → 241.7 GiB `.basalt`
pack + Q8_0 DSpark drafter + vision projector.

### 1) `basalt-bench` (mixed task suite; `-t conv,struct,prose -p 4096 --seed 1`)

| Configuration | conv (tok/s) | struct (tok/s) | prose (tok/s) | token-weighted | prefill 4096 (tok/s) |
|---|---:|---:|---:|---:|---:|
| No NUMA binding (default) | 40.1 | 56.0 | 26.3 | ~48 | 267 |
| `numactl --interleave=0,8 --cpunodebind=0,8` | **55.5** | **82.8** | **53.0** | **~73** | **571** |
| prefill 16384 (same NUMA run) | — | — | — | — | **757** |

### 2) GPURanked natural-v1 (reproducible community receipt, PR #2)

| Metric | Value |
|---|---:|
| c=1 single-stream decode | **52.92 tok/s** |
| c=8 aggregate decode (single-slot server; queued) | 31.06 tok/s |
| Cold prefill 8K | **867.24 tok/s** |
| Cold prefill 32K | **1,093.08 tok/s** |
| Peak VRAM / mean GPU power | 86,058 MiB / 550.65 W |
| Public quality gate | **L1_PROD · 20/20** |

`--reasoning-effort low` was chosen over `high` (48.25 tok/s) and `none` (58.26 tok/s but 16/20 → DQ).
**The two tables are different workloads and must not be mixed:** GPURanked natural-v1 is a fixed
four-domain, 256-token cold prompt benchmark; `basalt-bench` is our separate task suite. Raw JSON for both
is in [`benchmarks/`](benchmarks/) and [`public/receipts/`](https://github.com/GPURanked/recipes/pull/2).

### 2b) v0.18 port + single-stream tuning (2026-12-29)

Lapilli **v0.18.0-v100.1** (Basalt 0.11.0) was rebased onto the ppc64le port and compiled for AC922
(`patches/lapilli-v018-ppc64le.patch`; same vision Q8_0 fix carried). Single-stream `gpuranked-bench`
(natural-v1, `--reasoning-effort low`, `--gpu-mode peer` 6 cards, `numactl --interleave=0,8 --cpunodebind=0,8`):

| Config (on top of v0.18) | c=1 median tok/s (3 reps) | c=4 / c=8 agg | prefill 8K / 32K | Quality gate |
|---|---:|---:|---:|---|
| exact, `--max-running 1` | 56.32 (55.62 / 56.32 / 58.94) | 32.74 / 34.00 | 857.5 / 1075.3 | 19/20 L1_PROD |
| exact + `--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1` | **60.82 (59.04 / 62.08 / 60.82)** | 35.02 / 36.19 | 882.0 / 1104.8 | 19/20 L1_PROD |
| + `--route-prior 0.1` | 62.68 (59.78 / 62.81 / 62.68) | 34.24 / 35.43 | 860.0 / 1072.5 | 20/20 L1_PROD |
| + `--route-tail-skip 3` | 63.95 (63.55 / 66.84 / 63.95) | 34.82 / 36.57 | 860.6 / 1075.9 | 20/20 L1_PROD |
| **+ `--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1`** | **69.81 (69.81 / 64.22 / 70.10)** | **36.23 / 37.67** | **882.4 / 1103.0** | **20/20 L1_PROD** |

- Launch command (flagsA):
  `numactl --interleave=0,8 --cpunodebind=0,8 python -m serve.server ... --max-context 262144 --vision dynamic --reasoning-effort low --reasoning-budget-tokens 8192 --temperature 0.5 --max-running 1 --route-prior 0.1 --route-tail-skip 3 --peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1 --no-update-check`
  (engine `/home/lapilli-v018-src/bin/basalt`; `--peer-reserve-mib 128` moves 192 experts/layer onto the 5 peer
  cards instead of 185, `--kv fp16` uses a 0.80 GiB unrounded KV cache, `--exp dspark_moe_grouped=1` groups the
  DSpark drafter's experts; peak VRAM 88,111 MiB, mean power 576.5 W).
- **Exact + non-lossy flags isolated (2026-12-31, chris83 v0.19 ablation):** the three exact flags alone (`--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1`, no routing changes) lift exact v0.18 c1 **56.32 → 60.82 tok/s (+8.0%)**, c4 32.74→35.02, c8 34.00→36.19, prefill 8K 857.5→882.0, 32K 1075.3→1104.8, quality gate **19/20 L1_PROD** (same `incident` miss as plain exact). The remaining gap to 69.81 is the two disclosed lossy routing flags (+14.8%).
- **Lossy disclosure:** `--route-prior 0.1` + `--route-tail-skip 3` change expert routing. Basalt's own DeepSeek
  1214 measurements (RTX 5090 reference, `docs/precision/deepseek41.md`): `--route-prior 0.1` KLD 0.2803→0.2824, top-1 83.84→83.87%; `--route-tail-skip 3` KLD 0.2803→0.2865 (+0.0062), top-1 83.84→83.70%; no reference row for 0.1+3 together. Small but real. The 20-case GPURanked gate
  passed 20/20; exact single-stream on v0.18 is 56.32 tok/s (v0.17 receipt 52.92).
- **Negative results kept in [experiments/](experiments/README.md):** `cudaHostAlloc` RAM tier (no gain),
  NVLink2 P2P via `BASALT_PEER_NO_P2P=0` (30/30 ordered pairs verified on AC922 — P2P is correct here — but no c1
  gain, because decode peer rows use mapped host staging), per-island NUMA `mbind` (40 layers bound 19+21, c1
  63.95→65.26 slower: global CPU pool workers hit remote memory), `--draft-experts 64` (fails: KV pool 0 bytes).
- Raw receipts: `/home/gpuranked-rp010-ts3-flagsA-receipt.json` on the AC922; compact summary in
  [`benchmarks/gpuranked-v018-summary.json`](benchmarks/gpuranked-v018-summary.json).

### 3) Why the prefill numbers jump on long prompts
- **DeepSeek prompt-skip (default on):** only rows within 2,668 positions of the read's end run all 40
  layers; earlier rows stop at layer 20 (equivalent math, different rounding). At 32K, ~91% of rows run
  half the layers, so GPURanked 32K reports 1,093 tok/s vs 867 tok/s at 8K.
- **Workload matters:** GPURanked's fixed field-journal prompt is more repetitive and more
  expert-cache friendly than `basalt-bench`'s diverse prompts. The number is real for that workload, not
  a universal deep-prefill rate.

The largest single speedup was not a kernel: **NUMA placement**. The AC922 exposes CPU nodes 0 and 8
(distances 10 local / 40 cross-socket) plus six memory-only GPU NUMA nodes 250–255 at distance 80.
`numactl --interleave=0,8 --cpunodebind=0,8` gave roughly **1.5–2×** across decode/prefill.

---

## What was built

- **v0.18 port** (`patches/lapilli-v018-ppc64le.patch`): backport of the ppc64le/POWER9/CUDA-12.4 patch to
  Lapilli v0.18.0-v100.1, plus the vision Q8_0 fix carried into v0.18; binaries `basalt`, `basalt-bench`,
  `basalt-vision` built with GCC 13.3.1 + CUDA 12.4.131, sm_70.
- **ppc64le build support** (`cmake/ppc64.cmake`, `BASALT_PPC64`, CUDA 12.4 acceptance, Threads link,
  `cudaGetDriverEntryPointByVersion` compatibility shim via `basalt_cudaGetDriverEntryPointByVersion`).
- **POWER9 VSX CPU kernels** (`ggml_cpu_dots_ppc.cpp`, `ppc_mt.cpp`/`ppc_mt.hpp`): scalar/VSX ggml dots
  for IQ/K-quant/MXFP4/NVFP4/MXFP8 and **multi-token** IQ row kernels for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
  IQ2_S (ported/extended from Strata's `ppc_dot_mt_table`); hooked into `native_expert.cpp`.
  Microbenchmark at 64 rows × 8 tokens: **2.11× / 3.52× / 13.48× / 2.45× / 2.36×** vs 8 single-token calls
  (bitwise equal except IQ1_M 1.65e-5 max relative diff from float accumulation order).
- **Six-card support:** `kMaxSecondCards = 5` in `deepseek41/model.hpp` (main card + 5 peers); all 6 V100s
  work in peer mode with host-RAM expert tier (63.5 GiB) + 131.9 GiB loaded model.
- **Vision on AC922:** scalar ppc vision GEMM fallback; and a Q8_0→BF16 decode path in
  `src/vision/mmproj.cpp` so a Q8_0 projector GGUF loads in the vision encoder (verified with a real image
  request: model answered `Red`, HTTP 200).
- **Converter / deployment:** standalone Engram sidecar support, micromamba Python 3.12 env for ppc64le
  (no cp313/uv wheels), systemd unit with NUMA binding; verified `/health`, `/v1/models`, streaming and
  non-streaming chat, OpenAI tool calls, and vision.

See [`REPORT.md`](REPORT.md) for the full 170-line technical report, measurements, and reproducibility
details.

## Apply, build, serve

```sh
git clone https://github.com/chris83-dev/lapilli-v100 lapilli
cd lapilli && git checkout 1c40dc3
git apply /path/to/patches/lapilli-ppc64le.patch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=deepseek41 -DBUILD_TESTING=OFF -DBASALT_PYTHON_ENV=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CUDA_HOST_COMPILER=g++
ninja -C build -j 32
```

```sh
# Python 3.12 server env via micromamba (ppc64le has no uv wheels)
/opt/micromamba/bin/micromamba create -y -p /home/basalt-env/env -c conda-forge \
  python=3.12 numpy pillow jinja2 psutil pypdf pyyaml regex tqdm markupsafe

numactl --interleave=0,8 --cpunodebind=0,8 \
  /home/basalt-env/env/bin/python -m serve.server \
  --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt \
  --gpu 0,1,2,3,4,5 --gpu-mode peer --max-context 262144 \
  --vision dynamic --reasoning-effort low --reasoning-budget-tokens 8192 \
  --host 0.0.0.0 --port 47832
```

The vision Q8_0 fix is a separate small patch: [`patches/vision-q8-0-bf16.patch`](patches/vision-q8-0-bf16.patch).

## Honest status and roadmap

- **This is a fork, not upstream**: upstream Lapilli cannot test POWER9 hardware; our patch stays in this
  community repo. Upstream review: [chris83-dev/lapilli-v100#55](https://github.com/chris83-dev/lapilli-v100/issues/55).
- **We tested prompt CPU offload and rejected it:** forcing the RAM-tier experts onto the 44 POWER9 cores
  dropped prefill 4096 to 56 tok/s (vs 571 with V100 staging) because ~half the experts are RAM-tier in
  the 6-card layout; the change was reverted.
- **Read-only study of Strata and upstream v0.18:** Strata's fast prefill comes from 6-GPU layer-split +
  ~98% hot-expert VRAM hits + busy-expert FP16 tensor-core GEMMs + CPU only for ~1% tail; its old
  CPU-prompt-offload path only works with that tiny tail. Lapilli v0.18 brings DeepSeek peer-return sums
  and `ds_x_first` (545→719 tok/s prefill on 2×V100 Coder; +8–24% from sums alone), and our patch applies
  to v0.18 except one `q8_gemm.cu` hunk + one new `mx8_dense.cu` compat call. Rebase/benchmark is the next
  concrete step.
- **On this exact AC922 + 6×V100 + DeepSeek-V4.1-Flash-1214 configuration, this is currently the fastest
  published decode we know of**; it is **not** the world's fastest decode overall (Blackwell/H100/B200
  setups reach hundreds of tok/s on this model family). GPURanked submission is a community receipt pending
  review; no GWR certification is claimed.

## 繁體中文摘要

把開源的 Lapilli/Basalt V100 推論引擎移植到 **IBM POWER9（ppc64le）**，在 **IBM Power System AC922＋6 張
Tesla V100-SXM2-16GB（共 96GB VRAM）** 上跑 **DeepSeek-V4.1-Flash-1214（763B 參數，Unsloth UD-IQ1_M）**：

- `basalt-bench`：conv **55.5**、struct **82.8**、prose **53.0** tok/s，token 加權 **~73 tok/s**；
  prefill 4096 **571 tok/s**、16384 **757 tok/s**
- GPURanked natural-v1：c=1 decode **52.92 tok/s**、prefill 8K **867** / 32K **1,093 tok/s**、
  品質 **L1_PROD 20/20**（[PR #2](https://github.com/GPURanked/recipes/pull/2)）
- 關鍵工作：ppc64le／CUDA 12.4 建置、POWER9 VSX 多 token IQ kernel、6 卡 peer 模式、
  **NUMA 綁定是本機最大加速關鍵（約 1.5–2×）**、Q8_0 vision projector 解碼修正、完整 benchmark 與可套用 patch
- 注意：GPURanked 與 `basalt-bench` 是不同 workload，不可混用；prefill 長 prompt 會因 DeepSeek prompt-skip
  而更高。這不是「全世界最快 decode」，是「AC922＋6×V100＋這個模型量級」目前已知最快的公開實測。

**如果這份報告幫到你，請幫這個 repo 按一顆 ⭐，謝謝！**

## Share / feedback

- Found a bug or know a faster configuration on this hardware? Open an issue or PR — raw JSON and patches
  are welcome.
- Upstream projects: [chris83-dev/lapilli-v100](https://github.com/chris83-dev/lapilli-v100) ·
  [jesdga95/basalt](https://github.com/jesdga95/basalt) · [Niko1221/Strata](https://github.com/Niko1221/Strata)
- GPURanked recipe: [GPURanked/recipes PR #2](https://github.com/GPURanked/recipes/pull/2)

## License and credits

MIT (see [LICENSE](LICENSE)). This is an unofficial community port; no support is promised.
All upstream work and data are credited in [`REPORT.md#credits-and-references`](REPORT.md#credits-and-references).
