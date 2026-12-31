# Porting Lapilli/Basalt to ppc64le (POWER9) and running DeepSeek-V4.1-Flash-1214 on 6×V100-16GB

**Date:** 2026-12-27
**Base:** [chris83-dev/lapilli-v100](https://github.com/chris83-dev/lapilli-v100) at `1c40dc3` (v0.17, based on Basalt 0.10.0)
**Target:** IBM Power System AC922, ppc64le, 2×POWER9 22-core SMT4 (44 cores / 176 threads), 6×Tesla V100-SXM2-16GB, 213 GiB RAM, AlmaLinux 8.10, CUDA 12.4.131, GCC 13.3.1, CMake 3.26.5.
**Model:** Unsloth `DeepSeek-V4.1-Flash-1214-UD-IQ1_M` (5 GGUF shards) + Q8_0 DSpark drafter + Q8_0 vision projector → 241.7 GiB `.basalt` pack (14 sections; 132.2 GB routed experts, 110.6 GB Engram).

## 1. Executive summary

The upstream Lapilli fork is x86-64/Arm64-only and requires CUDA 12.6–12.9. The AC922's ppc64le CUDA toolkit ends at 12.4. This work adds a third CPU architecture (ppc64le/POWER9), adapts the build to CUDA 12.4, and implements the missing CPU kernels needed for native DeepSeek-V4.1 experts.

After the port, 6×V100 peer mode loads the 131.9 GiB model weights in ~270 s. With the
`Unsloth UD-IQ1_M` pack and `basalt-bench -t conv,struct,prose -p 4096 --seed 1`:

- default NUMA: conv **40.1**, struct **56.0**, prose **26.3** tok/s (~48 token-weighted), prefill 4096 **267** tok/s;
- with `numactl --interleave=0,8 --cpunodebind=0,8`: conv **55.5**, struct **82.8**, prose **53.0** tok/s,
  token-weighted **~73 tok/s**, prefill 4096 **571** tok/s, prefill 16384 **757** tok/s.

**Comparison note (previous Strata engine):** before this migration, the same AC922 ran the Strata engine on an earlier GSQ-RCO IQ1_M GGUF and was measured at ~1,338 tok/s prefill on an 11k-token prompt and ~2,448 tok/s on a 44k-token prompt (and ~200 tok/s on a 96k DSH prompt limited by random Engram SSD reads). Those are **Strata** numbers on a different engine and model pack, not Lapilli's. With Lapilli the measured prefill above is 571 tok/s at 4096 tokens and 757 tok/s at 16384 tokens.

**Prefill follow-up (2026-12-28):** a full CPU prompt-expert offload was tested and **rejected**: forcing the RAM-tier experts onto the 44 POWER9 cores dropped prefill 4096 to 56 tok/s (vs 571 with V100 staging), because ~half the experts are RAM-tier in the six-card layout; the experiment was reverted. A read-only study of Strata found its 1,000–2,000+ tok/s comes from 6-GPU layer-split + ~98% hot-expert VRAM hits + busy-expert FP16 tensor-core GEMMs + CPU only for a ~1% tail, not from full CPU offload. Upstream Lapilli v0.18 adds DeepSeek peer-return sums (`ds_peer_sums`) and `ds_x_first` (545→719 tok/s prefill on 2×V100 Coder; +8–24% from sums alone); our ppc64le patch applies to v0.18 with one `q8_gemm.cu` hunk and one `mx8_dense.cu` compat call to adapt. Rebase and benchmark on the 6-card AC922 is the next concrete step (see Section 8).

The largest win was not a kernel change but **NUMA placement** on AC922. The machine exposes 8 NUMA nodes: CPU nodes 0 and 8, and six memory-only nodes 250–255. Node distances are 10 local, 40 between the two CPU nodes, and 80 to the memory-only nodes. Without binding, the 66 GB pinned RAM expert tier and 66 GB of memory traffic were exposed to remote/memory-node latency; `numactl --interleave=0,8 --cpunodebind=0,8` gave ~1.5–2× across decode and prefill.

The Lapilli server (`serve.server`, Python 3.12 via micromamba) was also brought up on the pack and verified for `/health`, `/v1/models`, non-streaming and streaming OpenAI chat, and OpenAI `tool_calls`. It replaced the previous Strata GGUF service on port 47832 with the same alias.

## 2. Port implementation

All changes are in `patches/lapilli-ppc64le.patch` (25 tracked files modified, 6 new files).

### 2.1 Build and platform

- `cmake/requirements.cmake`: detect ppc64le via `uname -m` before `project()` and accept CUDA 12.4–12.9 on ppc; `_basalt_cuda_min` = 12.4.
- `cmake/target_arch.cmake`: `BASALT_PPC64`, include `cmake/ppc64.cmake`, global `-mcpu=power9 -ffp-contract=off` for C/CXX and `-Xcompiler=-ffp-contract=off` for CUDA.
- `cmake/ppc64.cmake`: drop x86 AVX kernels/objects from `kernels_cpu`, build `ggml_dots_ppc` object, add `ppc_mt.cpp` and `x86_absent.cpp`, disable x86-only tests.
- `cmake/platform.cmake`: link `Threads::Threads` (AlmaLinux 8 glibc 2.28 needs `-lpthread` for `std::thread` in `platform`).
- `include/basalt/platform/compiler.hpp`: `BASALT_ARCH_PPC64`, `kPpc64`; ppc primitives (`lwsync` fences, `or 27,27,27` yield hint, `__builtin_prefetch`, software fp16 round-to-nearest-even).
- `src/platform/cpu.cpp`: read `/proc/cpuinfo` `cpu : POWER9 ...` as CPU name.
- `include/basalt/core/cuda_compat.hpp` (new): `basalt_cudaGetDriverEntryPointByVersion()` maps to `cudaGetDriverEntryPointByVersion` on CUDA ≥12.5 and to `cudaGetDriverEntryPoint` on 12.4; applied to the nine CUDA translation units that query tensor-map/driver entry points.
- `src/vision/gemm_cpu_ppc.cpp` (new) and `tools/vision/CMakeLists.txt`: scalar fp32 vision GEMM on ppc (replaces AVX2/AVX-512 files); scalar preprocess path already exists.

### 2.2 CPU ggml traits for native experts

On x86/Arm64 the native expert path uses the AVX2/AVX-512/NEON builds of ggml's row dots. ppc needed a full table:

- `src/kernels/cpu/ggml/ggml_cpu_dots_ppc.cpp` (new): scalar / POWER9 VSX dots for all ggml formats Basalt reads (Q2_0, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K–Q6_K, Q8_K, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, IQ1_S/M), MXFP4/NVFP4 references from `ggml_quants.c`, and scalar MXFP8 row/prep/rows with the 144-float prepared layout. The IQ/K-quant rows were adapted from Strata's generic dot implementations; the trait table is runtime-initialized (GCC C++ rejected the C designated initializer form).
- `ggml_cpu_dispatch.cpp` / `ggml.h`: ppc branch for `ggml_get_type_traits_cpu`, MXFP8 prep/rows.
- `expert_layout.cpp` / `native_expert.cpp`: activation quantization through `traits(act_type)->from_float`; ppc CPU name/flag.

### 2.3 POWER9 VSX multi-token expert kernels

`src/kernels/cpu/ppc_mt.cpp` + `include/basalt/kernels/cpu/ppc_mt.hpp` (new) implement row × T-token kernels for Q8_K activations:

- IQ1_S, IQ1_M, IQ2_XXS: ported from Strata's `ppc_dot_mt_table()` (`dot_generic.cpp`).
- IQ2_XS, IQ2_S: new multi-token variants of the generic VSX single-token dots (grids/signs decoded once per block, token loop inside).

Hooked in `native_expert.cpp`: `ppc_try_gu_rows()` computes gate and up row blocks for up to 8 tokens per chunk and applies the model's SwiGLU; `native_down_rows()` calls the row kernel directly on Q8_K activations. Falls back to the ggml table for unsupported types/tails.

CPU microbenchmark (64 rows, width 4096, nt=8, vs 8 sequential single-token trait calls):

| Type | speedup | max relative diff |
|---|---:|---:|
| IQ1_S | 2.11× | 0 |
| IQ1_M | 3.52× | 1.65e-5 (float accumulation order) |
| IQ2_XXS | 13.48× | 0 |
| IQ2_XS | 2.45× | 0 |
| IQ2_S | 2.36× | 0 |

On the GSQ-RCO pack, adding these kernels improved decode conv 50.2→56.5 and struct 73.8→90.4 tok/s; on the Unsloth UD pack, the 6-token structured verify window dropped from 109 ms to 76 ms under the later NUMA-fixed setup.

### 2.4 Converter and 6-card peer mode

- `tools/convert/convert.py`: add `--engram FILE` for a standalone Engram GGUF when main shards do not carry `per_layer_token_embd.weight` (ISTA-DASLab layout: five main shards with `split.count=5` plus a sixth Engram file with `split.count=6`).
- `tools/convert/model_sections.py`: validate the declared split shards and allow trailing sidecar files.
- `src/models/deepseek41/model.hpp`: `kMaxSecondCards = 4 → 5` to allow main + five peer cards (six V100s). This is a deliberate local change; upstream may prefer a flag.

## 3. Benchmarks

Method: `basalt-bench --model <pack> --gpu all --gpu-mode peer -t conv,struct,prose -p <depth> --seed 1 -o json` after stopping the production service. Model loaded into 6×16 GB V100s (`peer` mode) with all experts in VRAM/RAM (no file tier): UD pack tiers `main/10/3283MiB, peer/184/60418MiB, ram/200/65671MiB` (10 main copies; 184 peer experts/layer; 200 RAM experts/layer, CPU-computed).

### 3.1 GSQ-RCO-IQ1_M pack (initial validation, before switching model)

| Variant | conv | struct | prose | prefill 4096 |
|---|---:|---:|---:|---:|
| Before ppc_mt | 50.2 | 73.8 | 38.7 | 300 |
| After ppc_mt | 56.5 | 90.4 | 37.1 | 290 |

(Load 114.8 GiB in 234–235 s; 240 s ready.)

### 3.2 Unsloth UD-IQ1_M pack (final model)

| Variant | conv | struct | prose | prefill 4096 | Notes |
|---|---:|---:|---:|---:|---|
| default | 40.1 | 56.0 | 26.3 | 267 | load 131.9 GiB in 269 s, prefill 16384 = 757 tok/s |
| `--pool-workers 88` | 37.6 | 55.1 | 30.1 | 326 | SMT oversubscription hurt decode |
| `--pool-workers 176` | 32.2 | 46.6 | 29.6 | 334 | worse |
| `--pool-workers 88 --spec 3` | 35.4 | 42.6 | 29.3 | 310 | cap 3 cuts structured window (6→3) |
| **`numactl --interleave=0,8 --cpunodebind=0,8`** | **55.5** | **82.8** | **53.0** | **571** | ~73 tok/s token-weighted |

Raw JSONs are in `benchmarks/` (`lapilli-bench1/2` = GSQ; `lapilli-ud-bench1` = UD default; `ud-pw88`, `ud-pw176`, `ud-pw88spec3`, `ud-numa`).

### 3.3 NUMA explanation

`numactl --hardware` on the AC922:

- node 0: CPUs 0–87 (socket 0, 22 cores × SMT4), 61,272 MB
- node 8: CPUs 88–175 (socket 1), 65,311 MB
- nodes 250–255: memory only, 15,360 MB each, distance 80 to both CPU nodes
- distance 0↔8 = 40; local = 10

Without binding, a 66 GB pinned RAM expert tier is vulnerable to first-touch/scheduling asymmetry and memory-node placement. Interleaving across nodes 0 and 8 and binding threads to CPU nodes 0,8 removed those long-distance accesses and improved all phases: decode ~1.5–2×, prefill ~2×. For a production service the same `numactl` wrapper is in the systemd unit.

## 4. Service deployment and verification

- Python 3.12.16 environment created with micromamba/conda-forge (ppc64le has no uv release): numpy 2.5.5, pillow 13.0.0, jinja2 3.1.6, psutil, pypdf, pyyaml, regex, tqdm, markupsafe.
- Server command: `numactl --interleave=0,8 --cpunodebind=0,8 /home/basalt-env/env/bin/python -m serve.server --model ... --alias deepseek-v4.1-flash-1214-abl --gpu 0,1,2,3,4,5 --gpu-mode peer --max-context 262144 --vision dynamic --reasoning-effort low --reasoning-budget-tokens 8192 --temperature 0.5 ...` (the initial validation used `high`; see Section 8 for the `low` benchmark comparison).
- Verified: `/health` loaded=true, `/v1/models` lists alias, non-streaming chat, SSE streaming chat with `reasoning_content`, and OpenAI `tools`/`tool_calls` (model emitted a valid `calc` call for `123*456`).
- Load: 131.9 GiB in ~269 s; VRAM `cuda0=8.8GiB, cuda1–5≈11.6–12.6GiB, ram=63.5GiB`; KV `0.0/0.2GiB cuda0 elastic ceiling=262144`.
- Rollback to the previous Strata service is retained in the deployment notes.

## 5. Limitations and caveats

- Only the `deepseek41` model and `BASALT_MODELS=deepseek41` were compiled and exercised. Other model families and `BUILD_TESTING=ON` have not been validated on ppc64le.
- `kMaxSecondCards = 5` is specific to a six-GPU machine and changes upstream behaviour; consider a flag or conditional before upstreaming.
- `tools/convert` changes are compatibility workarounds for the ISTA-DASLab shard layout (standalone Engram file); the normal Unsloth five-shard conversion works with the upstream path.
- Benchmark variability: prose/conv decode throughput depends on draft acceptance and routing; short cold requests run below the benchmark average. The table is a single-seed (`--seed 1`) benchmark, not a guarantee of 60+ tok/s for every request.
- The Unsloth UD-IQ1_M pack uses larger expert blobs (132 GiB) than GSQ-RCO-IQ1_M (107 GiB), so fewer experts fit in the 96 GB VRAM; CPU/RAM bandwidth is the decode limiter.
- CPU overclocking on POWER9 is limited by firmware/OPAL (2.3–3.8 GHz range; default performance governor hangs around 3.45 GHz); no voltage/multiplier overclock is available.
- `ppc_mt` IQ1_M differs from the scalar/VSX single-token dot by up to 1.65e-5 relative due to floating-point accumulation order; other kernels matched bitwise in the CPU test.

## 6. Reproduction steps

See [README.md](README.md) for build, micromamba environment and serve commands. The key operational requirement on AC922 is the `numactl` wrapper; without it the same binary is ~1.5–2× slower.

## 7. Credits and references

This port would not exist without the following projects and authors. All links and names below are from the upstream projects and the work directly referenced here.

### Direct upstream code / kernels

- **Lapilli v100** — [chris83-dev/lapilli-v100](https://github.com/chris83-dev/lapilli-v100), commit `1c40dc3` (v0.17), MIT. Author: **chris83-dev**. README credits name contributors **Andrew Leech** (PRs #4, #6, #8, #9, #10, #11, #15, #29, #30), **Paul Philippov** (PR #5), **b89703001** (PR #17), **Igorxp5** (AVX1 path), and issue #14. The repository is a port of Basalt to Volta.
- **Basalt** — [jesdga95/basalt](https://github.com/jesdga95/basalt) by **Jesús Gulfo** (`jesdga95`), MIT: the engine, model families, expert map, and earlier fixes referenced in Lapilli's credits (`a8c99e072`; upstream fix by **TrigrD3**, `149d900ed`; commits up to `aaec0942`; releases 0.7.0–0.7.3 and 0.8.0–0.10.0 with their contributors).
- **Strata** — [Niko1221/Strata](https://github.com/Niko1221/Strata) by **Niko1221** and the Strata contributors, MIT: Basalt's origin and the POWER9 VSX `dot_mt` kernels (`ppc_dot_mt_table`, `dot_generic.cpp`) that were ported here for IQ1_S, IQ1_M and IQ2_XXS (the IQ2_XS/IQ2_S multi-token variants extend the same structure from its generic VSX dots).
- **llama.cpp / ggml** — [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT: quantization block layouts, tables, `ggml-quants.c` reference quantizers/dequantizers, and the formats used by the Lapilli and Basalt trees; the extracted ggml sources in this repository are from commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` and credit "The ggml authors".

### Models and data

- **DeepSeek-V4.1-Flash-1214** — DeepSeek (`deepseek-ai/DeepSeek-V4.1-Flash-1214`), MIT; model architecture and weights.
- **Unsloth** — [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF): `UD-IQ1_M` GGUF shards and `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
- **ISTA-DASLab** — [ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF): earlier GSQ-RCO `IQ1_M` GGUF shards, Engram IQ4_NL, DSpark MXFP4 and the projector GGUFs used for the initial port validation.
- **Quantization benchmark references** used when comparing the two model packs: Unsloth's published 1214 quantization table (UD-IQ1_M / GSQ-RCO IQ1_M), and Basalt/Lapilli's `docs/precision/deepseek41.md` KLD/top-1 tables.

### Other upstream acknowledgements listed by Lapilli

The Lapilli README also credits **ninfer-v100-fast** (ddominet, after geoffwatts' ninfer-v100 and Neroued's ninfer), **NInfer** (ashalliants, after Neroued), **speech.cpp** (nyosegawa), **Pocket TTS** (Kyutai), **Cohere Labs** (Cohere Transcribe 2.0), **Qwen team** (Qwen3-TTS), **Silero VAD** (snakers4), **Smart Turn** (Pipecat), **3D-Speaker** (CAM++), **PolyAI / Google / Vineel Pratap / Rostislav Kolobov / Karol J. Piczak** for datasets, **z-lab**, **incoai**, **leejet**, **QuantStack**, **city96**, **mradermacher**, **lightx2v** and **jesdga** for packs/GGUF files, and the model authors (Qwen, Google, DeepSeek, Tencent, Thinking Machines Lab, RadixArk, badtheorylabs, Wan-AI, Lightricks). See [Lapilli's Credits section](https://github.com/chris83-dev/lapilli-v100#credits-and-license) for the full wording and commit references.

### Prior AC922 / Qwen3.8-Flash-Next ecosystem acknowledgements

The earlier AC922 (POWER9 + V100) deployment work that preceded this port also relied on these public projects/authors; they are credited here as part of the AC922 ecosystem:

- **llama.cpp-v100 fork** — [1115714829/llama.cpp-v100](https://github.com/1115714829/llama.cpp-v100): earlier V100/AC922 fork work.
- **Project Maya** — [mw00/project-maya](https://github.com/mw00/project-maya) by mw00 / Peasant Smith.
- **orcarouter** — [Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) (uncensored BF16 model release).
- **NeosQ** — [Qwen3.8-Flash-Next-Uncensored-UD-Q4_K_XL](https://huggingface.co/NeosQ/Qwen3.8-Flash-Next-Uncensored-UD-Q4_K_XL) (uncensored quantization).
- **Unsloth** — [unslothai/unsloth](https://github.com/unslothai/unsloth) and [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF): official GGUF/MTP files and earlier AC922 model ecosystem; Daniel Han and Michael Han.
- **htdohk** — [htdohk on Hugging Face](https://huggingface.co/htdohk): shared MTP GGUF source for the earlier Qwen3.8-Flash-Next deployment.
- **Niko1221 / Strata** — see above; both the earlier AC922 Qwen deployment and this Lapilli port use Strata's POWER9 VSX work.

### Tools used for verification

- **DeepSeek Harness** (`dsh`) for real-client compatibility checks (OpenAI-compatible endpoint on port 47832 via local tunnel).
- **basalt-bench** from this repository for all reported numbers; raw JSON included under `benchmarks/`.

## 8. Addendum (2026-12-28): vision fix, GPURanked, v0.18 study

- **Vision Q8_0 fix:** the converted pack embedded an Unsloth Q8_0 projector GGUF (`mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`), while `src/vision/mmproj.cpp` accepted only F32/F16/BF16 and rejected `tensor mm.1.weight has an unsupported type 8` (Q8_0) on image requests. We added Q8_0→BF16 decode at projector open (`Mmproj::open`, owned buffers freed in `release()`) as [`patches/vision-q8-0-bf16.patch`](patches/vision-q8-0-bf16.patch). Verified with an HTTP vision request: `images=1 image_tokens=184` and the model answered `Red` (HTTP 200).
- **GPURanked natural-v1 (community receipt, PR #2):** `gpuranked-bench` measured:
  - `--reasoning-effort high` (initial): c=1 decode **48.25 tok/s**, prefill 8K 851.61 / 32K 1,076.40 tok/s, peak VRAM 86,342 MiB, mean GPU power 549.55 W, **L1_PROD 20/20**.
  - `--reasoning-effort none`: c=1 decode **58.26 tok/s** but quality **16/20 → DQ** (fails `incident`, `audit`, `python-slice`, `sql-filter`), not submitted.
  - `--reasoning-effort low` (submitted): c=1 decode **52.92 tok/s**, c=4 29.89 / c=8 31.06 tok/s (single-slot server queues), prefill 8K **867.24** / 32K **1,093.08 tok/s**, peak VRAM 86,058 MiB, mean GPU power 550.65 W, **L1_PROD 20/20**. Launch command: [GPURanked/recipes PR #2](https://github.com/GPURanked/recipes/pull/2).
  - Note: natural-v1 is a fixed four-domain 256-token cold benchmark; its c=1 number is not comparable to the `basalt-bench` token-weighted ~73 tok/s above. The higher GPURanked 32K prefill partly reflects DeepSeek's default prompt-skip (rows >2,668 from the read end stop at layer 20, ~91% of rows at 32K) and a more repetitive/expert-cache-friendly prompt.
- **Read-only v0.18 study (not implemented):** upstream [chris83-dev/lapilli-v100 v0.18](https://github.com/chris83-dev/lapilli-v100) (Basalt 0.11.0) improves DeepSeek Coder 2×V100 prefill 545→719 tok/s @4K via peer-return sums (one FP16 row per token, ~6× less PCIe traffic; +8% @1K, +13% @4K, +20% @8K, +24% @16K), arena loan (Windows-only; not applicable to Linux AC922 VMM), and `ds_x_first` (+4% @7.6K). Our ppc64le patch applies to v0.18 except one hunk in the rewritten `q8_gemm.cu` and one unguarded `cudaGetDriverEntryPointByVersion` in new `mx8_dense.cu`; other new CUDA API uses are already `CUDART_VERSION`-guarded. The expected AC922 gain is smaller than on 2 cards (peer sums + `ds_x_first`, roughly +15–25% prefill) because v0.18 is still peer-mode (main card runs all dense/attention layers) with no 6-way layer split or busy-expert FP16 GEMM for DeepSeek.
- **Honest scope:** on this specific AC922 + 6×V100-16GB + DeepSeek-V4.1-Flash-1214 setup this is the fastest published decode we know of; it is not the world's fastest decode overall. GPURanked PR #2 is a community receipt pending review; no GWR certification is claimed.

## 9. Addendum (2026-12-29): v0.18 port, single-stream tuning, negative experiments

- **v0.18 port built and deployed**: Lapilli v0.18.0-v100.1 (Basalt 0.11.0) rebased onto the ppc64le port and compiled on AC922 (`patches/lapilli-v018-ppc64le.patch`, GCC 13.3.1, CUDA 12.4.131, sm_70; `bin/basalt`, `basalt-bench`, `basalt-vision`; vision Q8_0 fix carried). Loaded 131.9 GiB in 268 s.
- **GPURanked natural-v1, single stream (`--reasoning-effort low`, `--gpu-mode peer` 6 cards)**:

| Config (on top of v0.18) | c=1 median (reps) | c=4 / c=8 agg | prefill 8K / 32K | Quality gate |
|---|---:|---:|---:|---|
| exact, `--max-running 1` | 56.32 (55.62 / 56.32 / 58.94) | 32.74 / 34.00 | 857.5 / 1075.3 | 19/20 L1_PROD |
| exact + `--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1` | **60.82 (59.04 / 62.08 / 60.82)** | 35.02 / 36.19 | 882.0 / 1104.8 | 19/20 L1_PROD |
| + `--route-prior 0.1` | 62.68 (59.78 / 62.81 / 62.68) | 34.24 / 35.43 | 860.0 / 1072.5 | 20/20 L1_PROD |
| + `--route-tail-skip 3` | 63.95 (63.55 / 66.84 / 63.95) | 34.82 / 36.57 | 860.6 / 1075.9 | 20/20 L1_PROD |
| **+ `--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1`** | **69.81 (69.81 / 64.22 / 70.10)** | **36.23 / 37.67** | **882.4 / 1103.0** | **20/20 L1_PROD** |

  Peak VRAM 88,111 MiB, mean GPU power 576.5 W. Launch flags:
  `--max-running 1 --route-prior 0.1 --route-tail-skip 3 --peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1 --no-update-check`.
  `--peer-reserve-mib 128` raises GPU-resident experts per layer from 185 to 192 (RAM tier 199→192); `--kv fp16` uses a 0.80 GiB unrounded cache; `--exp dspark_moe_grouped=1` groups the DSpark drafter's experts. All three are exact flags (no output change).
- **Exact + non-lossy flags isolated (2026-12-31, chris83-dev v0.19 ablation)**: `--max-running 1 --peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1` without routing changes gives c=1 **60.82 tok/s** (59.04 / 62.08 / 60.82), c=4 35.02 / c=8 36.19, prefill 8K 882.0 / 32K 1104.8, quality gate 19/20 L1_PROD (same `incident` miss: reply `outage_minutes:17` differed from expected). That is +8.0% over exact 56.32 from exact flags alone; the two lossy routing flags add the remaining +14.8% to 69.81. Receipt: `benchmarks/gpuranked-exact-nonlossy-v018-receipt.json`.
- **Lossy disclosure**: `--route-prior 0.1` and `--route-tail-skip 3` change expert routing. Basalt's DeepSeek 1214 reference numbers (`docs/precision/deepseek41.md`): route-prior 0.1 KLD 0.2803→0.2824, top-1 83.84→83.87%; tail-skip 3 KLD 0.2803→0.2865 (+0.0062), top-1 83.84→83.70%; the table has no 0.1+3 combined row. GPURanked quality gate passed 20/20 on every run; exact single-stream is 56.32 tok/s on v0.18 (52.92 on the v0.17 PR #2 receipt). The v0.17 GPURanked PR #2 receipt remains the exact submission.
- **Negative results** (`experiments/README.md`, patches kept):
  - `cudaHostAlloc` instead of pageable+`cudaHostRegister` (`experiments/ram-hostalloc-experiment.patch`): 63.8 GiB pinned through host VMM, pooled 57.5 tok/s vs 56.3–58.9 — no gain.
  - NVLink2 P2P (`BASALT_PEER_NO_P2P=0`): **30/30 ordered pairs enabled** after the integrity probe (P2P is correct on AC922 V100 NVLink2), quality 20/20, c1 65.99 vs 69.81 — no single-stream gain because DeepSeek peer rows use mapped host staging; P2P helps only prefill/feature paths.
  - Per-island NUMA (`experiments/numa-islands-experiment.patch`, `BASALT_NUMA_ISLANDS=1`): `NUMA islands: RAM tier layers bound 40, failed 0 (node0 19, node8 21)`, quality 20/20, but c1 65.26, c4 29.03, c8 31.81 — slower because the global CPU pool crosses nodes; a full fix needs per-socket CPU pools and per-node peer/main staging.
  - `--draft-experts 64` on top of the best config: start fails, `CUDA0 KV pool cannot back the first position (0 bytes available, 35651584 needed)`.
  - `--expert-cache 480` on top of the best config: start refused, `--expert-cache 480: only 10 per layer fit (1.90 GiB free, 0 MiB reserve); use a smaller value or auto` (auto already fills the copy tier to the limit the KV/prompt headroom allows).
  - Lossless bundle `--exp dspark_moe_grouped=1 --suffix-draft 2 --pool-workers 88` on rp010: c1 61.15 vs 62.68 (not kept as a bundle); `--route-tail-skip 5` on rp010: 61.38 vs 62.68.
- **Honest scope**: 69.81 tok/s is the fastest single-stream result we measured on this AC922 + 6×V100-16GB + DeepSeek-V4.1-Flash-1214 with GPURanked natural-v1, and it uses disclosed lossy routing flags; it is not the world's fastest decode overall and is not a GWR-certified record.

## License

MIT, same as Lapilli/Basalt. This report and patch are offered as-is; no support is promised.
