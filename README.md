# Lapilli on IBM POWER9 (ppc64le) — 6×V100-16GB AC922 port

This repository contains a community port of [Lapilli v100](https://github.com/chris83-dev/lapilli-v100)
(Basalt 0.10.0 for V100) to **ppc64le / IBM POWER9**, plus the benchmark evidence, a technical report,
a ready-to-apply patch, and deployment notes for running **DeepSeek-V4.1-Flash-1214** (`Unsloth UD-IQ1_M`)
on an IBM Power System AC922 with six Tesla V100-SXM2-16GB cards.

- **Report:** [REPORT.md](REPORT.md)
- **Patch:** [patches/lapilli-ppc64le.patch](patches/lapilli-ppc64le.patch) (against `1c40dc3`, v0.17)
- **Raw benchmark files:** [benchmarks/](benchmarks/)
- **Deployment example:** [deploy/](deploy/)
- **Credits / references:** [REPORT.md#credits-and-references](REPORT.md#credits-and-references)

## Headline results

Hardware: IBM AC922, 2×POWER9 22-core (SMT4, 44 cores / 176 threads), 6×Tesla V100-SXM2-16GB,
213 GiB RAM, AlmaLinux 8.10 ppc64le, CUDA 12.4.131, GCC 13.3.1.
Model: `DeepSeek-V4.1-Flash-1214-UD-IQ1_M` (Unsloth) + Q8_0 DSpark + Q8_0 mmproj, converted to a
241.7 GiB `.basalt` pack.

`basalt-bench`, 6×V100 `--gpu-mode peer`, `-t conv,struct,prose -p 4096 --seed 1`:

| Configuration | conv (tok/s) | struct (tok/s) | prose (tok/s) | token-weighted | prefill 4096 (tok/s) |
|---|---:|---:|---:|---:|---:|
| No NUMA binding (default) | 40.1 | 56.0 | 26.3 | ~48 | 267 |
| `numactl --interleave=0,8 --cpunodebind=0,8` | **55.5** | **82.8** | **53.0** | **~73** | **571** |
| prefill 16384 (same run) | — | — | — | — | **757** |

**Prefill note:** the previous Strata engine on this machine measured ~1,338 tok/s prefill (11k prompt) and ~2,448 tok/s (44k prompt) on an earlier GSQ pack; those are Strata numbers, not Lapilli's. This Lapilli port measures 571 tok/s at 4096 tokens and 757 tok/s at 16384 tokens — a known prefill regression, explained in [REPORT.md](REPORT.md#1-executive-summary). The next optimization is to port Strata's CPU prompt-expert offload to Lapilli (its long-chunk path currently stages RAM experts to GPUs over PCIe).

The largest single gain was **NUMA placement**: the AC922 exposes 8 NUMA nodes (CPU nodes 0 and 8, plus six
memory-only nodes 250–255 at distance 80). Interleaving allocations across the two CPU nodes and binding
compute to them gave roughly **1.5–2×** across decode/prefill.

## What is in the patch

1. ppc64le build support: `cmake/ppc64.cmake`, `BASALT_PPC64`, CUDA 12.4 on ppc64le, `platform.cmake` Threads.
2. `include/basalt/platform/compiler.hpp`: `kPpc64`, POWER9 primitives (`lwsync`, yield hint, fp16 rounding).
3. `src/kernels/cpu/ggml/ggml_cpu_dots_ppc.cpp`: scalar/VSX ggml trait table for IQ/K-quant/MXFP4/NVFP4/MXFP8
   and scalar MXFP8 `prep`/`rows`; `ggml_cpu_dispatch.cpp` ppc branch.
4. `src/kernels/cpu/ppc_mt.cpp` + `ppc_mt.hpp`: POWER9 VSX **multi-token** IQ row kernels for
   `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` (Q8_K activations), hooked into `native_expert.cpp`
   for gate/up and down rows. The first three are ported from Strata's `ppc_dot_mt_table`; the last two
   are adapted from its generic VSX single-token dots.
   CPU unit test at 64 rows × 8 tokens: **2.11× / 3.52× / 13.48× / 2.45× / 2.36×** vs 8 single-token calls
   (bitwise equal except IQ1_M at 1.65e-5 max relative difference due to float accumulation order).
5. Vision scalar fallback (`src/vision/gemm_cpu_ppc.cpp`), CUDA 12.4 compatibility header
   (`include/basalt/core/cuda_compat.hpp`), ppc CPU name parsing, converter support for a standalone
   Engram GGUF shard, and `kMaxSecondCards = 5` in `deepseek41/model.hpp` to allow 6 cards
   (main + 5 peers).

## Apply and build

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

Python 3.12 environment for the server (ppc64le has no uv wheels; micromamba works):

```sh
curl -Ls https://micro.mamba.pm/api/micromamba/linux-ppc64le/latest | tar -xj -C /opt/micromamba bin/micromamba
/opt/micromamba/bin/micromamba create -y -p /home/basalt-env/env -c conda-forge \
  python=3.12 numpy pillow jinja2 psutil pypdf pyyaml regex tqdm markupsafe
```

Serve (note the NUMA binding):

```sh
numactl --interleave=0,8 --cpunodebind=0,8 \
  /home/basalt-env/env/bin/python -m serve.server \
  --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt \
  --gpu 0,1,2,3,4,5 --gpu-mode peer --max-context 262144 \
  --vision dynamic --reasoning-effort high --reasoning-budget-tokens 8192 \
  --host 0.0.0.0 --port 47832
```

## License and credits

MIT (see [LICENSE](LICENSE)). This is an unofficial community port; no support is promised.
All upstream work and data referenced here are credited in the report.
