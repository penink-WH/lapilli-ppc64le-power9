# 在 IBM POWER9 + 6×V100-16GB（AC922）上跑 763B MoE 大模型 — Lapilli/Basalt ppc64le 移植

[English README](README.md) · [技術報告](REPORT.md) · [Patch](patches/lapilli-ppc64le.patch) · [原始 benchmark](benchmarks/) · [GPURanked PR #2](https://github.com/GPURanked/recipes/pull/2)

> **一句話：** 把 Lapilli/Basalt V100 推論引擎移植到 **IBM POWER9（ppc64le）**，在 **IBM Power System AC922 ＋ 6 張 Tesla V100-SXM2-16GB（96GB GPU 記憶體）** 上跑 **DeepSeek-V4.1-Flash-1214（763B 參數，Unsloth UD-IQ1_M）**。沒有 Blackwell、沒有 H100、沒有雲端。
>
> 6 卡 peer 模式＋正確 NUMA 綁定下：**conv 55.5 / struct 82.8 / prose 53.0 tok/s**（token 加權 **~73 tok/s**），prefill 4096 **571 tok/s**、16384 **757 tok/s**。GPURanked 固定 natural-v1：**c=1 52.92 tok/s**、prefill 8K **867** / 32K **1,093 tok/s**、品質 **L1_PROD 20/20**。

📌 **如果這份報告或 patch 幫到你，請幫這個 repo 按一顆 ⭐！** 這會讓更多玩 POWER9/V100 與本地大模型的人看到。

## 硬體與模型

- **機器：** IBM Power System AC922，2× POWER9 22-core SMT4（44 核 / 176 執行緒），126GB 主機 DRAM（含 GPU NUMA 節點在系統中顯示為 213GiB），6× Tesla V100-SXM2-16GB（96GB 總 VRAM），AlmaLinux 8.10 ppc64le，CUDA 12.4.131（ppc64le 最後一個 CUDA），driver 550.54.15，GCC 13.3.1
- **模型：** [`DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)（763.2B 總參數、40 層、384 routed experts + 1 shared、top-6）用 [Unsloth `UD-IQ1_M`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) 轉成 241.7GiB `.basalt` pack，加 Q8_0 DSpark drafter 與 Q8_0 vision projector

## 成績

| 測試 | 成績 |
|---|---:|
| `basalt-bench` conv / struct / prose（NUMA 綁定） | 55.5 / 82.8 / 53.0 tok/s（token 加權 ~73） |
| `basalt-bench` prefill 4096 / 16384 | 571 / 757 tok/s |
| GPURanked natural-v1 c=1 decode | **52.92 tok/s** |
| GPURanked prefill 8K / 32K | **867.24 / 1,093.08 tok/s** |
| GPURanked 品質閘門 | **L1_PROD 20/20** |
| **v0.18 + 單路調優 c=1**（lossy routing，見下） | **69.81 tok/s**（reps 69.81 / 64.22 / 70.10，品質 20/20） |

> 注意：`basalt-bench` 與 GPURanked natural-v1 是不同 workload，不可混在一起講。GPURanked 8K/32K prefill 較高的一部分原因是 DeepSeek 預設 prompt-skip：距結尾 2,668 token 以外的 rows 只跑到第 20 層（數學等價，rounding 不同），prompt 越長跳過比例越高。

## v0.18 移植與單路調優（2026-12-29）

Lapilli **v0.18.0-v100.1**（Basalt 0.11.0）已套上 ppc64le port 並在 AC922 編譯成功（`patches/lapilli-v018-ppc64le.patch`，vision Q8_0 修正沿用）。單路 `gpuranked-bench`（`--reasoning-effort low`、6 卡 peer、`numactl --interleave=0,8 --cpunodebind=0,8`）：

| 設定（都在 v0.18 上） | c=1 中位數 tok/s（3 reps） | c=4 / c=8 | prefill 8K / 32K | 品質閘門 |
|---|---:|---:|---:|---|
| exact，`--max-running 1` | 56.32（55.62 / 56.32 / 58.94） | 32.74 / 34.00 | 857.5 / 1075.3 | 19/20 L1_PROD |
| + `--route-prior 0.1` | 62.68（59.78 / 62.81 / 62.68） | 34.24 / 35.43 | 860.0 / 1072.5 | 20/20 L1_PROD |
| + `--route-tail-skip 3` | 63.95（63.55 / 66.84 / 63.95） | 34.82 / 36.57 | 860.6 / 1075.9 | 20/20 L1_PROD |
| **+ `--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1`** | **69.81（69.81 / 64.22 / 70.10）** | **36.23 / 37.67** | **882.4 / 1103.0** | **20/20 L1_PROD** |

- 啟動旗標：`--max-running 1 --route-prior 0.1 --route-tail-skip 3 --peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1 --no-update-check`（`--peer-reserve-mib 128` 讓每層 GPU 專家 185→192；`--kv fp16` KV cache 0.80 GiB；`--exp dspark_moe_grouped=1` drafter 專家分組；peak VRAM 88,111 MiB、平均功耗 576.5 W）
- **Lossy 揭露：** `--route-prior 0.1` 與 `--route-tail-skip 3` 會改變 expert routing；官方 DeepSeek 1214 數據：route-prior 0.1 KLD 0.2800→0.2847、top-1 83.77→83.68%；tail-skip 3 KLD 0.2799→0.2865（幅度小但真實存在）。20 題 GPURanked gate 20/20；exact 單路在 v0.18 是 56.32 tok/s（v0.17 receipt 52.92）。
- **無效實驗（留檔 [experiments/](experiments/README.md)）：** `cudaHostAlloc` RAM tier（無效）；`BASALT_PEER_NO_P2P=0` NVLink2 P2P（30/30 pairs probe 通過、AC922 上 P2P 正常，但 decode 走 mapped host staging，c1 無收益）；per-island NUMA mbind（40 層 bind 成功 19+21，但 c1 63.95→65.26 變慢，因 CPU pool 跨 node）；`--draft-experts 64`（KV pool 0 bytes 起不來）。

## 做了什麼

1. **ppc64le 建置**：`cmake/ppc64.cmake`、CUDA 12.4 相容檢查、`cudaGetDriverEntryPointByVersion` 相容包裝
2. **POWER9 VSX CPU kernel**：`ggml_cpu_dots_ppc.cpp`、`ppc_mt.cpp`/`ppc_mt.hpp`，補齊 IQ/K-quant/MXFP4/NVFP4/MXFP8 與多 token IQ row kernel（IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S），64 rows×8 tokens 加速 2.11×/3.52×/13.48×/2.45×/2.36×
3. **6 卡 peer 模式**：`kMaxSecondCards = 5`（主卡＋5 peers），131.9GiB 權重＋63.5GiB RAM expert tier
4. **NUMA 綁定**：`numactl --interleave=0,8 --cpunodebind=0,8`，實測比未綁定快 **1.5–2×**
5. **Vision 修正**：scalar ppc vision GEMM；`src/vision/mmproj.cpp` 新增 Q8_0→BF16 解碼，Q8_0 projector 可正常讀圖（實測 HTTP 200 回答 `Red`）
6. **完整重現資料**：patch、原始 JSON benchmark、部署筆記、技術報告；v0.18 port patch 與負面實驗在 `patches/`、`experiments/`

## 重現

```sh
git clone https://github.com/chris83-dev/lapilli-v100 lapilli
cd lapilli && git checkout 1c40dc3
git apply /path/to/patches/lapilli-ppc64le.patch
# build 與 serve 指令見 README.md
```

NUMA 綁定是關鍵：

```sh
numactl --interleave=0,8 --cpunodebind=0,8 \
  /home/basalt-env/env/bin/python -m serve.server \
  --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt \
  --gpu 0,1,2,3,4,5 --gpu-mode peer --max-context 262144 \
  --vision dynamic --reasoning-effort low --reasoning-budget-tokens 8192 \
  --host 0.0.0.0 --port 47832
```

## 誠實說明

- 這是 **社群 fork**，不是 upstream；upstream 沒有 POWER9 機器可測。
- **這不是全世界最快 decode**：Blackwell/H100/B200 等同系列模型可到數百 tok/s；我們是「**這台 AC922＋6×V100＋DeepSeek-V4.1-Flash-1214 這個特定配置**」目前已知最快的公開實測。
- **全量 CPU prompt offload 已測試並否決**：把 198/layer RAM-tier experts 全丟給 44 核 POWER9，prefill 4096 只有 56 tok/s（GPU staging 是 571），已還原。
- **Strata 的 1000–2448 tok/s prefill** 是舊引擎＋不同 pack 的數字，不可拿來跟 Lapilli 這支比；它有 6 卡 layer-split＋98% VRAM expert hit＋busy-expert FP16 GEMM。上游 Lapilli v0.18 新增 peer-return sums 與 `ds_x_first`，我們已做過唯讀可行性分析，下一步可移植並重測。
- GPURanked 目前是 `community_receipt` 待維護者 review，不是 GWR 認證。

## 授權與致謝

MIT（見 [LICENSE](LICENSE)）。所有上游與資料來源致謝見 [`REPORT.md`](REPORT.md#credits-and-references)。
