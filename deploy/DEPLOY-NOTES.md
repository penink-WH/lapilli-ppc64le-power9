# Deployment notes (AC922, ppc64le)

- Model: `DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt` (241.7 GiB):
  Unsloth UD-IQ1_M experts + Engram + Q8_0 DSpark + Q8_0 vision projector.
- Python 3.12 env: micromamba (`conda-forge`), packages: `python=3.12 numpy pillow jinja2 psutil pypdf pyyaml regex tqdm markupsafe`.
- Service: `deepseek1214.service` runs `serve.server` with `--gpu 0,1,2,3,4,5 --gpu-mode peer --max-context 262144`,
  wrapped in `numactl --interleave=0,8 --cpunodebind=0,8`.
- Load time: ~269 s for 131.9 GiB; human-readable `/health` returns `loaded: true`, `max_context: 262144`.
- Benchmark (6×V100 peer, `basalt-bench -t conv,struct,prose -p 4096 --seed 1`):
  default 40.1/56.0/26.3 tok/s; NUMA-bound 55.5/82.8/53.0 tok/s (~73 token-weighted), prefill 4096 571 tok/s,
  prefill 16384 757 tok/s.

## Rollback to Strata

The previous Strata systemd unit and config were backed up:

```sh
cp -a /etc/systemd/system/deepseek1214.service.strata.bak.<date> /etc/systemd/system/deepseek1214.service
systemctl daemon-reload
systemctl restart deepseek1214   # ~400 s model load
```

The Strata config points at the Unsloth UD-IQ1_M GGUF shards (1–4 + Engram shard 5) and the Q8_0 DSpark.
The original GSQ-RCO shards were removed after converting the first pack; restore them from the source
repository if a full rollback to that quant is needed.

## Notes

- DSH mobile/desktop clients use `http://127.0.0.1:8111/v1` (tunnel to port 47832); model alias kept as
  `deepseek-v4.1-flash-1214-abl` for compatibility.
- The service prints `vision=gpu0` after resolving `--vision dynamic`; images and OpenAI/Anthropic routes are enabled.
- Docker/uv is not available for ppc64le; avoid `uv sync` and use the conda environment above.
