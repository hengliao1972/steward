# 8-Card Ascend NPU Deployment for Universal RSI

This guide documents how to run `steward_rsi` on an 8-card Ascend 910B3 host (8 × 64 GiB HBM = 512 GiB) with any OpenAI-compatible model (local 4B student, local 180B teacher, or remote API) without modifying `steward/dsh/`.

No model weights or datasets are bundled in this repository. Provision checkpoints locally and pass their paths via environment variables or CLI flags.

## Recommended 8-Card Topologies

| Topology | Profile | Card Split | Use Case |
|---|---|---|---|
| **Local 4B + NPU rendering** | `profiles/npu_8card_4b.toml` | Cards 0–1 SAM 3; Cards 2–3 local 4B (`sglang` / `vllm-ascend`); Cards 4–7 benchmark NPU rendering | Closed-loop 4B evaluation & fast iteration |
| **Quantized 180B Teacher + NPU rendering** | `profiles/npu_8card_180b_quant.toml` | Cards 0–3 quantized 180B (`TP=4`, W4A16/W8A8); Card 4 SAM 3; Cards 5–7 benchmark NPU rendering | Single-node 180B RSI rounds & teacher trajectory collection |
| **External API + 6-card NPU rendering** | `profiles/npu_8card_api.toml` | Cards 0–1 SAM 3; Cards 2–7 benchmark NPU rendering | Maximum benchmark throughput with hosted LLM APIs |
| **Full-precision BF16 180B / 4B SFT training** | Dedicated phase | Serving: Cards 0–7 `TP=8` BF16 180B (~360 GiB weights), point `[controller].base_url` from a second host or CPU-render worker.<br>Training: stop serving/rendering and run 8-card SFT on the exported JSONL. | Unquantized 180B serving or teacher-to-student distillation |

## 1. Check NPU Hardware Health First

```sh
python -m steward_rsi --config steward/rsi/profiles/npu_8card_4b.toml check --offline
```

When `[machine].backend = "npu"`, `check` inspects `npu-smi info` and fails fast if any configured card in `[machine].devices` reports `Alarm` or is missing. Exclude unhealthy cards from `devices` before starting a batch.

## 2. Start Local OpenAI-Compatible Model Servers

### 4B model (1 card)

```sh
ASCEND_RT_VISIBLE_DEVICES=2 python3 -m sglang.launch_server \
  --model-path /path/to/4b-checkpoint \
  --served-model-name local-4b \
  --host 127.0.0.1 --port 8396 \
  --device npu --attention-backend ascend --mm-attention-backend ascend_attn \
  --context-length 32768
```

### Quantized 180B model (4 cards, TP=4)

```sh
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -m sglang.launch_server \
  --model-path /path/to/180b-quant-checkpoint \
  --served-model-name local-180b \
  --tp 4 --host 127.0.0.1 --port 8398 \
  --device npu --attention-backend ascend --mm-attention-backend ascend_attn \
  --context-length 32768
```

## 3. Connect Without Modifying `steward/dsh/`

The Harness's `llm-pi-ai` provider speaks OpenAI Chat Completions directly. Setting `[controller].provider = "openai_compat"` starts one recording proxy (`steward_rsi.openai_bridge`) per episode in front of the served model and points the Harness at it through a `cordis.patch.yml` layer, recording `trace.jsonl` along the way.

You can also run the proxy standalone for manual episodes:

```sh
python -m steward_rsi proxy \
  --upstream http://127.0.0.1:8396/v1 --model local-4b \
  --port 18742 --trace /tmp/trace.jsonl --print-patch
```

`--print-patch` prints the `cordis.patch.yml` rows to pass to `dsh --patch` (or to save as the Harness home's `cordis.patch.yml`); export `STEWARD_RSI_CONTROLLER_KEY` with any non-empty value for the Harness.

## 4. Run RSI Round -> Gate -> Export SFT

```sh
# 1. Run baseline and candidate rounds
python -m steward_rsi --config rsi.toml round --name r0_base --no-review
python -m steward_rsi --config rsi.toml round --name r1_cand

# 2. Verify candidate diff (anti-cheat & protected paths) + paired A/B acceptance
python -m steward_rsi --config rsi.toml gate \
  --diff-base origin/main --diff-head HEAD \
  --baseline runs/r0_base --candidate runs/r1_cand --out runs/r1_cand/gate

# 3. Export verified passing teacher traces (excluding holdout seeds) for 4B SFT distillation
python -m steward_rsi --config rsi.toml export-sft \
  runs/r1_cand --out runs/sft_r1.jsonl
```
