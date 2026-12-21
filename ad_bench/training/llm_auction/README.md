# LLM-Auction IRPO Training

Implementation of the paper's **Iterative Reward-Policy Optimization (IRPO)**
training pipeline for **LLM-Auction** using PyTorch, HuggingFace Transformers,
TRL `DPOTrainer` (+ LoRA), local JSONL datasets, and vLLM / OpenAI-compatible
inference backends.

The pipeline reuses the benchmark's data structures (`ad_bench.constants`),
dataset loader (`ad_bench.core.dataset`), prompts (`ad_bench.core.prompts`),
format validator (`ad_bench.core.ad_validator`), and strict User-LLM feedback
validation (`ad_bench.core.user_llm`), so the training-time reward matches the
benchmark's evaluation protocol.

## What is IRPO?

Each IRPO epoch alternates two phases with independent hash-derived seeds:

```text
Phase 1 (reward model)   simulate        -> Ad-LLM generates candidate responses;
                                            User-LLM simulates click / exit feedback
                                            (strictly validated; invalid responses dropped)
                         train_pctr      -> fit per-ad pCTR(user_id, ad_id, query,
                                            full_response) -> click on full accumulated iter0..N data
Phase 2 (policy)         build_dpo_pairs -> pre-render chat-templated prompt, score reward
                                            (Eq. 14) with batched pCTR, build
                                            winner-vs-losers DPO pairs (gap >= delta)
                         train_dpo       -> DPO fine-tune the Ad-LLM LoRA adapter
```

The base Ad-LLM remains **fixed** across all epochs; only a **LoRA adapter**
evolves. Epoch 0 trains a fresh adapter (`rpo_alpha=0.0`), and each subsequent
epoch resumes the previous epoch's adapter with the configured `rpo_alpha`.
At evaluation time, serve `base + adapter` via vLLM (`--enable-lora`) and point
`LLM_AUCTION_*` in `.env` to the served LoRA module.

### Reward (Paper Eq. 14)

```text
R(s, b, y) = Σ_{i in shown[:3]} (bid_i · pCTR_i(user_id, ad_id, q, y))
             − λ · [ c1 · N_ad² + c2 · format_error ]
```

- `pCTR` is a pure-PyTorch network (`PCTRNet` / `AuctionPCTR`) combining trainable `user_id` (64-d)
  and `ad_id` (32-d) embeddings with frozen L2-normalized Qwen3-Embedding-0.6B
  vectors for `user_query` and `ad_response`, trained on the full accumulated dataset with
  `BCEWithLogitsLoss`, ID dropout (`0.1`), and precomputed text embeddings
  (logging AUC, user-grouped GAUC, logloss, and calibration in `ckpt_pctr/metrics.json`).
  Note: `user_id` embeddings are used only inside the training-time reward model; the
  policy LLM never observes `user_id` at inference time.
- Format-non-compliant responses earn zero revenue (in addition to incurring the
  format penalty), matching evaluation-time efficiency scoring.
- `N_ad` counts every `<ad_id>` insertion intent (including malformed blocks).
- `format_error` uses `ad_bench.core.ad_validator.validate_ad_format`.

## Module Overview

| File | Role |
|---|---|
| `config.py` | Dataclasses (`IRPOConfig`, `PCTRConfig`, `DPOConfig`, `SimulationConfig`) + `IRPOConfig.from_yaml` |
| `prompts.py` | Re-exports benchmark Ad-LLM and User-LLM prompt templates |
| `reward.py` | Reward Eq. 14 (per-ad pCTR scoring), unified ad extraction, DPO pairing |
| `backends.py` | Generation backends (`VLLMBackend` / `OpenAIBackend`) and shared `render_chat_prompt` |
| `data.py` | JSONL dataset loading (with per-epoch deterministic shuffling) and IO helpers |
| `pctr_model.py` | Pure-PyTorch `IdVocab`, `PCTRNet`, and `AuctionPCTR` (frozen encoder + embedding cache) |
| `simulate.py` | Phase-1a simulation with strict feedback validation -> `pctr_samples.jsonl` + `sim_stats.json` |
| `train_pctr.py` | Phase-1b pCTR reward-model training / loading -> `ckpt_pctr/{model.pt, metrics.json}` |
| `build_dpo_pairs.py` | Phase-2a pre-rendered prompt construction + batched reward scoring + DPO pairing |
| `train_dpo.py` | Phase-2b TRL DPO training (LoRA + `rpo_alpha`, optional merge) |
| `trainer.py` | `LLMAuctionTrainer` registered in `ad_bench.training.registry` for `scripts/train.sh` |
| `irpo.py` | Compatibility wrapper delegating to `LLMAuctionTrainer` |

Heavy dependencies (`torch`, `transformers`, `trl`, `peft`,
`sentence-transformers`, `vllm`) are imported lazily so `reward`, `prompts`,
`config`, `data`, and launcher orchestration can be imported and tested on CPU.

## Paper Hyperparameters (`configs/train/llm_auction.yaml`)

All paper training hyperparameters live in
[`configs/train/llm_auction.yaml`](../../../configs/train/llm_auction.yaml) organized by section
(`data`, `models`, `loop`, `reward`, `dpo`, `pctr`, `runtime`):

- **pCTR model**: `user_emb=64`, `ad_emb=32`, frozen `Qwen3-Embedding-0.6B` (`max_length=2048`),
  MLP `[128, 64, 32]`, `id_dropout=0.1`, `batch_size=512`, `dense_lr=1.0e-3`, `sparse_lr=1.0e-3`,
  `train_epochs=1`, trained on the full accumulated dataset.
- **LoRA (rank 16, alpha 32)** instead of full fine-tuning to preserve rare
  structured closing tags (`</ad_id>`, etc.).
- **`rpo_alpha = 1.0`** on epochs ≥ 1 (`0.0` on epoch 0) to anchor format
  compliance and prevent likelihood collapse toward zero-ad outputs.
- **`dpo_beta = 0.1`**, `max_length = 8192`, `max_prompt_length = 6144`.
- **Learning-rate schedule**: `1.0e-4` for epochs 0–2, stepping down to `5.0e-5`
  from epoch 3 onward (`lr_switch_epoch = 3`).
- **Cumulative pCTR data**: simulated samples from `iter0..iterN` are
  accumulated across epochs with append-only ID vocabularies for warm-starting.

## Usage

Install training dependencies into a GPU environment:

```bash
pip install -e ".[train]"
# or: pip install -r requirements.txt -r requirements-training.txt
```

Run via the unified **process-isolated multi-GPU launcher** (`scripts/train.sh`):

```bash
bash scripts/train.sh llm_auction --gpus 0,1,2,3,4,5,6,7
```

Override config fields via `--set`, pass a custom YAML, or run a single stage:

```bash
bash scripts/train.sh llm_auction \
    --config configs/train/llm_auction.yaml \
    --gpus 0,1,2,3 \
    --set loop.epochs=3

bash scripts/train.sh llm_auction --only simulate --epoch 2
bash scripts/train.sh --list
```

Per-epoch artifacts are written under `WORK_DIR/iter{N}/`
(`pctr_samples.jsonl`, `sim_stats.json`, `ckpt_pctr/{model.pt, metrics.json}`,
`dpo_pairs.jsonl`, `ckpt_dpo/`). Stages whose outputs already exist are skipped
on re-run so interrupted jobs resume automatically.

Individual stages can also be invoked standalone:

```bash
python -m ad_bench.training.llm_auction.simulate        --help
python -m ad_bench.training.llm_auction.train_pctr      --help
python -m ad_bench.training.llm_auction.build_dpo_pairs --help
python -m ad_bench.training.llm_auction.train_dpo       --help
```

## Evaluating the Trained Policy

Serve the final adapter on top of the base model with vLLM, point
`LLM_AUCTION_*` in `.env` at the served module, and evaluate with
`scripts/eval.sh`:

```bash
# 1) Serve base + LoRA adapter on a vLLM OpenAI-compatible server
python -m vllm.entrypoints.openai.api_server \
    --model models/Qwen3-4B-Instruct-2507 \
    --enable-lora --max-lora-rank 16 \
    --lora-modules llm_auction=outputs/llm_auction/train/paper/iter5/ckpt_dpo \
    --port 8000

# 2) Point LLM_AUCTION_* environment variables at the server
export LLM_AUCTION_BASE_URL=http://127.0.0.1:8000/v1
export LLM_AUCTION_MODEL=llm_auction
export LLM_AUCTION_API_KEY=EMPTY

# 3) Run benchmark evaluation
bash scripts/eval.sh llm_auction --checkpoint outputs/llm_auction/train/paper/iter5/ckpt_dpo
```

To export a standalone merged checkpoint instead of serving a separate LoRA
adapter, pass `--merge_adapter true` to `ad_bench.training.llm_auction.train_dpo`
and serve `ckpt_dpo/merged` directly.
