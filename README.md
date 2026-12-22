<div align="center">

# LLM-Ads Bench: A Unified Benchmark for Ad Auctions in LLM-Native Advertising

<p align="center">
<a href="https://kdd2027.kdd.org/"><img alt="KDD 2027" src="https://img.shields.io/badge/KDD%202027-Datasets%20%26%20Benchmarks-blue" /></a>
<a href="https://huggingface.co/datasets/alimamaTech/LLM-Ads-Bench"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-LLM--Ads--Bench-yellow" /></a>
<a href="https://huggingface.co/alimamaTech/LLM-Ads-Bench-User-LLM"><img alt="User-LLM" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-User--LLM-yellow" /></a>
<a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-green" /></a>
</p>

[[Paper]](https://doi.org/10.1145/3862868.3871550)
[[Dataset]](https://huggingface.co/datasets/alimamaTech/LLM-Ads-Bench)
[[User-LLM]](https://huggingface.co/alimamaTech/LLM-Ads-Bench-User-LLM)

</div>

______________________________________________________________________

![LLM-Ads Bench overview](assets/llm_ads_bench_overview.png)

**LLM-Ads Bench** is, to our knowledge, the first unified benchmark for **LLM-native ad auctions**. In LLM-native advertising, ads are woven into the model's natural-language answer instead of being shown in fixed display slots, so the ad auction is coupled with response generation. Existing mechanisms run the auction **before**, **after**, or **during** generation, and each one is usually evaluated with its own metrics and pipeline. LLM-Ads Bench compares all three paradigms under one protocol and provides:

- **A large-scale, realistic dataset.** It contains 41,530 Chinese user queries from 17,221 users. They are distilled from anonymized real-world user data and item inventory on a leading e-commerce platform. Each query comes with 30 candidate ads and bids, and the data has a fixed split of 30,919 training and 10,611 test queries.
- **A human-aligned user-behavior simulation environment.** The User-LLM (Qwen3-4B-Instruct-2507 post-trained with SFT+DPO on human annotations) emits `click` / `exit` / `do_nothing` feedback for each ad. It reaches 77.4% agreement with humans (Cohen's κ = 0.62), outperforming much larger general-purpose LLMs.
- **A unified interface protocol.** Every mechanism gets the same input: a partial user profile, the query, and candidate ads with bids. It must return the same output: one ad-integrated response plus per-click payments, using a tag-based ad-insertion format.
- **A comprehensive metric suite.** It has seven efficiency metrics (revenue, social welfare, CTR, CPC, reading depth, ad count, and format compliance), three game-theoretic property metrics (allocation monotonicity, regret / incentive compatibility, and individual rationality), and a Pareto-based overall ranking.
- **Four reference mechanisms** that cover all three paradigms: [RAG Auction](https://arxiv.org/abs/2406.09459), [MOSAIC](https://arxiv.org/abs/2405.05905), [LLM-Auction](https://arxiv.org/abs/2512.10551), and a Prompted-LLM baseline.

---

# News

- **[2026-11]** 🎉 LLM-Ads Bench was accepted to the **KDD 2027 Datasets and Benchmarks Track**!

---

# Contents

- [Project Structure](#project-structure)
- [Installation](#installation)
  - [Environment Configuration](#environment-configuration)
- [Datasets and Models](#datasets-and-models)
- [Getting Started](#getting-started)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Reproducing Paper Results](#reproducing-paper-results)
  - [Implementing a New Mechanism](#implementing-a-new-mechanism)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

---

# Project Structure

```text
LLM-Ads-Bench/
├── configs/
│   ├── paper_baselines.yaml         # Paper evaluation & per-mechanism hyperparameters
│   └── train/llm_auction.yaml       # Paper LLM-Auction training hyperparameters
├── scripts/
│   ├── eval.sh                      # Evaluate a single mechanism
│   ├── train.sh                     # Multi-GPU training launcher
│   ├── reproduce_paper.sh           # One-click reproduction of all paper baselines
│   └── collect_results.sh           # Aggregate runs into mean ± std tables & Pareto ranks
├── ad_bench/                        # Core benchmark package
│   ├── core/                        # Mechanism interface, User-LLM simulator, metrics
│   ├── mechanisms/                  # Built-in mechanisms & registry
│   ├── training/                    # Training launcher & LLM-Auction trainer
│   └── cli/                         # Command-line entry points
├── data/                            # Dataset splits (download from Hugging Face)
├── models/                          # Model weights (download from Hugging Face)
└── .env.example                     # Model endpoint configuration template
```

---

# Installation

```shell
conda create -n llm-ads-bench python=3.10 -y
conda activate llm-ads-bench
git clone https://github.com/alimama-tech/LLM-Ads-Bench.git
cd LLM-Ads-Bench
pip install -e .
```

The steps above are enough for the evaluation client, which only calls OpenAI-compatible endpoints. To **serve models locally with vLLM** or **train LLM-Auction**, also install the GPU extras on a Linux + CUDA machine:

```shell
pip install -e ".[train]"
# or: pip install -r requirements-training.txt
```

> [!NOTE]
> vLLM pins specific PyTorch / CUDA versions. If the installation fails, first install a vLLM build that matches your CUDA driver by following the [vLLM installation guide](https://docs.vllm.ai/en/latest/getting_started/installation.html), then install the rest of `requirements-training.txt`. The evaluation client and the model servers can run on different machines.

## Environment Configuration

LLM-Ads Bench calls every model through an **OpenAI-compatible API**. This can be a local vLLM / SGLang server or a hosted provider. Each model role is configured separately with environment variables in `.env`:

**Step 1. Create your `.env` file** (it is git-ignored, so never commit it):

```shell
cp .env.example .env
```

**Step 2. Serve the models** on a GPU host. For example, you can download the weights first (see [Datasets and Models](#datasets-and-models)) and start two vLLM servers:

```shell
# Ad-LLM (base policy) on GPU 0, port 8000
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model models/Qwen3-4B-Instruct-2507 \
    --served-model-name qwen3-4b-instruct \
    --host 127.0.0.1 --port 8000

# Human-aligned User-LLM on GPU 1, port 8001
CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model models/user_llm_sft_dpo \
    --served-model-name user_llm_sft_dpo \
    --host 127.0.0.1 --port 8001
```

**Step 3. Point `.env` at your endpoints:**

```dotenv
# Ad-LLM: Prompted LLM / RAG Auction / MOSAIC
AD_LLM_API_KEY=EMPTY
AD_LLM_BASE_URL=http://127.0.0.1:8000/v1
AD_LLM_MODEL=qwen3-4b-instruct

# Human-aligned User-LLM (always set explicitly)
USER_LLM_API_KEY=EMPTY
USER_LLM_BASE_URL=http://127.0.0.1:8001/v1
USER_LLM_MODEL=user_llm_sft_dpo

# RAG Auction: real embedding backend; forbid the meaningless hash fallback
LOCAL_EMBEDDING_MODEL=models/Qwen3-Embedding-0.6B
STRICT_EMBEDDINGS=1

# MOSAIC: teacher-forced sequence scoring via /v1/completions (echo + logprobs)
LOGPROB_API_KEY=EMPTY
LOGPROB_BASE_URL=http://127.0.0.1:8000/v1
LOGPROB_MODEL=qwen3-4b-instruct

# LLM-Auction: see "Evaluation" below for serving the trained LoRA adapter
# LLM_AUCTION_API_KEY=EMPTY
# LLM_AUCTION_BASE_URL=http://127.0.0.1:8000/v1
# LLM_AUCTION_MODEL=llm_auction

# Optional: disable Qwen3 <think> blocks on vLLM / SGLang gateways
# LLM_ENABLE_THINKING=0
```

---

# Datasets and Models

## Datasets

The LLM-Ads Bench dataset is hosted on Hugging Face: **[alimamaTech/LLM-Ads-Bench](https://huggingface.co/datasets/alimamaTech/LLM-Ads-Bench)**.

| File | Size | Purpose | Place it under |
|---|---:|---|---|
| `train.jsonl` | 30,919 queries | Policy training (e.g., LLM-Auction) | `data/train.jsonl` |
| `test_efficiency.jsonl` | 10,611 queries | Efficiency evaluation | `data/test_efficiency.jsonl` |
| `test_property.jsonl` | 100 cases (826 rows) | Fixed perturbed-bid cases for property evaluation | `data/test_property.jsonl` |

Download the files and place them under `data/`:

```shell
huggingface-cli download alimamaTech/LLM-Ads-Bench --repo-type dataset --local-dir data
```

## Models

| Model | Role | Source | Place it under |
|---|---|---|---|
| **User-LLM (ours)** | User-behavior simulator (**required for all reported results**); reward simulation during LLM-Auction training | [alimamaTech/LLM-Ads-Bench-User-LLM](https://huggingface.co/alimamaTech/LLM-Ads-Bench-User-LLM) | `models/user_llm_sft_dpo/` |
| Qwen3-4B-Instruct-2507 | Ad-LLM for all mechanisms; base model for LLM-Auction | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | `models/Qwen3-4B-Instruct-2507/` |
| Qwen3-Embedding-0.6B | RAG Auction relevance scores; text encoder of the pCTR reward model in LLM-Auction training | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `models/Qwen3-Embedding-0.6B/` |

```shell
huggingface-cli download alimamaTech/LLM-Ads-Bench-User-LLM --local-dir models/user_llm_sft_dpo
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507   --local-dir models/Qwen3-4B-Instruct-2507
huggingface-cli download Qwen/Qwen3-Embedding-0.6B     --local-dir models/Qwen3-Embedding-0.6B
```

---

# Getting Started

The benchmark currently includes the following mechanisms:

| Mechanism | Paradigm | `MECHANISM` identifier | Needs training |
|---|---|---|:---:|
| [RAG Auction](https://arxiv.org/abs/2406.09459) | Auction before generation | `rag_auction` | ✗ |
| [MOSAIC](https://arxiv.org/abs/2405.05905) | Auction after generation | `mosaic` | ✗ |
| [LLM-Auction](https://arxiv.org/abs/2512.10551) | Auction in generation | `llm_auction` | ✓ |
| Prompted LLM | Prompt-only baseline (first-price) | `pretrained_llm` | ✗ |

The setting is single-turn and pay-per-click, with at most **3** ads per answer (`AD_COUNT_LIMIT`).

## Training

Only **LLM-Auction** needs training. All paper training hyperparameters are in [`configs/train/llm_auction.yaml`](configs/train/llm_auction.yaml). Run [`scripts/train.sh`](scripts/train.sh):

```shell
bash scripts/train.sh llm_auction --gpus 0,1,2,3,4,5,6,7
```

To use a custom YAML configuration file, override specific fields with `--set`, inspect registered trainers, or run a single stage:

```shell
bash scripts/train.sh llm_auction \
    --config configs/train/llm_auction.yaml \
    --gpus 0,1,2,3 \
    --set data.work_dir=outputs/llm_auction/train/custom \
    --set loop.epochs=3

bash scripts/train.sh llm_auction --only simulate --epoch 2
bash scripts/train.sh --list
```

For design details, see [`ad_bench/training/llm_auction/README.md`](ad_bench/training/llm_auction/README.md).

## Evaluation

Make sure the endpoints in `.env` are up (see [Environment Configuration](#environment-configuration)). Evaluation hyperparameters are in [`configs/paper_baselines.yaml`](configs/paper_baselines.yaml). Run [`scripts/eval.sh`](scripts/eval.sh):

```shell
# MECHANISM: an identifier from the table above
# EVAL_MODE: efficiency | property | both
bash scripts/eval.sh MECHANISM \
    --eval-mode EVAL_MODE \
    --max-eval-samples NUM_SAMPLES \
    --max-workers NUM_WORKERS

# Example: smoke test of the Prompted-LLM baseline on 10 queries
bash scripts/eval.sh pretrained_llm --eval-mode efficiency --max-eval-samples 10
```

To evaluate **LLM-Auction**, serve the trained LoRA adapter and point `LLM_AUCTION_*` in `.env` at it:

```shell
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model models/Qwen3-4B-Instruct-2507 \
    --served-model-name qwen3-4b-instruct \
    --enable-lora --max-lora-rank 16 \
    --lora-modules llm_auction=outputs/llm_auction/train/paper/iterN/ckpt_dpo \
    --host 127.0.0.1 --port 8000
```

```shell
# --checkpoint defaults to the latest complete iter<N>/ckpt_dpo
bash scripts/eval.sh llm_auction \
    --checkpoint outputs/llm_auction/train/paper/iterN/ckpt_dpo \
    --eval-mode both
```

**Outputs.** Each run writes one directory:

```text
results/experiments/<mechanism>_rep<k>_<id>/
├── manifest.json    # Resolved config, code revision, dataset / adapter checksums
├── metrics.json     # Efficiency and property metrics
└── artifacts/       # Per-sample responses and User-LLM feedback (disable with --no-save)
```

Failed samples (mechanism exceptions, or User-LLM feedback still invalid after retries) are excluded and logged as `mechanism_error` / `user_llm_error`.

## Reproducing Paper Results

> [!IMPORTANT]
> Results come from **stochastic LLM decoding** and may differ from the paper depending on backbone models, serving stack, and hardware. The scripts below reproduce the **models and hyperparameters used in our experiments**.

Evaluate all four mechanisms (3 repeats each) and produce the mean ± std table with Pareto ranks under `results/paper_report/`:

```shell
bash scripts/reproduce_paper.sh --checkpoint /path/to/selected/ckpt_dpo
```

To re-aggregate completed runs:

```shell
bash scripts/collect_results.sh results/paper_baselines results/paper_report
```

## Implementing a New Mechanism

The benchmark makes no assumptions about how a mechanism works internally. A new mechanism only has to implement one method: [`BaseMechanism.generate_response`](ad_bench/core/mechanism.py). It returns the ad-integrated answer and a per-click payment for every inserted ad.

**1. Implement the mechanism**, for example in `ad_bench/mechanisms/my_auction.py`:

```python
from typing import Any, Dict, List, Tuple

from ad_bench.constants import AD_COUNT_LIMIT, FusionAd, Sample
from ad_bench.core.mechanism import BaseMechanism
from ad_bench.llm_client import get_ad_client


class MyAuctionMechanism(BaseMechanism):
    def generate_response(self, sample: Sample, params: Dict[str, Any] = None) -> Tuple[FusionAd, List[float]]:
        # Visible inputs: query, consumption tier, interests, and candidate ads with bids.
        # Read bids from `sample.candidate_ads` so that perturbed bids are respected in property evaluation.
        ranked = sorted(sample.candidate_ads, key=lambda ad: ad.bid, reverse=True)
        winners = ranked[:AD_COUNT_LIMIT]

        prompt = build_my_prompt(                     # your own prompt builder
            question=sample.query.content,
            consumption_level=sample.user_profile.consumption_level,
            interests=sample.user_profile.interests,
            ads=winners,
        )
        text = get_ad_client().chat(prompt)

        # Ads must appear verbatim as <ad_title>..</ad_title><ad_price>..</ad_price><ad_id>..</ad_id>
        shown = self._extract_ads_from_response(text, winners)
        payments = my_pricing_rule(shown, ranked)     # one per-click payment per shown ad, in order

        return FusionAd(ads=shown, insertion_positions=list(range(len(shown))),
                        generate_results=text), payments
```

**2. Register it** in [`ad_bench/mechanisms/registry.py`](ad_bench/mechanisms/registry.py) (optionally adding a typed config dataclass in [`ad_bench/config.py`](ad_bench/config.py) and default hyperparameters under `mechanisms:` in [`configs/paper_baselines.yaml`](configs/paper_baselines.yaml)):

```python
register_mechanism(
    name="my_auction",
    display_name="My Auction",
    mechanism_cls=MyAuctionMechanism,
)
```

**3. Evaluate it** like any built-in mechanism:

```shell
bash scripts/eval.sh my_auction --eval-mode efficiency --max-eval-samples 10
```

Rules every mechanism must follow:
- **Ad-insertion format.** Keep each candidate's `ad_id`, title, and price **unchanged** inside the tags. You can freely change the wording, placement, and surrounding context. The shared validator is [`ad_bench/core/ad_validator.py`](ad_bench/core/ad_validator.py).
- **Profile visibility.** The mechanism may only use the **consumption tier** and **personal interests**. The full profile is reserved for the User-LLM. `Sample` carries the full profile, so your implementation has to respect this boundary itself.
- **Payments.** Payments are per click and aligned with `FusionAd.ads`. Ads beyond `AD_COUNT_LIMIT` are truncated.

For complete examples, see the reference implementations in [`ad_bench/mechanisms/`](ad_bench/mechanisms/).

---

# Contributing

LLM-Ads Bench is a community resource for research on LLM-native advertising. Contributions are very welcome, including new auction mechanisms, new paradigms, additional metrics, better user simulators, bug fixes, and documentation improvements. To contribute, fork the repository and open a Pull Request.

When you contribute a new mechanism, please include the configuration, the models used, and results under the paper protocol (mean ± std over repeated runs), so that others can compare on the same footing. For bugs or questions, please open an [issue](https://github.com/alimama-tech/LLM-Ads-Bench/issues). Please do not post user profiles, credentials, or raw sensitive outputs in issues or logs.

---

# Citation

If you find **LLM-Ads Bench** useful in your research, please consider citing our paper:

```bibtex
@inproceedings{xu2027llmadsbench,
  title     = {{LLM-Ads Bench}: A Unified Benchmark for Ad Auctions in {LLM}-Native Advertising},
  author    = {Xu, Jinyan and Zhao, Chujie and Zhu, Ruitao and Song, Shiping and
               Zheng, Zhenzhe and Chen, Dagui and Xu, Jian and Zheng, Bo and Wu, Fan},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  doi       = {10.1145/3862868.3871550}
}
```

If you use the reference implementations, please also cite the original papers of [RAG Auction](https://arxiv.org/abs/2406.09459), [MOSAIC](https://arxiv.org/abs/2405.05905), and [LLM-Auction](https://arxiv.org/abs/2512.10551).

---

# License

This project is released under the [Apache License 2.0](LICENSE).
