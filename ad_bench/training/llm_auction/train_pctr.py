"""
pCTR reward-model training loop (pure PyTorch).

Reads simulated per-ad rows ``{query_id, user_id, ad_id, user_query, ad_response, click}``
(accumulated across IRPO epochs iter0..iterN), precomputes unique text embeddings once,
and trains :class:`PCTRNet` on the full accumulated dataset with ``BCEWithLogitsLoss``
and separate dense/sparse Adam parameter groups, saving ``ckpt_pctr/{model.pt, metrics.json}``.
"""

from collections import defaultdict
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...utils.seeding import derive_seed
from .config import PCTRConfig
from .data import read_jsonl
from .pctr_model import AuctionPCTR, IdVocab


def compute_auc(labels: Sequence[float], scores: Sequence[float]) -> float:
    """ROC-AUC via the rank-sum (Mann-Whitney U) identity; numpy only."""
    import numpy as np

    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = s.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # Average ranks for tied scores.
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sum_ranks = np.zeros(len(counts), dtype=np.float64)
    np.add.at(sum_ranks, inv, ranks)
    avg = sum_ranks / counts
    ranks = avg[inv]
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_gauc(
    labels: Sequence[float],
    scores: Sequence[float],
    user_ids: Sequence[str],
) -> float:
    """Impression-weighted Group AUC grouped by ``user_id``.

    Users whose labels are all-0 or all-1 have undefined AUC and are excluded.
    Returns 0.0 if no user has both positive and negative examples.
    """
    groups: Dict[str, Tuple[List[float], List[float]]] = defaultdict(lambda: ([], []))
    for y, s, u in zip(labels, scores, user_ids):
        ys, ss = groups[str(u)]
        ys.append(float(y))
        ss.append(float(s))

    weighted_auc = 0.0
    total_weight = 0
    for ys, ss in groups.values():
        n_pos = sum(1 for v in ys if v == 1.0)
        n = len(ys)
        if n_pos == 0 or n_pos == n:
            continue
        weighted_auc += n * compute_auc(ys, ss)
        total_weight += n

    return float(weighted_auc / total_weight) if total_weight > 0 else 0.0


def compute_logloss(
    labels: Sequence[float], probs: Sequence[float], eps: float = 1e-7
) -> float:
    """Mean binary cross-entropy loss over predicted probabilities."""
    if not labels:
        return 0.0
    total = 0.0
    for y, p in zip(labels, probs):
        p_clip = min(max(float(p), eps), 1.0 - eps)
        yf = float(y)
        total -= yf * math.log(p_clip) + (1.0 - yf) * math.log(1.0 - p_clip)
    return float(total / len(labels))


def _build_indexed_dataset(
    rows: List[Dict[str, Any]],
    user_vocab: IdVocab,
    ad_vocab: IdVocab,
    text_to_idx: Dict[str, int],
):
    import torch
    from torch.utils.data import TensorDataset

    u_idx = torch.tensor(
        user_vocab.lookup_indices([str(r.get("user_id", "")) for r in rows]),
        dtype=torch.long,
    )
    a_idx = torch.tensor(
        ad_vocab.lookup_indices([str(r.get("ad_id", "")) for r in rows]),
        dtype=torch.long,
    )
    q_idx = torch.tensor(
        [text_to_idx[str(r.get("user_query") or r.get("query") or "")] for r in rows],
        dtype=torch.long,
    )
    r_idx = torch.tensor(
        [text_to_idx[str(r.get("ad_response") or r.get("response") or "")] for r in rows],
        dtype=torch.long,
    )
    labels = torch.tensor(
        [float(r.get("click", r.get("label", 0))) for r in rows],
        dtype=torch.float32,
    )
    return TensorDataset(u_idx, a_idx, q_idx, r_idx, labels)


def _evaluate_split(
    model: AuctionPCTR,
    rows: List[Dict[str, Any]],
    ds,
    text_table,
    batch_size: int,
    prefix: str = "eval",
) -> Dict[str, float]:
    import torch
    from torch.utils.data import DataLoader

    model.net.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    all_probs: List[float] = []
    all_labels: List[float] = []
    with torch.no_grad():
        for u_idx, a_idx, q_idx, r_idx, y in loader:
            u_idx = u_idx.to(model.device)
            a_idx = a_idx.to(model.device)
            q_emb = text_table[q_idx].to(model.device, dtype=torch.float32)
            r_emb = text_table[r_idx].to(model.device, dtype=torch.float32)
            logits = model.net(u_idx, a_idx, q_emb, r_emb)
            all_probs.extend(torch.sigmoid(logits).detach().cpu().tolist())
            all_labels.extend(y.tolist())

    users = [str(r.get("user_id", "")) for r in rows]
    auc = compute_auc(all_labels, all_probs)
    gauc = compute_gauc(all_labels, all_probs, users)
    logloss = compute_logloss(all_labels, all_probs)
    mean_pred = sum(all_probs) / len(all_probs) if all_probs else 0.0
    actual_ctr = sum(all_labels) / len(all_labels) if all_labels else 0.0
    ctr_ratio = mean_pred / actual_ctr if actual_ctr > 0 else 0.0
    return {
        f"n_{prefix}": len(all_labels),
        f"{prefix}_auc": auc,
        f"{prefix}_gauc": gauc,
        f"{prefix}_logloss": logloss,
        f"{prefix}_mean_pred_ctr": mean_pred,
        f"{prefix}_actual_ctr": actual_ctr,
        f"{prefix}_pred_to_actual_ctr": ctr_ratio,
    }


def train_pctr(config: PCTRConfig, encoder=None) -> str:
    """Train the pCTR model on full accumulated simulated rows; returns checkpoint path (``model.pt``)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    train_rows = list(read_jsonl(config.train_path))
    if not train_rows:
        raise ValueError(f"No pCTR training rows found in: {config.train_path}")
    eval_rows = list(read_jsonl(config.eval_path)) if config.eval_path else []

    # Append-only ID vocabularies: start from init_ckpt's vocab (if any), then append new IDs.
    user_vocab = IdVocab()
    ad_vocab = IdVocab()
    if config.init_ckpt and os.path.exists(config.init_ckpt):
        prev = torch.load(config.init_ckpt, map_location="cpu")
        if isinstance(prev, dict):
            if prev.get("user_vocab"):
                user_vocab = IdVocab(prev["user_vocab"])
            if prev.get("ad_vocab"):
                ad_vocab = IdVocab(prev["ad_vocab"])

    user_vocab.update(str(r.get("user_id", "")) for r in train_rows)
    ad_vocab.update(str(r.get("ad_id", "")) for r in train_rows)

    torch.manual_seed(config.seed)
    model = AuctionPCTR(
        config,
        user_vocab=user_vocab,
        ad_vocab=ad_vocab,
        device=config.device,
        encoder=encoder,
    )
    if config.init_ckpt and os.path.exists(config.init_ckpt):
        model.warm_start_from(config.init_ckpt)

    # Precompute all unique query and response embeddings once.
    text_to_idx: Dict[str, int] = {}
    unique_texts: List[str] = []
    for row in (*train_rows, *eval_rows):
        for text in (
            str(row.get("user_query") or row.get("query") or ""),
            str(row.get("ad_response") or row.get("response") or ""),
        ):
            if text not in text_to_idx:
                text_to_idx[text] = len(unique_texts)
                unique_texts.append(text)

    print(
        f"[pCTR] precomputing embeddings for {len(unique_texts)} unique texts "
        f"(train={len(train_rows)}, eval={len(eval_rows)}, "
        f"users={len(user_vocab) - 1}, ads={len(ad_vocab) - 1})"
    )
    text_table = model.precompute_text_table(unique_texts)
    model.save_emb_cache()

    train_ds = _build_indexed_dataset(train_rows, user_vocab, ad_vocab, text_to_idx)
    eval_ds = (
        _build_indexed_dataset(eval_rows, user_vocab, ad_vocab, text_to_idx)
        if eval_rows
        else None
    )

    optim = torch.optim.Adam(
        [
            {"params": list(model.net.dense_parameters()), "lr": config.dense_lr},
            {"params": list(model.net.sparse_parameters()), "lr": config.sparse_lr},
        ],
        weight_decay=config.weight_decay,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    train_epochs = max(1, int(config.train_epochs))
    history: List[Dict[str, Any]] = []

    for epoch in range(train_epochs):
        model.net.train()
        gen = torch.Generator()
        gen.manual_seed(derive_seed(config.seed, "pctr_epoch", epoch))
        loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            generator=gen,
        )

        epoch_loss_sum = 0.0
        epoch_n = 0
        for step, (u_idx, a_idx, q_idx, r_idx, y) in enumerate(loader, start=1):
            u_idx = u_idx.to(model.device)
            a_idx = a_idx.to(model.device)
            q_emb = text_table[q_idx].to(model.device, dtype=torch.float32)
            r_emb = text_table[r_idx].to(model.device, dtype=torch.float32)
            y = y.to(model.device)

            logits = model.net(u_idx, a_idx, q_emb, r_emb)
            loss = loss_fn(logits, y)
            optim.zero_grad()
            loss.backward()
            optim.step()

            bs = int(y.shape[0])
            epoch_loss_sum += float(loss.item()) * bs
            epoch_n += bs
            if config.log_steps > 0 and step % config.log_steps == 0:
                print(f"[pCTR] epoch={epoch} step={step} loss={loss.item():.4f}")

        epoch_record: Dict[str, Any] = {
            "epoch": epoch,
            "train_step_logloss": epoch_loss_sum / max(1, epoch_n),
        }
        train_metrics = _evaluate_split(
            model, train_rows, train_ds, text_table, config.batch_size, prefix="train"
        )
        epoch_record.update(train_metrics)
        msg = (
            f"[pCTR] epoch={epoch} train_loss={train_metrics['train_logloss']:.4f} "
            f"train_auc={train_metrics['train_auc']:.4f} "
            f"train_gauc={train_metrics['train_gauc']:.4f} "
            f"pred_ctr={train_metrics['train_mean_pred_ctr']:.4f} "
            f"actual_ctr={train_metrics['train_actual_ctr']:.4f}"
        )

        if eval_ds is not None:
            eval_metrics = _evaluate_split(
                model, eval_rows, eval_ds, text_table, config.batch_size, prefix="eval"
            )
            epoch_record.update(eval_metrics)
            msg += (
                f" | eval_logloss={eval_metrics['eval_logloss']:.4f} "
                f"eval_auc={eval_metrics['eval_auc']:.4f} "
                f"eval_gauc={eval_metrics['eval_gauc']:.4f}"
            )

        print(msg)
        history.append(epoch_record)

    os.makedirs(config.output_dir, exist_ok=True)
    ckpt = os.path.join(config.output_dir, "model.pt")
    model.save_checkpoint(ckpt)
    print(f"[pCTR] saved checkpoint -> {ckpt}")

    metrics_payload = {
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "n_users": len(user_vocab) - 1,
        "n_ads": len(ad_vocab) - 1,
        "final": history[-1] if history else {},
        "history": history,
    }
    metrics_path = os.path.join(config.output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"[pCTR] saved metrics -> {metrics_path}")
    return ckpt


def load_pctr(config: PCTRConfig, ckpt_path: str, encoder=None) -> AuctionPCTR:
    """Load a trained pCTR model for inference / reward computation."""
    return AuctionPCTR.from_checkpoint(
        ckpt_path, config=config, device=config.device, encoder=encoder
    )


def main(argv: Optional[List[str]] = None):
    import argparse

    p = argparse.ArgumentParser(description="LLM-Auction pCTR training")
    p.add_argument(
        "--train_path",
        required=True,
        help="comma-separated JSONL of pCTR samples (iter0..iterN)",
    )
    p.add_argument("--eval_path", default=None)
    p.add_argument("--output_dir", default="./ckpt_pctr")
    p.add_argument("--init_ckpt", default=None)
    p.add_argument("--text_embedding_model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--dense_lr", type=float, default=1.0e-3)
    p.add_argument("--sparse_lr", type=float, default=1.0e-3)
    p.add_argument("--train_epochs", type=int, default=1)
    p.add_argument("--id_dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--emb_cache_path",
        default=None,
        help="persistent text-embedding cache (pickle); shared across IRPO epochs",
    )
    args = p.parse_args(argv)

    cfg = PCTRConfig(
        train_path=args.train_path,
        eval_path=args.eval_path,
        output_dir=args.output_dir,
        init_ckpt=args.init_ckpt,
        text_embedding_model=args.text_embedding_model,
        batch_size=args.batch_size,
        dense_lr=args.dense_lr,
        sparse_lr=args.sparse_lr,
        train_epochs=args.train_epochs,
        id_dropout=args.id_dropout,
        seed=args.seed,
        device=args.device,
        emb_cache_path=args.emb_cache_path,
    )
    train_pctr(cfg)


if __name__ == "__main__":
    main()
