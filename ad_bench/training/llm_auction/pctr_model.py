"""
pCTR reward model (pure PyTorch).

Architecture:
- Sparse features: trainable ``user_id`` embedding (dim 64) and ``ad_id`` embedding (dim 32),
  initialized with ``TruncNormal(0, 0.01)`` and append-only ``IdVocab`` (index 0 = OOV padding).
- Text features: frozen Qwen3-Embedding-0.6B (SentenceTransformer, ``max_seq_length=2048``)
  encoding ``user_query`` and ``ad_response`` with L2 normalization (1024-d each).
- Network: concat ``[user_emb(64); ad_emb(32); q_emb(1024); r_emb(1024)]`` (2144-d)
  -> MLP ``[128, 64, 32]`` + ReLU + Dropout(0.1) (Xavier init, zero bias) -> 1 logit.
- Training applies ID dropout (``p=0.1``) so unseen IDs at DPO-pairing time map cleanly to OOV.

Heavy imports (``torch``, ``sentence_transformers``) remain optional/lazy so pure-Python
utilities can be imported without a GPU environment.
"""

from dataclasses import asdict
import hashlib
import os
import pickle
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .config import PCTRConfig

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU-only environments without torch
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


def _require_torch():
    if torch is None:
        raise ImportError("PyTorch is required for PCTRNet / AuctionPCTR. Install torch>=2.1.0.")
    return torch


class IdVocab:
    """Append-only string ID -> contiguous index table (index 0 reserved for OOV/padding).

    Existing indices never shift when new IDs are appended, enabling exact
    row-preserving warm starts across IRPO epochs without hash collisions.
    """

    OOV_TOKEN = "<oov>"

    def __init__(self, itos: Optional[Sequence[str]] = None):
        if itos:
            items = [str(s) for s in itos]
            if items[0] != self.OOV_TOKEN:
                items = [self.OOV_TOKEN] + [s for s in items if s != self.OOV_TOKEN]
            self.itos: List[str] = items
        else:
            self.itos = [self.OOV_TOKEN]
        self.stoi: Dict[str, int] = {s: i for i, s in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def update(self, ids: Iterable[str]) -> None:
        for raw in ids:
            s = str(raw)
            if s not in self.stoi:
                self.stoi[s] = len(self.itos)
                self.itos.append(s)

    def lookup_indices(self, ids: Sequence[str]) -> List[int]:
        return [self.stoi.get(str(s), 0) for s in ids]

    def lookup(self, ids: Sequence[str]):
        t = _require_torch()
        return t.tensor(self.lookup_indices(ids), dtype=t.long)


if nn is not None:

    class PCTRNet(nn.Module):
        """Pure-PyTorch pCTR network returning raw click logits."""

        def __init__(self, cfg: PCTRConfig, n_users: int, n_ads: int):
            super().__init__()
            self.user_emb = nn.Embedding(
                max(1, n_users), cfg.user_id_embedding_dim, padding_idx=0
            )
            self.ad_emb = nn.Embedding(
                max(1, n_ads), cfg.ad_id_embedding_dim, padding_idx=0
            )
            self.id_dropout = float(getattr(cfg, "id_dropout", 0.1))

            for emb in (self.user_emb, self.ad_emb):
                nn.init.trunc_normal_(emb.weight, mean=0.0, std=0.01)
                with torch.no_grad():
                    emb.weight[0].zero_()

            in_dim = (
                cfg.user_id_embedding_dim
                + cfg.ad_id_embedding_dim
                + 2 * cfg.text_embedding_dim
            )
            layers: List[nn.Module] = []
            prev = in_dim
            for h in cfg.mlp_hidden_dims:
                layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(cfg.dropout_rate)])
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.dnn = nn.Sequential(*layers)

            for m in self.dnn.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.constant_(m.bias, 0.0)

        def sparse_parameters(self):
            yield from self.user_emb.parameters()
            yield from self.ad_emb.parameters()

        def dense_parameters(self):
            yield from self.dnn.parameters()

        def forward(self, user_idx, ad_idx, q_emb, r_emb):
            if self.training and self.id_dropout > 0.0:
                u_drop = torch.rand(user_idx.shape, device=user_idx.device) < self.id_dropout
                a_drop = torch.rand(ad_idx.shape, device=ad_idx.device) < self.id_dropout
                user_idx = user_idx.masked_fill(u_drop, 0)
                ad_idx = ad_idx.masked_fill(a_drop, 0)
            x = torch.cat(
                [self.user_emb(user_idx), self.ad_emb(ad_idx), q_emb, r_emb], dim=1
            )
            return self.dnn(x).squeeze(-1)

else:  # pragma: no cover

    class PCTRNet:  # type: ignore
        def __init__(self, *args, **kwargs):
            _require_torch()


class AuctionPCTR:
    """High-level pCTR wrapper holding frozen text encoder, ID vocabs, and embedding cache."""

    def __init__(
        self,
        config: PCTRConfig,
        user_vocab: Optional[IdVocab] = None,
        ad_vocab: Optional[IdVocab] = None,
        device: Optional[str] = None,
        encoder=None,
    ):
        _require_torch()
        self.config = config
        self.device = device or getattr(config, "device", "cuda")
        self.user_vocab = user_vocab if user_vocab is not None else IdVocab()
        self.ad_vocab = ad_vocab if ad_vocab is not None else IdVocab()

        if encoder is not None:
            self.encoder = encoder
        else:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(config.text_embedding_model)
            self.encoder.max_seq_length = config.text_max_length
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.net = PCTRNet(
            config, len(self.user_vocab), len(self.ad_vocab)
        ).to(self.device)

        # Persistent embedding cache ({sha1(model|maxlen|text): float16[dim]}).
        self._emb_cache_path: Optional[str] = getattr(config, "emb_cache_path", None)
        self._emb_key_prefix = f"{config.text_embedding_model}\x01{config.text_max_length}\x01"
        self._emb_cache: Optional[Dict[str, Any]] = None
        self._emb_cache_dirty = False
        if self._emb_cache_path:
            if os.path.exists(self._emb_cache_path):
                with open(self._emb_cache_path, "rb") as f:
                    self._emb_cache = pickle.load(f)
                print(
                    f"[pCTR] loaded embedding cache ({len(self._emb_cache)} entries) "
                    f"from {self._emb_cache_path}"
                )
            else:
                self._emb_cache = {}

    def _cache_key(self, text: str) -> str:
        return hashlib.sha1((self._emb_key_prefix + text).encode("utf-8")).hexdigest()

    def _raw_encode(self, texts: List[str], encode_batch_size: int = 256):
        """Encode ``texts`` with the frozen encoder and return a float32 tensor on ``self.device``."""
        embs = self.encoder.encode(
            texts,
            batch_size=encode_batch_size,
            convert_to_tensor=True,
            device=self.device,
        )
        if not isinstance(embs, torch.Tensor):
            embs = torch.as_tensor(embs, dtype=torch.float32, device=self.device)
        return embs.to(self.device, dtype=torch.float32)

    def _encode(self, texts: List[str], encode_batch_size: int = 256):
        """Return L2-normalized float32 text embeddings of shape ``[len(texts), dim]`` on ``self.device``."""
        if not texts:
            return torch.empty(
                (0, self.config.text_embedding_dim),
                dtype=torch.float32,
                device=self.device,
            )
        if self._emb_cache is None:
            embs = self._raw_encode(texts, encode_batch_size=encode_batch_size)
            return F.normalize(embs, p=2, dim=1)

        import numpy as np

        keys = [self._cache_key(t) for t in texts]
        # Deduplicate misses so repeated texts in one batch are encoded once.
        miss_keys: List[str] = []
        miss_texts: List[str] = []
        seen_miss = set()
        for t, k in zip(texts, keys):
            if k not in self._emb_cache and k not in seen_miss:
                seen_miss.add(k)
                miss_keys.append(k)
                miss_texts.append(t)

        if miss_texts:
            miss_embs = self._raw_encode(miss_texts, encode_batch_size=encode_batch_size)
            miss_np = miss_embs.detach().to(torch.float16).cpu().numpy()
            for k, vec in zip(miss_keys, miss_np):
                self._emb_cache[k] = vec
            self._emb_cache_dirty = True

        arr = np.stack([self._emb_cache[k] for k in keys])
        embs = torch.from_numpy(arr).to(self.device, dtype=torch.float32)
        return F.normalize(embs, p=2, dim=1)

    def precompute_text_table(
        self, unique_texts: List[str], encode_batch_size: int = 256
    ):
        """Encode all ``unique_texts`` once and return an L2-normalized CPU float16 tensor ``[N, dim]``."""
        if not unique_texts:
            return torch.empty((0, self.config.text_embedding_dim), dtype=torch.float16)

        chunks = []
        for start in range(0, len(unique_texts), encode_batch_size):
            batch = unique_texts[start : start + encode_batch_size]
            embs = self._encode(batch, encode_batch_size=encode_batch_size)
            chunks.append(embs.detach().to(dtype=torch.float16, device="cpu"))
        return torch.cat(chunks, dim=0)

    def save_emb_cache(self) -> None:
        """Flush the embedding cache to disk (atomic rename). No-op if disabled."""
        if not self._emb_cache_path or not self._emb_cache_dirty:
            return
        os.makedirs(
            os.path.dirname(os.path.abspath(self._emb_cache_path)) or ".",
            exist_ok=True,
        )
        tmp = self._emb_cache_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(self._emb_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self._emb_cache_path)
        self._emb_cache_dirty = False
        print(
            f"[pCTR] saved embedding cache ({len(self._emb_cache)} entries) "
            f"-> {self._emb_cache_path}"
        )

    def predict(self, rows: List[Dict[str, Any]], batch_size: int = 512) -> List[float]:
        """Predict per-ad click probabilities for ``rows``: ``[{user_id, ad_id, user_query, ad_response}]``."""
        if not rows:
            return []
        self.net.eval()
        out: List[float] = []
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                chunk = rows[start : start + batch_size]
                q = self._encode([str(r.get("user_query", "")) for r in chunk])
                y = self._encode([str(r.get("ad_response", "")) for r in chunk])
                u = self.user_vocab.lookup([str(r.get("user_id", "")) for r in chunk]).to(self.device)
                a = self.ad_vocab.lookup([str(r.get("ad_id", "")) for r in chunk]).to(self.device)
                logits = self.net(u, a, q, y)
                out.extend(torch.sigmoid(logits).detach().cpu().tolist())
        return out

    def warm_start_from(self, ckpt_path: str) -> None:
        """Copy DNN weights and matching ID embedding rows from a prior pCTR checkpoint."""
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(
                f"Incompatible pCTR checkpoint format at {ckpt_path}; expected dict "
                "with keys {'state_dict', 'user_vocab', 'ad_vocab', 'config'}."
            )
        old_sd = ckpt["state_dict"]
        old_user_itos = ckpt.get("user_vocab") or [IdVocab.OOV_TOKEN]
        old_ad_itos = ckpt.get("ad_vocab") or [IdVocab.OOV_TOKEN]

        cur_sd = self.net.state_dict()
        # Copy matching dense (DNN) parameters directly.
        for key, tensor in old_sd.items():
            if key.startswith("dnn.") and key in cur_sd and cur_sd[key].shape == tensor.shape:
                cur_sd[key].copy_(tensor.to(cur_sd[key].device, dtype=cur_sd[key].dtype))

        # Copy matching sparse embedding rows by string ID (preserves indices verbatim when append-only).
        def _copy_emb(weight_key: str, old_itos: Sequence[str], new_vocab: IdVocab) -> int:
            if weight_key not in old_sd or weight_key not in cur_sd:
                return 0
            old_w = old_sd[weight_key]
            new_w = cur_sd[weight_key]
            if old_w.shape[1] != new_w.shape[1]:
                return 0
            copied = 0
            for old_idx, token in enumerate(old_itos):
                if old_idx == 0:
                    continue  # row 0 is padding OOV (zeros)
                new_idx = new_vocab.stoi.get(str(token))
                if new_idx is not None and new_idx != 0:
                    new_w[new_idx].copy_(old_w[old_idx].to(new_w.device, dtype=new_w.dtype))
                    copied += 1
            new_w[0].zero_()
            return copied

        n_u = _copy_emb("user_emb.weight", old_user_itos, self.user_vocab)
        n_a = _copy_emb("ad_emb.weight", old_ad_itos, self.ad_vocab)
        self.net.load_state_dict(cur_sd)
        print(
            f"[pCTR] warm-started from {ckpt_path} "
            f"(copied {n_u}/{len(self.user_vocab) - 1} user embs, "
            f"{n_a}/{len(self.ad_vocab) - 1} ad embs)"
        )

    def save_checkpoint(self, path: str) -> str:
        """Persist pCTR state_dict, ID vocabularies, and config."""
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            "user_vocab": list(self.user_vocab.itos),
            "ad_vocab": list(self.ad_vocab.itos),
            "config": asdict(self.config),
        }
        torch.save(payload, path)
        return path

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        config: Optional[PCTRConfig] = None,
        device: Optional[str] = None,
        encoder=None,
    ) -> "AuctionPCTR":
        """Restore a trained ``AuctionPCTR`` model from ``ckpt_path``."""
        _require_torch()
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(
                f"Invalid pCTR checkpoint at {ckpt_path}; expected dict with 'state_dict'."
            )
        saved_cfg_dict = dict(ckpt.get("config") or {})
        if config is not None:
            saved_cfg_dict["text_embedding_model"] = config.text_embedding_model
            saved_cfg_dict["device"] = device or config.device
            if config.emb_cache_path is not None:
                saved_cfg_dict["emb_cache_path"] = config.emb_cache_path
        elif device is not None:
            saved_cfg_dict["device"] = device

        allowed = {f.name for f in PCTRConfig.__dataclass_fields__.values()}
        filtered = {k: v for k, v in saved_cfg_dict.items() if k in allowed}
        eff_cfg = PCTRConfig(**filtered)

        user_vocab = IdVocab(ckpt.get("user_vocab"))
        ad_vocab = IdVocab(ckpt.get("ad_vocab"))
        model = cls(
            eff_cfg,
            user_vocab=user_vocab,
            ad_vocab=ad_vocab,
            device=device or eff_cfg.device,
            encoder=encoder,
        )
        model.net.load_state_dict(ckpt["state_dict"], strict=True)
        model.net.eval()
        return model
