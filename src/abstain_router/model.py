"""Bi-encoder that scores K tools and a "none" answer that depends on the candidate set."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NULL_HEADS = ("full", "scores", "constant", "off")
N_FEATURES = 8


def set_features(cos: Tensor, scale: Tensor, mask: Tensor) -> Tensor:
    """Summarise the candidate scores. The result does not depend on their order."""
    count = mask.sum(1).clamp(min=1).float()
    filled = cos.masked_fill(~mask, -1.0)
    if filled.shape[1] < 3:
        filled = nn.functional.pad(filled, (0, 3 - filled.shape[1]), value=-1.0)
    top = filled.topk(3, dim=1).values
    kept = cos.masked_fill(~mask, 0.0)
    mean = kept.sum(1) / count
    var = ((kept - mean[:, None]) ** 2 * mask).sum(1) / count
    lse = torch.logsumexp((cos * scale).masked_fill(~mask, float("-inf")), dim=1) / scale
    return torch.stack(
        [top[:, 0], top[:, 1], top[:, 2], top[:, 0] - top[:, 1],
         mean, (var + 1e-8).sqrt(), lse, count.log() / 3.0],
        dim=1,
    )


class AbstainRouter(nn.Module):
    """Return K + 1 logits: one for each tool, then one for "none"."""

    def __init__(self, null_head: str = "full", base: str = BASE_MODEL, pretrained: bool = True):
        super().__init__()
        if null_head not in NULL_HEADS:
            raise ValueError(f"null_head must be one of {NULL_HEADS}")
        self.null_head = null_head
        if pretrained:
            self.encoder = AutoModel.from_pretrained(base)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(base))
        dim = self.encoder.config.hidden_size
        self.log_scale = nn.Parameter(torch.tensor(20.0).log())
        if null_head == "constant":
            self.null_bias = nn.Parameter(torch.tensor(0.4))
        elif null_head in ("scores", "full"):
            extra = 64 if null_head == "full" else 0
            if extra:
                self.project = nn.Sequential(nn.Linear(3 * dim, extra), nn.GELU(), nn.Dropout(0.1))
            self.null_mlp = nn.Sequential(
                nn.Linear(N_FEATURES + extra, 64), nn.GELU(), nn.Linear(64, 1)
            )

    @property
    def scale(self) -> Tensor:
        return self.log_scale.exp().clamp(max=100.0)

    def encode(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        weights = attention_mask[..., None].to(hidden.dtype)
        pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-6)
        return nn.functional.normalize(pooled.float(), dim=-1)

    def score(self, query: Tensor, options: Tensor, mask: Tensor | None = None) -> Tensor:
        """query: [B, D], options: [B, K, D], mask: [B, K] with True for real candidates."""
        if mask is None:
            mask = torch.ones(options.shape[:2], dtype=torch.bool, device=options.device)
        cos = torch.einsum("bd,bkd->bk", query, options)
        logits = (cos * self.scale).masked_fill(~mask, float("-inf"))
        if self.null_head == "off":
            null = torch.full_like(logits[:, 0], float("-inf"))
        elif self.null_head == "constant":
            null = (self.null_bias * self.scale).expand(len(query))
        else:
            features = set_features(cos, self.scale, mask)
            if self.null_head == "full":
                pooled = torch.einsum("bk,bkd->bd", logits.softmax(1), options)
                pair = torch.cat([query, pooled, query * pooled], dim=1)
                features = torch.cat([features, self.project(pair)], dim=1)
            # The head predicts a cosine level, so it stays on the same scale as the tools.
            null = self.null_mlp(features).squeeze(1) * self.scale
        return torch.cat([logits, null[:, None]], dim=1)
