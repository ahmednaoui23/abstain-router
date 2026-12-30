"""Batched scoring of episodes with cached embeddings."""

from __future__ import annotations

import numpy as np
import torch

from .data import Episode, tool_text
from .model import AbstainRouter


@torch.no_grad()
def embed(model: AbstainRouter, tokenizer, texts: list[str], batch_size: int = 256) -> torch.Tensor:
    device = next(model.parameters()).device
    chunks = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], padding=True, truncation=True,
                        max_length=64, return_tensors="pt").to(device)
        chunks.append(model.encode(enc["input_ids"], enc["attention_mask"]))
    return torch.cat(chunks)


@torch.no_grad()
def score_episodes(model: AbstainRouter, tokenizer, episodes: list[Episode],
                   tools: dict[str, str], batch_size: int = 1024) -> np.ndarray:
    """Return logits [N, K + 1]. All episodes must have the same number of options."""
    model.eval()
    names = sorted(tools)
    column = {name: i for i, name in enumerate(names)}
    tool_vecs = embed(model, tokenizer, [tool_text(n, tools[n]) for n in names])
    queries = sorted({e.query for e in episodes})
    row = {q: i for i, q in enumerate(queries)}
    query_vecs = embed(model, tokenizer, queries)
    device = tool_vecs.device
    q_idx = torch.tensor([row[e.query] for e in episodes], device=device)
    o_idx = torch.tensor([[column[o] for o in e.options] for e in episodes], device=device)
    out = [
        model.score(query_vecs[q_idx[i : i + batch_size]], tool_vecs[o_idx[i : i + batch_size]])
        for i in range(0, len(episodes), batch_size)
    ]
    return torch.cat(out).float().cpu().numpy()


def null_confidence(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choice and confidence for a model that scores "none" itself."""
    tools = logits[:, :-1]
    return tools.argmax(1), tools.max(1) - logits[:, -1]


def plain_confidence(logits: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Two usual confidences for a model without "none": best score and best probability."""
    tools = logits[:, :-1]
    choice = tools.argmax(1)
    shifted = tools - tools.max(1, keepdims=True)
    log_prob = -np.log(np.exp(shifted).sum(1))
    return {"max_score": (choice, tools.max(1)), "max_prob": (choice, log_prob)}
