"""Shared setup for the scripts."""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402  (after abstain_router, which sets its options)

from abstain_router.data import build_episodes, load_queries, load_tools, split_tools, tool_text  # noqa: E402
from abstain_router.inference import embed  # noqa: E402
from abstain_router.model import BASE_MODEL, AbstainRouter  # noqa: E402

RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
SEEDS = (0, 1, 2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tool_neighbours(tools: dict[str, str]) -> dict[str, list[str]]:
    """Rank tools by description similarity with the untrained encoder."""
    model = AbstainRouter("off").to(DEVICE).eval()
    names = sorted(tools)
    vecs = embed(model, AutoTokenizer.from_pretrained(BASE_MODEL),
                 [tool_text(n, tools[n]) for n in names])
    order = (vecs @ vecs.T).argsort(dim=1, descending=True).tolist()
    return {n: [names[j] for j in row if names[j] != n] for n, row in zip(names, order, strict=True)}


def setup() -> dict:
    tools, queries = load_tools(), load_queries()
    splits, neighbours = split_tools(tools), tool_neighbours(tools)
    val = build_episodes(queries["val"], {"seen": splits["seen"], "unseen": splits["val"]},
                         neighbours, max_queries=280, seed=1)
    test = build_episodes(queries["test"], {"seen": splits["seen"], "unseen": splits["test"]},
                          neighbours, max_queries=840, seed=2)
    return {"tools": tools, "queries": queries, "splits": splits, "neighbours": neighbours,
            "val": val, "test": test}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")
