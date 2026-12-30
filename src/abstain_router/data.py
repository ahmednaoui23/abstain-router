"""Tools, tool splits and evaluation episodes built from CLINC150."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLINC_PATH = ROOT / "data" / "clinc_full.json"
TOOLS_PATH = Path(__file__).with_name("tools.json")

SPLIT_SEED = 0
N_VAL_TOOLS = 14
N_TEST_TOOLS = 28
NONE = -1


@dataclass(frozen=True)
class Episode:
    """One decision: a query, its candidate tools and the index of the right one."""

    query: str
    options: tuple[str, ...]
    gold: int  # index in options, or NONE
    group: str  # for example "unseen/hard/missing"


def load_tools() -> dict[str, str]:
    return json.loads(TOOLS_PATH.read_text(encoding="utf-8"))


def tool_text(name: str, description: str) -> str:
    return f"{name.replace('_', ' ')}: {description}"


def split_tools(tools: dict[str, str]) -> dict[str, list[str]]:
    """Split tools, not only queries: validation and test tools are never trained on."""
    names = sorted(tools)
    random.Random(SPLIT_SEED).shuffle(names)
    test = names[:N_TEST_TOOLS]
    val = names[N_TEST_TOOLS : N_TEST_TOOLS + N_VAL_TOOLS]
    seen = names[N_TEST_TOOLS + N_VAL_TOOLS :]
    return {"seen": sorted(seen), "val": sorted(val), "test": sorted(test)}


def load_queries(path: Path = CLINC_PATH) -> dict[str, dict[str, list[str]]]:
    """Return {split: {tool: [queries]}}; the key "oos" holds out-of-scope queries."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python scripts/download_data.py")
    raw = json.loads(path.read_text(encoding="utf-8"))
    tools = load_tools()
    out: dict[str, dict[str, list[str]]] = {}
    for split in ("train", "val", "test"):
        by_tool = defaultdict(list)
        for query, intent in raw[split]:
            if intent in tools:
                by_tool[intent].append(query)
        by_tool["oos"] = [query for query, _ in raw[f"oos_{split}"]]
        out[split] = dict(by_tool)
    return out


def sample_options(
    gold: str,
    pool: list[str],
    k: int,
    present: bool,
    hard: bool,
    neighbours: dict[str, list[str]],
    rng: random.Random,
) -> tuple[tuple[str, ...], int]:
    """Draw k candidates. Hard candidates are the closest tools to the right one."""
    n_other = k - 1 if present else k
    others = [t for t in pool if t != gold]
    if hard:
        allowed = set(others)
        options = [t for t in neighbours[gold] if t in allowed][:n_other]
    else:
        options = rng.sample(others, n_other)
    if present:
        options.append(gold)
    rng.shuffle(options)
    return tuple(options), options.index(gold) if present else NONE


def build_episodes(
    queries: dict[str, list[str]],
    pools: dict[str, list[str]],
    neighbours: dict[str, list[str]],
    k: int = 10,
    max_queries: int | None = None,
    oos_pool: str = "unseen",
    seed: int = 0,
) -> list[Episode]:
    """Each query gives four episodes: tool present or missing, random or hard candidates."""
    rng = random.Random(seed)
    episodes = []
    for pool_name, pool in pools.items():
        items = [(q, t) for t in pool for q in queries[t]]
        rng.shuffle(items)
        for query, tool in items[:max_queries]:
            for hard in (False, True):
                for present in (True, False):
                    options, gold = sample_options(tool, pool, k, present, hard, neighbours, rng)
                    kind = "hard" if hard else "random"
                    state = "present" if present else "missing"
                    episodes.append(Episode(query, options, gold, f"{pool_name}/{kind}/{state}"))
    for query in queries["oos"]:
        options = tuple(rng.sample(pools[oos_pool], k))
        episodes.append(Episode(query, options, NONE, "oos"))
    return episodes
