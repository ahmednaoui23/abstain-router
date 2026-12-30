import random

import pytest

from abstain_router.data import NONE, build_episodes, load_tools, sample_options, split_tools


def test_tool_splits_do_not_overlap():
    tools = load_tools()
    splits = split_tools(tools)
    assert [len(splits[s]) for s in ("seen", "val", "test")] == [90, 14, 28]
    assert set().union(*splits.values()) == set(tools)
    assert splits == split_tools(tools)


@pytest.mark.parametrize("present", [True, False])
@pytest.mark.parametrize("hard", [True, False])
def test_options_contain_gold_only_when_present(present, hard):
    pool = [f"t{i}" for i in range(12)]
    neighbours = {t: [o for o in pool if o != t] for t in pool}
    options, gold = sample_options("t3", pool, 5, present, hard, neighbours, random.Random(0))
    assert len(set(options)) == 5
    if present:
        assert options[gold] == "t3"
    else:
        assert gold == NONE and "t3" not in options


def test_hard_options_are_the_nearest_tools():
    pool = [f"t{i}" for i in range(8)]
    neighbours = {"t0": ["t5", "t2", "other", "t7", "t1", "t3", "t4", "t6"]}
    options, _ = sample_options("t0", pool, 3, False, True, neighbours, random.Random(0))
    assert set(options) == {"t5", "t2", "t7"}


def test_episodes_only_use_tools_from_their_pool():
    pools = {"seen": [f"s{i}" for i in range(6)], "unseen": [f"u{i}" for i in range(6)]}
    tools = pools["seen"] + pools["unseen"]
    queries = {t: [f"{t} a", f"{t} b"] for t in tools} | {"oos": ["x", "y"]}
    neighbours = {t: [o for o in tools if o != t] for t in tools}
    episodes = build_episodes(queries, pools, neighbours, k=4)
    assert len(episodes) == 12 * 2 * 4 + 2
    for e in episodes:
        pool = "unseen" if e.group == "oos" else e.group.split("/")[0]
        assert set(e.options) <= set(pools[pool])
