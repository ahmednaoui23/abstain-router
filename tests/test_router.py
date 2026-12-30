import json

import pytest
import torch
from transformers import BertConfig, BertModel

import abstain_router.model as model_module
import abstain_router.router as router_module
from abstain_router import AbstainRouter, Router


class Encoding(dict):
    def to(self, device):
        return self


class ToyTokenizer:
    """Map each word to a stable id."""

    def __call__(self, texts, **_):
        rows = [[1 + sum(map(ord, w)) % 40 for w in t.split()] or [1] for t in texts]
        width = max(map(len, rows))
        return Encoding(
            input_ids=torch.tensor([r + [0] * (width - len(r)) for r in rows]),
            attention_mask=torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]))


@pytest.fixture
def parts(monkeypatch):
    config = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=16)
    monkeypatch.setattr(model_module.AutoModel, "from_pretrained", lambda base: BertModel(config))
    monkeypatch.setattr(model_module.AutoModel, "from_config", lambda c: BertModel(c))
    monkeypatch.setattr(model_module.AutoConfig, "from_pretrained", lambda base: config)
    monkeypatch.setattr(router_module.AutoTokenizer, "from_pretrained", lambda base: ToyTokenizer())
    torch.manual_seed(0)
    return AbstainRouter("full").eval(), ToyTokenizer()


TOOLS = {"clock": "tell the time", "mail": "send a letter", "map": "show the way"}


def test_probabilities_sum_to_one_and_match_the_decision(parts):
    router = Router(*parts)
    router.set_tools(TOOLS)
    decision = router.route("what time is it")
    assert set(decision.probabilities) == {*TOOLS, "none"}
    assert sum(decision.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    best = max(decision.probabilities, key=decision.probabilities.get)
    assert decision.tool == (None if best == "none" else best)


def test_threshold_moves_the_decision_towards_none(parts):
    for threshold, expected in ((1000.0, True), (-1000.0, False)):
        router = Router(*parts, threshold=threshold)
        router.set_tools(TOOLS)
        assert (router.route("send this").tool is None) is expected


def test_save_and_load_give_the_same_answer(parts, tmp_path):
    router = Router(*parts, threshold=0.3)
    Router.save(tmp_path, router.model, 0.3)
    assert json.loads((tmp_path / "router.json").read_text())["threshold"] == 0.3
    loaded = Router.load(tmp_path, "cpu")
    for r in (router, loaded):
        r.set_tools(TOOLS)
    a, b = router.route("show me the way"), loaded.route("show me the way")
    assert a.tool == b.tool
    assert list(a.probabilities.values()) == pytest.approx(list(b.probabilities.values()), abs=1e-2)


def test_clear_errors(parts):
    router = Router(*parts)
    with pytest.raises(RuntimeError):
        router.route("hello")
    with pytest.raises(ValueError):
        router.set_tools({})
