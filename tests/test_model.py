import pytest
import torch
from transformers import BertConfig, BertModel

import abstain_router.model as module
from abstain_router.model import NULL_HEADS, AbstainRouter


@pytest.fixture
def tiny(monkeypatch):
    """A very small random encoder, so that the tests need no download."""
    config = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=16)
    monkeypatch.setattr(module.AutoModel, "from_pretrained", lambda base: BertModel(config))
    torch.manual_seed(0)
    return lambda head: AbstainRouter(head).eval()


def unit(*shape):
    return torch.nn.functional.normalize(torch.randn(*shape), dim=-1)


@pytest.mark.parametrize("head", NULL_HEADS)
def test_option_order_does_not_change_scores(tiny, head):
    model, query, options = tiny(head), unit(4, 16), unit(4, 7, 16)
    order = torch.randperm(7)
    base, moved = model.score(query, options), model.score(query, options[:, order])
    assert torch.allclose(base[:, :-1][:, order], moved[:, :-1], atol=1e-5)
    assert torch.allclose(base[:, -1], moved[:, -1], atol=1e-5)


@pytest.mark.parametrize("head", NULL_HEADS)
def test_padding_does_not_change_scores(tiny, head):
    model, query, options = tiny(head), unit(3, 16), unit(3, 4, 16)
    padded = torch.cat([options, unit(3, 2, 16)], dim=1)
    mask = torch.tensor([[True] * 4 + [False] * 2] * 3)
    base, other = model.score(query, options), model.score(query, padded, mask)
    assert torch.allclose(base[:, :4], other[:, :4], atol=1e-5)
    assert torch.allclose(base[:, -1], other[:, -1], atol=1e-5)


@pytest.mark.parametrize("head", ["full", "scores"])
def test_none_score_depends_on_the_candidates(tiny, head):
    model, query = tiny(head), unit(1, 16)
    assert not torch.allclose(model.score(query, unit(1, 5, 16))[:, -1],
                              model.score(query, unit(1, 5, 16))[:, -1])


@pytest.mark.parametrize("k", [1, 2, 3])
def test_small_candidate_sets(tiny, k):
    logits = tiny("full").score(unit(2, 16), unit(2, k, 16))
    assert logits.shape == (2, k + 1) and torch.isfinite(logits).all()


def test_gradients_reach_encoder_and_head(tiny):
    model = tiny("full").train()
    ids = torch.randint(1, 50, (6, 5))
    vectors = model.encode(ids, torch.ones_like(ids))
    logits = model.score(vectors[:2], vectors[2:].reshape(2, 2, 16))
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2])).backward()
    assert model.null_mlp[0].weight.grad.abs().sum() > 0
    assert model.encoder.embeddings.word_embeddings.weight.grad.abs().sum() > 0
