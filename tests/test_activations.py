import pytest
import torch
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from roastlm.activations import capture_resid_post


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = Gemma3TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        max_position_embeddings=64, sliding_window=8,
    )
    return Gemma3ForCausalLM(cfg).eval()


def n_hooks(model):
    return sum(len(layer._forward_hooks) for layer in model.model.layers)


def test_matches_hidden_states(model):
    ids = torch.randint(0, 64, (2, 10))
    got = capture_resid_post(model, ids, [0, 1])
    with torch.no_grad():
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
    for layer in (0, 1):
        assert got[layer].shape == (2, 10, 32)
        assert not got[layer].requires_grad
        assert torch.allclose(got[layer], hs[layer + 1], atol=1e-5)


def test_hooks_removed(model):
    capture_resid_post(model, torch.randint(0, 64, (1, 5)), [0, 1, 2])
    assert n_hooks(model) == 0


def test_hooks_removed_on_error(model):
    bad = torch.full((1, 5), 1000)  # token id out of vocab -> forward raises
    with pytest.raises(Exception):
        capture_resid_post(model, bad, [0, 1])
    assert n_hooks(model) == 0
