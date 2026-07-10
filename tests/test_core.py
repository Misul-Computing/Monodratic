import io

import pytest
import torch

from monodratic import (
    MonodraticMixerOutput,
    MonodraticPHIMixer,
    dense_selected_mask_attention,
    monodratic_phi_preset,
    selected_attention,
)


def config():
    return monodratic_phi_preset(
        16,
        2,
        block_size=2,
        n_selected_blocks=2,
        local_blocks=1,
        phi_routing_dim=4,
        phi_subspaces=1,
        phi_codes=4,
        phi_probes=2,
        phi_bucket_capacity=16,
    )


def test_mixer_shape_backward_and_non_bypass_telemetry():
    torch.manual_seed(1)
    mixer = MonodraticPHIMixer(config())
    x = torch.randn(2, 12, 16, requires_grad=True)
    output = mixer(x, return_aux=True)
    assert isinstance(output, MonodraticMixerOutput)
    assert output.mixed.shape == x.shape
    assert output.router_loss is not None
    assert output.telemetry["search_rows"] > 0
    assert output.telemetry["addresses_probed"] > 0
    assert output.telemetry["overflow_count"] == 0
    (output.mixed.square().mean() + output.router_loss).backward()
    assert x.grad is not None
    assert mixer.attention.router.query_projection.weight.grad is not None
    assert mixer.attention.router.key_projection.weight.grad is not None


def test_selected_attention_matches_dense_selected_mask():
    torch.manual_seed(2)
    query = torch.randn(2, 2, 11, 4)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    selected = torch.full((2, 11, 1, 3), -1, dtype=torch.long)
    for position in range(11):
        block = position // 2
        selected[:, position, 0, 0] = block
        if block:
            selected[:, position, 0, 1] = block - 1
        if block > 1:
            selected[:, position, 0, 2] = 0
    sparse = selected_attention(query, key, value, selected, block_size=2)
    dense = dense_selected_mask_attention(query, key, value, selected, block_size=2)
    torch.testing.assert_close(sparse, dense, atol=1e-6, rtol=1e-6)


def test_selected_attention_builds_indices_from_selected_blocks(monkeypatch):
    torch.manual_seed(7)
    query = torch.randn(1, 2, 64, 4)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    selected = torch.full((1, 64, 1, 3), -1, dtype=torch.long)
    for position in range(64):
        block = position // 4
        selected[:, position, 0, 0] = block
        selected[:, position, 0, 1] = max(0, block - 1)
    sizes = []
    original = torch.arange

    def audited_arange(*args, **kwargs):
        output = original(*args, **kwargs)
        sizes.append(output.numel())
        return output

    monkeypatch.setattr(torch, "arange", audited_arange)
    output = selected_attention(query, key, value, selected, block_size=4)
    assert output.shape == query.shape
    assert max(sizes) == 4


def test_state_dict_round_trip_preserves_output_and_routes():
    torch.manual_seed(3)
    first = MonodraticPHIMixer(config()).eval()
    x = torch.randn(1, 12, 16)
    with torch.no_grad():
        expected = first(x, return_aux=True)
    storage = io.BytesIO()
    torch.save(first.state_dict(), storage)
    torch.manual_seed(4)
    second = MonodraticPHIMixer(config()).eval()
    second.load_state_dict(torch.load(io.BytesIO(storage.getvalue()), weights_only=True))
    with torch.no_grad():
        actual = second(x, return_aux=True)
    torch.testing.assert_close(actual.mixed, expected.mixed, atol=0, rtol=0)
    torch.testing.assert_close(
        actual.telemetry["selected_blocks"],
        expected.telemetry["selected_blocks"],
        atol=0,
        rtol=0,
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_mixer_runs_on_mps():
    torch.manual_seed(6)
    mixer = MonodraticPHIMixer(config()).to("mps").eval()
    x = torch.randn(1, 12, 16, device="mps")
    with torch.no_grad():
        output = mixer(x, return_aux=True)
    assert output.mixed.shape == x.shape
    assert output.telemetry["overflow_count"] == 0
