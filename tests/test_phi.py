import torch

from monodratic import (
    assign_addresses,
    build_packed_index,
    normalize_codebooks,
    probe_addresses,
    search_packed_index,
)


def fixture():
    torch.manual_seed(5)
    codebooks = normalize_codebooks(torch.randn(2, 4, 4))
    addresses = torch.arange(16).remainder(16)
    first = addresses.div(4, rounding_mode="floor")
    second = addresses.remainder(4)
    blocks = torch.cat((codebooks[0, first], codebooks[1, second]), dim=-1)
    keys = blocks.repeat_interleave(2, dim=0).unsqueeze(0)
    return keys, codebooks


def test_address_assignment_and_probe_are_deterministic():
    keys, codebooks = fixture()
    first = assign_addresses(keys, codebooks)
    second = assign_addresses(keys, codebooks)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    probes = probe_addresses(keys.unsqueeze(2), codebooks, 4)
    assert probes.shape == (1, 32, 1, 4)
    assert bool((probes[..., 0] == first.unsqueeze(2)).all())


def test_packed_search_is_causal_bounded_and_fixed_workspace():
    keys, codebooks = fixture()
    queries = keys.unsqueeze(2)
    index = build_packed_index(keys, codebooks, block_size=2, bucket_capacity=8)
    first = search_packed_index(
        queries,
        codebooks,
        index,
        probes=4,
        selected_blocks=2,
        local_blocks=1,
        query_chunk_size=8,
    )
    doubled_keys = keys.repeat(1, 2, 1)
    doubled_index = build_packed_index(
        doubled_keys, codebooks, block_size=2, bucket_capacity=8
    )
    doubled = search_packed_index(
        doubled_keys.unsqueeze(2),
        codebooks,
        doubled_index,
        probes=4,
        selected_blocks=2,
        local_blocks=1,
        query_chunk_size=8,
    )
    positions = torch.arange(keys.size(1)).div(2, rounding_mode="floor")
    assert bool(
        (
            (first.selected_blocks < positions.view(1, -1, 1, 1))
            | (first.selected_blocks < 0)
        ).all()
    )
    assert first.workspace_bytes == doubled.workspace_bytes
    assert first.search_rows > 0
    assert first.addresses_probed > 0
    assert index.overflow_count == 0
