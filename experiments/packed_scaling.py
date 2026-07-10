from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from monodratic import build_packed_index, normalize_codebooks, search_packed_index


@dataclass(frozen=True)
class ScalingConfig:
    lengths: tuple[int, ...] = (4096, 8192, 16384, 32768)
    block_size: int = 16
    routing_dim: int = 16
    subspaces: int = 2
    codes: int = 16
    probes: int = 8
    selected_blocks: int = 8
    local_blocks: int = 1
    bucket_capacity: int = 64
    query_chunk_size: int = 128
    warmups: int = 1
    repetitions: int = 3
    seed: int = 19


def inputs(config: ScalingConfig, length: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(config.seed)
    codebooks = normalize_codebooks(
        torch.randn(
            config.subspaces,
            config.codes,
            config.routing_dim // config.subspaces,
            generator=generator,
        )
    )
    blocks = length // config.block_size
    addresses = torch.arange(blocks).remainder(config.codes**config.subspaces)
    codes = []
    remainder = addresses
    for _ in range(config.subspaces):
        codes.append(remainder.remainder(config.codes))
        remainder = remainder.div(config.codes, rounding_mode="floor")
    codes.reverse()
    block_features = torch.cat(
        [codebooks[subspace, codes[subspace]] for subspace in range(config.subspaces)],
        dim=-1,
    )
    keys = block_features.repeat_interleave(config.block_size, dim=0).unsqueeze(0)
    queries = torch.randn(1, length, 1, config.routing_dim, generator=generator)
    return keys, queries, codebooks


def measure(config: ScalingConfig, length: int) -> dict[str, object]:
    keys, queries, codebooks = inputs(config, length)

    def execute() -> tuple[object, object]:
        index = build_packed_index(
            keys,
            codebooks,
            block_size=config.block_size,
            bucket_capacity=config.bucket_capacity,
        )
        search = search_packed_index(
            queries,
            codebooks,
            index,
            probes=config.probes,
            selected_blocks=config.selected_blocks,
            local_blocks=config.local_blocks,
            query_chunk_size=config.query_chunk_size,
        )
        return index, search

    for _ in range(config.warmups):
        execute()
    timings = []
    output = None
    for _ in range(config.repetitions):
        started = time.perf_counter()
        output = execute()
        timings.append(time.perf_counter() - started)
    index, search = output
    selected = search.selected_blocks
    positions = torch.arange(length).div(config.block_size, rounding_mode="floor")
    causal = bool(
        ((selected < positions.view(1, length, 1, 1)) | (selected < 0)).all()
    )
    return {
        "tokens": length,
        "median_seconds": statistics.median(timings),
        "minimum_seconds": min(timings),
        "maximum_seconds": max(timings),
        "overflow_count": index.overflow_count,
        "max_bucket_load": index.max_bucket_load,
        "addresses_probed": search.addresses_probed,
        "valid_posting_entries": search.postings_read,
        "posting_slots_materialized": search.posting_slots_materialized,
        "search_rows": search.search_rows,
        "workspace_bytes": search.workspace_bytes,
        "causal": causal,
    }


def run(config: ScalingConfig) -> dict[str, object]:
    torch.set_num_threads(4)
    rows = [measure(config, length) for length in config.lengths]
    x = torch.tensor([math.log(row["tokens"]) for row in rows])
    y = torch.tensor([math.log(row["median_seconds"]) for row in rows])
    exponent = float(((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum())
    workspace_constant = len({row["workspace_bytes"] for row in rows}) == 1
    passed = (
        exponent <= 1.25
        and workspace_constant
        and all(row["overflow_count"] == 0 for row in rows)
        and all(row["causal"] for row in rows)
        and all(row["search_rows"] > 0 for row in rows)
    )
    return {
        "config": asdict(config),
        "input_distribution": "round_robin_balanced_addresses",
        "rows": rows,
        "fitted_exponent": exponent,
        "constant_workspace": workspace_constant,
        "pass": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    config = (
        ScalingConfig(
            lengths=(128, 256, 512),
            warmups=0,
            repetitions=1,
            probes=2,
            selected_blocks=2,
        )
        if arguments.smoke
        else ScalingConfig()
    )
    report = run(config)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(payload)
    if not arguments.smoke and not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
