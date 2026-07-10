from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MonodraticConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int = 4
    block_size: int = 4
    n_selected_blocks: int = 2
    local_blocks: int = 1
    phi_routing_dim: int = 16
    phi_subspaces: int = 2
    phi_codes: int = 4
    phi_probes: int = 4
    phi_bucket_capacity: int = 64
    phi_query_chunk_size: int = 128
    mlp_hidden_dim: int = 0
    norm_eps: float = 1e-5
    attention_bias: bool = False
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        integer_fields = (
            "vocab_size",
            "d_model",
            "n_layers",
            "n_heads",
            "block_size",
            "phi_routing_dim",
            "phi_subspaces",
            "phi_codes",
            "phi_probes",
            "phi_bucket_capacity",
            "phi_query_chunk_size",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_selected_blocks < 0 or self.local_blocks < 1:
            raise ValueError("n_selected_blocks must be non-negative and local_blocks positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("attention head dimension must be even")
        if self.phi_routing_dim % self.phi_subspaces:
            raise ValueError("phi_routing_dim must be divisible by phi_subspaces")
        if self.phi_codes < 2:
            raise ValueError("phi_codes must be at least two")
        if self.phi_probes > self.phi_codes**self.phi_subspaces:
            raise ValueError("phi_probes exceeds the address space")
        if self.mlp_hidden_dim < 0:
            raise ValueError("mlp_hidden_dim must be non-negative")
        if self.norm_eps <= 0:
            raise ValueError("norm_eps must be positive")


@dataclass(frozen=True)
class PHIPackedIndex:
    postings: Tensor
    block_features: Tensor
    block_addresses: Tensor
    block_size: int
    indexed_tokens: int
    overflow_count: int
    max_bucket_load: int


@dataclass(frozen=True)
class PHISearchOutput:
    selected_blocks: Tensor
    addresses_probed: int
    postings_read: int
    posting_slots_materialized: int
    candidate_blocks: int
    search_rows: int
    bypass_rows: int
    workspace_bytes: int


@dataclass(frozen=True)
class MonodraticMixerOutput:
    mixed: Tensor
    router_loss: Tensor | None
    telemetry: dict[str, Tensor | int]


@dataclass(frozen=True)
class MonodraticModelOutput:
    logits: Tensor
    loss: Tensor | None
    router_loss: Tensor | None
    telemetry: tuple[dict[str, Tensor | int], ...]


def normalize_codebooks(codebooks: Tensor) -> Tensor:
    if codebooks.ndim != 3:
        raise ValueError("codebooks must have shape subspaces, codes, subdimension")
    return F.normalize(codebooks.float(), dim=-1)


def assign_addresses(features: Tensor, codebooks: Tensor) -> Tensor:
    if features.ndim < 2:
        raise ValueError("features must have at least two dimensions")
    normalized = normalize_codebooks(codebooks)
    subspaces, codes, subdimension = normalized.shape
    if features.size(-1) != subspaces * subdimension:
        raise ValueError("feature width does not match codebooks")
    pieces = F.normalize(
        features.float().reshape(*features.shape[:-1], subspaces, subdimension),
        dim=-1,
    )
    assignments = torch.einsum("...md,mcd->...mc", pieces, normalized).argmax(dim=-1)
    addresses = torch.zeros_like(assignments[..., 0])
    for subspace in range(subspaces):
        addresses = addresses * codes + assignments[..., subspace]
    return addresses


def probe_addresses(features: Tensor, codebooks: Tensor, probes: int) -> Tensor:
    normalized = normalize_codebooks(codebooks)
    subspaces, codes, subdimension = normalized.shape
    address_space = codes**subspaces
    if probes <= 0 or probes > address_space:
        raise ValueError("probes must fit in the address space")
    if features.size(-1) != subspaces * subdimension:
        raise ValueError("feature width does not match codebooks")
    prefix = features.shape[:-1]
    pieces = F.normalize(
        features.float().reshape(-1, subspaces, subdimension), dim=-1
    )
    scores = torch.einsum("nmd,mcd->nmc", pieces, normalized)
    beam_scores = scores.new_zeros((scores.size(0), 1))
    beam_addresses = torch.zeros(
        scores.size(0), 1, dtype=torch.long, device=scores.device
    )
    for subspace in range(subspaces):
        expanded = beam_scores.unsqueeze(-1) + scores[:, subspace].unsqueeze(1)
        width = min(probes, expanded.size(1) * codes)
        beam_scores, indexes = expanded.flatten(1).topk(width, dim=-1)
        parent = indexes.div(codes, rounding_mode="floor")
        code = indexes.remainder(codes)
        beam_addresses = beam_addresses.gather(1, parent) * codes + code
    return beam_addresses.reshape(*prefix, probes)


def build_packed_index(
    key_features: Tensor,
    codebooks: Tensor,
    *,
    block_size: int,
    bucket_capacity: int,
) -> PHIPackedIndex:
    if key_features.ndim != 3:
        raise ValueError("key_features must have shape batch, time, routing dimension")
    if block_size <= 0 or bucket_capacity <= 0:
        raise ValueError("block_size and bucket_capacity must be positive")
    batch, tokens, width = key_features.shape
    complete_tokens = tokens // block_size * block_size
    blocks = complete_tokens // block_size
    if blocks:
        block_features = F.normalize(
            key_features[:, :complete_tokens].reshape(batch, blocks, block_size, width).mean(dim=2),
            dim=-1,
        )
        addresses = assign_addresses(block_features, codebooks)
    else:
        block_features = key_features.new_empty((batch, 0, width))
        addresses = torch.empty((batch, 0), dtype=torch.long, device=key_features.device)
    address_space = codebooks.size(1) ** codebooks.size(0)
    postings = torch.full(
        (batch, address_space, bucket_capacity),
        -1,
        dtype=torch.long,
        device=key_features.device,
    )
    overflow = 0
    max_load = 0
    for row in range(batch):
        counts = torch.bincount(addresses[row], minlength=address_space)
        if counts.numel():
            max_load = max(max_load, int(counts.max()))
            overflow += int((counts - bucket_capacity).clamp_min(0).sum())
        for address in range(address_space):
            ids = torch.nonzero(addresses[row] == address, as_tuple=False).flatten()
            kept = ids[:bucket_capacity]
            postings[row, address, : kept.numel()] = kept
    return PHIPackedIndex(
        postings=postings,
        block_features=block_features,
        block_addresses=addresses,
        block_size=block_size,
        indexed_tokens=complete_tokens,
        overflow_count=overflow,
        max_bucket_load=max_load,
    )


def search_packed_index(
    query_features: Tensor,
    codebooks: Tensor,
    index: PHIPackedIndex,
    *,
    probes: int,
    selected_blocks: int,
    local_blocks: int,
    query_chunk_size: int,
) -> PHISearchOutput:
    if query_features.ndim != 4:
        raise ValueError("query_features must have shape batch, time, groups, routing dimension")
    if selected_blocks < 0 or local_blocks < 1 or query_chunk_size <= 0:
        raise ValueError("invalid search geometry")
    batch, tokens, groups, _ = query_features.shape
    if index.postings.size(0) != batch:
        raise ValueError("query batch and index batch differ")
    if selected_blocks == 0:
        empty = torch.empty(
            batch, tokens, groups, 0, dtype=torch.long, device=query_features.device
        )
        return PHISearchOutput(empty, 0, 0, 0, 0, 0, batch * tokens * groups, 0)
    all_selected = []
    addresses_probed = 0
    postings_read = 0
    posting_slots_materialized = 0
    candidate_blocks = 0
    search_rows = 0
    bypass_rows = 0
    peak_workspace = 0
    capacity = index.postings.size(-1)
    for start in range(0, tokens, query_chunk_size):
        stop = min(tokens, start + query_chunk_size)
        query = query_features[:, start:stop]
        addresses = probe_addresses(query, codebooks, probes)
        rows = stop - start
        batch_ids = torch.arange(batch, device=query.device).view(batch, 1, 1, 1)
        candidates = index.postings[
            batch_ids.expand(batch, rows, groups, probes), addresses
        ].reshape(batch, rows, groups, probes * capacity)
        posting_slots_materialized += candidates.numel()
        query_positions = torch.arange(start, stop, device=query.device)
        remote_limits = (
            query_positions.div(index.block_size, rounding_mode="floor")
            - local_blocks
            + 1
        ).clamp_min(0)
        valid = (candidates >= 0) & (
            candidates < remote_limits.view(1, rows, 1, 1)
        )
        safe = candidates.clamp_min(0)
        feature_index = safe.reshape(batch, -1).unsqueeze(-1).expand(
            batch, safe[0].numel(), index.block_features.size(-1)
        )
        candidate_features = index.block_features.gather(1, feature_index).reshape(
            batch, rows, groups, probes * capacity, -1
        )
        scores = torch.einsum("bqgd,bqgcd->bqgc", query.float(), candidate_features.float())
        scores = scores.masked_fill(~valid, float("-inf"))
        width = min(selected_blocks, scores.size(-1))
        ranked_scores, ranked_slots = scores.topk(width, dim=-1)
        selected = candidates.gather(-1, ranked_slots)
        selected = selected.masked_fill(~torch.isfinite(ranked_scores), -1)
        if width < selected_blocks:
            selected = F.pad(selected, (0, selected_blocks - width), value=-1)
        for offset, limit in enumerate(remote_limits.tolist()):
            if limit <= selected_blocks:
                canonical = torch.arange(limit, device=query.device)
                selected[:, offset, :, :] = -1
                if limit:
                    selected[:, offset, :, :limit] = canonical.view(1, 1, limit)
                bypass_rows += batch * groups
            else:
                search_rows += batch * groups
                addresses_probed += batch * groups * probes
                postings_read += int(valid[:, offset].sum())
                candidate_blocks += int(valid[:, offset].sum())
        all_selected.append(selected)
        peak_workspace = max(
            peak_workspace,
            candidates.numel() * candidates.element_size()
            + scores.numel() * scores.element_size()
            + candidate_features.numel() * candidate_features.element_size(),
        )
    return PHISearchOutput(
        selected_blocks=torch.cat(all_selected, dim=1),
        addresses_probed=addresses_probed,
        postings_read=postings_read,
        posting_slots_materialized=posting_slots_materialized,
        candidate_blocks=candidate_blocks,
        search_rows=search_rows,
        bypass_rows=bypass_rows,
        workspace_bytes=peak_workspace,
    )


class ProductHashRouter(nn.Module):
    def __init__(self, input_dim: int, routing_dim: int, subspaces: int, codes: int) -> None:
        super().__init__()
        self.query_projection = nn.Linear(input_dim, routing_dim, bias=False)
        self.key_projection = nn.Linear(input_dim, routing_dim, bias=False)
        self.codebooks = nn.Parameter(torch.randn(subspaces, codes, routing_dim // subspaces))

    def query_features(self, query: Tensor) -> Tensor:
        return F.normalize(self.query_projection(query), dim=-1).unsqueeze(2)

    def key_features(self, key: Tensor) -> Tensor:
        return F.normalize(self.key_projection(key), dim=-1)

    def normalized_codebooks(self) -> Tensor:
        return normalize_codebooks(self.codebooks)


def _block_ids_for_attention(
    remote: Tensor,
    tokens: int,
    block_size: int,
    local_blocks: int,
) -> Tensor:
    batch, _, groups, remote_width = remote.shape
    local_width = local_blocks
    positions = torch.arange(tokens, device=remote.device)
    query_blocks = positions.div(block_size, rounding_mode="floor")
    local = torch.stack(
        [query_blocks - offset for offset in range(local_width)], dim=-1
    ).clamp_min(0)
    local = local.view(1, tokens, 1, local_width).expand(batch, tokens, groups, local_width)
    return torch.cat((remote, local), dim=-1)


def _force_remote_blocks(
    remote: Tensor,
    forced_blocks: Tensor,
    *,
    block_size: int,
    local_blocks: int,
) -> Tensor:
    if forced_blocks.shape != remote.shape[:2]:
        raise ValueError("forced_blocks must have shape batch, time")
    if forced_blocks.dtype != torch.long:
        raise ValueError("forced_blocks must have dtype torch.long")
    forced_blocks = forced_blocks.to(device=remote.device)
    if bool((forced_blocks < -1).any()):
        raise ValueError("forced_blocks values must be -1 or non-negative")
    active = forced_blocks >= 0
    if not bool(active.any()):
        return remote
    if remote.size(-1) == 0:
        raise ValueError("forced blocks require a positive remote width")
    positions = torch.arange(remote.size(1), device=remote.device)
    limits = (
        positions.div(block_size, rounding_mode="floor") - local_blocks + 1
    ).clamp_min(0)
    if bool((active & (forced_blocks >= limits.view(1, -1))).any()):
        raise ValueError("forced block is not remotely causal for its query")
    forced = forced_blocks.unsqueeze(-1).expand(
        remote.size(0), remote.size(1), remote.size(2)
    )
    updated = remote.clone()
    already_selected = (updated == forced.unsqueeze(-1)).any(dim=-1)
    replace = active.unsqueeze(-1) & ~already_selected
    updated[..., -1] = torch.where(replace, forced, updated[..., -1])
    return updated


def selected_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    *,
    block_size: int,
) -> Tensor:
    batch, heads, tokens, dimension = query.shape
    groups = selected_blocks.size(2)
    if groups != 1:
        raise ValueError("the public reference currently supports one route group")
    outputs = []
    offsets = torch.arange(block_size, device=query.device)
    for row in range(batch):
        time_outputs = []
        for position in range(tokens):
            blocks = selected_blocks[row, position, 0]
            blocks = torch.unique(blocks[blocks >= 0])
            indexes = (blocks[:, None] * block_size + offsets[None, :]).flatten()
            indexes = torch.unique(indexes[(indexes <= position) & (indexes < tokens)])
            scores = torch.einsum(
                "hd,hsd->hs", query[row, :, position].float(), key[row, :, indexes].float()
            ) / math.sqrt(dimension)
            weights = torch.softmax(scores, dim=-1).to(value.dtype)
            time_outputs.append(torch.einsum("hs,hsd->hd", weights, value[row, :, indexes]))
        outputs.append(torch.stack(time_outputs, dim=1))
    return torch.stack(outputs)


def dense_selected_mask_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    *,
    block_size: int,
) -> Tensor:
    batch, heads, tokens, dimension = query.shape
    positions = torch.arange(tokens, device=query.device)
    token_blocks = positions.div(block_size, rounding_mode="floor")
    allowed = (
        selected_blocks[..., None] == token_blocks.view(1, 1, 1, 1, tokens)
    ).any(dim=-2)[:, :, 0]
    allowed &= positions.view(1, 1, tokens) <= positions.view(1, tokens, 1)
    logits = torch.einsum("bhtd,bhsd->bhts", query.float(), key.float()) / math.sqrt(dimension)
    weights = torch.softmax(logits.masked_fill(~allowed[:, None], float("-inf")), dim=-1)
    return torch.einsum("bhts,bhsd->bhtd", weights.to(value.dtype), value)


class SparseAttention(nn.Module):
    def __init__(self, config: MonodraticConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=config.attention_bias)
        self.out = nn.Linear(config.d_model, config.d_model, bias=config.attention_bias)
        self.router = ProductHashRouter(
            config.d_model,
            config.phi_routing_dim,
            config.phi_subspaces,
            config.phi_codes,
        )

    def _rope(self, tensor: Tensor) -> Tensor:
        tokens = tensor.size(2)
        half = tensor.size(-1) // 2
        frequency = torch.arange(half, device=tensor.device, dtype=torch.float32) / half
        inverse = 1.0 / (10000.0**frequency)
        angles = torch.outer(torch.arange(tokens, device=tensor.device).float(), inverse)
        cosine = angles.cos().view(1, 1, tokens, half).to(tensor.dtype)
        sine = angles.sin().view(1, 1, tokens, half).to(tensor.dtype)
        first, second = tensor.chunk(2, dim=-1)
        return torch.cat((first * cosine - second * sine, second * cosine + first * sine), dim=-1)

    def _router_loss(self, query: Tensor, key: Tensor, query_route: Tensor, key_route: Tensor) -> Tensor:
        losses = []
        tokens = query.size(2)
        for position in range(tokens):
            query_block = position // self.config.block_size
            remote_limit = max(0, query_block - self.config.local_blocks + 1)
            if remote_limit == 0:
                continue
            remote_tokens = remote_limit * self.config.block_size
            teacher_logits = torch.einsum(
                "bhd,bhsd->bhs",
                query[:, :, position].detach().float(),
                key[:, :, :remote_tokens].detach().float(),
            ).mean(dim=1)
            teacher = torch.softmax(teacher_logits, dim=-1).reshape(
                query.size(0), remote_limit, self.config.block_size
            ).sum(dim=-1)
            blocks = key_route[:, :remote_tokens].reshape(
                query.size(0), remote_limit, self.config.block_size, -1
            ).mean(dim=2)
            logits = torch.einsum("bd,bnd->bn", query_route[:, position, 0], blocks)
            losses.append(-(teacher * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean())
        return torch.stack(losses).mean() if losses else query_route.sum() * 0

    def forward(
        self,
        x: Tensor,
        *,
        return_aux: bool,
        forced_blocks: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Tensor | int]]:
        batch, tokens, width = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.config.n_heads, self.head_dim)
        query = self._rope(qkv[:, :, 0].transpose(1, 2))
        key = self._rope(qkv[:, :, 1].transpose(1, 2))
        value = qkv[:, :, 2].transpose(1, 2)
        query_input = query.transpose(1, 2).reshape(batch, tokens, width)
        key_input = key.transpose(1, 2).reshape(batch, tokens, width)
        query_route = self.router.query_features(query_input)
        key_route = self.router.key_features(key_input)
        index = build_packed_index(
            key_route,
            self.router.normalized_codebooks(),
            block_size=self.config.block_size,
            bucket_capacity=self.config.phi_bucket_capacity,
        )
        search = search_packed_index(
            query_route,
            self.router.normalized_codebooks(),
            index,
            probes=self.config.phi_probes,
            selected_blocks=self.config.n_selected_blocks,
            local_blocks=self.config.local_blocks,
            query_chunk_size=self.config.phi_query_chunk_size,
        )
        remote = search.selected_blocks
        if forced_blocks is not None:
            remote = _force_remote_blocks(
                remote,
                forced_blocks,
                block_size=self.config.block_size,
                local_blocks=self.config.local_blocks,
            )
        selected = _block_ids_for_attention(
            remote,
            tokens,
            self.config.block_size,
            self.config.local_blocks,
        )
        attended = selected_attention(
            query, key, value, selected, block_size=self.config.block_size
        )
        mixed = self.out(attended.transpose(1, 2).reshape(batch, tokens, width))
        router_loss = self._router_loss(query, key, query_route, key_route) if return_aux else None
        telemetry: dict[str, Tensor | int] = {
            "selected_blocks": selected,
            "addresses_probed": search.addresses_probed,
            "postings_read": search.postings_read,
            "valid_posting_entries": search.postings_read,
            "posting_slots_materialized": search.posting_slots_materialized,
            "candidate_blocks": search.candidate_blocks,
            "search_rows": search.search_rows,
            "bypass_rows": search.bypass_rows,
            "overflow_count": index.overflow_count,
            "max_bucket_load": index.max_bucket_load,
            "workspace_bytes": search.workspace_bytes,
            "query": query,
            "key": key,
            "value": value,
        }
        return mixed, router_loss, telemetry


class MonodraticPHIMixer(nn.Module):
    def __init__(self, config: MonodraticConfig) -> None:
        super().__init__()
        self.config = config
        self.attention = SparseAttention(config)

    def forward(
        self,
        x: Tensor,
        *,
        return_aux: bool = False,
        forced_blocks: Tensor | None = None,
    ) -> Tensor | MonodraticMixerOutput:
        if x.ndim != 3 or x.size(-1) != self.config.d_model:
            raise ValueError("x must have shape batch, time, d_model")
        mixed, router_loss, telemetry = self.attention(
            x,
            return_aux=return_aux,
            forced_blocks=forced_blocks,
        )
        if return_aux:
            return MonodraticMixerOutput(mixed, router_loss, telemetry)
        return mixed


class RMSNorm(nn.Module):
    def __init__(self, width: int, epsilon: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.epsilon)
        return x * scale.to(x.dtype) * self.weight


class Block(nn.Module):
    def __init__(self, config: MonodraticConfig) -> None:
        super().__init__()
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.mixer = MonodraticPHIMixer(config)
        hidden = config.mlp_hidden_dim or 4 * config.d_model
        self.post_norm = RMSNorm(config.d_model, config.norm_eps)
        self.gate = nn.Linear(config.d_model, hidden, bias=False)
        self.up = nn.Linear(config.d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, config.d_model, bias=False)

    def forward(
        self,
        x: Tensor,
        *,
        return_aux: bool,
        forced_blocks: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Tensor | int]]:
        mixed = self.mixer(
            self.norm(x),
            return_aux=return_aux,
            forced_blocks=forced_blocks,
        )
        if isinstance(mixed, MonodraticMixerOutput):
            delta = mixed.mixed
            router_loss = mixed.router_loss
            telemetry = mixed.telemetry
        else:
            delta = mixed
            router_loss = None
            telemetry = {}
        x = x + delta
        normalized = self.post_norm(x)
        x = x + self.down(F.silu(self.gate(normalized)) * self.up(normalized))
        return x, router_loss, telemetry


class MonodraticModel(nn.Module):
    def __init__(self, config: MonodraticConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.head = None if config.tie_embeddings else nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: Tensor,
        *,
        targets: Tensor | None = None,
        return_aux: bool = False,
        forced_blocks: Tensor | None = None,
    ) -> MonodraticModelOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape batch, time")
        x = self.embedding(input_ids)
        losses = []
        telemetry = []
        for block in self.blocks:
            x, router_loss, layer_telemetry = block(
                x,
                return_aux=return_aux,
                forced_blocks=forced_blocks,
            )
            if router_loss is not None:
                losses.append(router_loss)
            if return_aux:
                telemetry.append(layer_telemetry)
        hidden = self.norm(x)
        logits = F.linear(hidden, self.embedding.weight) if self.head is None else self.head(hidden)
        loss = None
        if targets is not None:
            mask = targets != -100
            if not bool(mask.any()):
                raise ValueError("targets contain no supervised positions")
            loss = F.cross_entropy(logits[mask], targets[mask])
        return MonodraticModelOutput(
            logits=logits,
            loss=loss,
            router_loss=torch.stack(losses).mean() if losses else None,
            telemetry=tuple(telemetry),
        )


def monodratic_phi_preset(
    d_model: int,
    n_heads: int,
    *,
    vocab_size: int = 1,
    n_layers: int = 1,
    **overrides: object,
) -> MonodraticConfig:
    values: dict[str, object] = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "block_size": 64,
        "n_selected_blocks": 8,
        "local_blocks": 1,
        "phi_routing_dim": 16,
        "phi_subspaces": 2,
        "phi_codes": 4,
        "phi_probes": 4,
        "phi_bucket_capacity": 64,
    }
    values.update(overrides)
    return MonodraticConfig(**values)
