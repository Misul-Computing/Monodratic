from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from monodratic import (
    MonodraticConfig,
    MonodraticModel,
    dense_selected_mask_attention,
    selected_attention,
)


@dataclass(frozen=True)
class MQARConfig:
    seeds: tuple[int, ...] = (1, 2, 3)
    vocab_size: int = 9
    pair_count: int = 4
    query_count: int = 4
    batch_size: int = 16
    evaluation_batches: int = 4
    teacher_steps: int = 300
    router_steps: int = 120
    joint_steps: int = 200
    learning_rate: float = 0.003
    router_loss_weight: float = 0.1
    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 2
    block_size: int = 2
    selected_blocks: int = 2
    local_blocks: int = 1
    routing_dim: int = 8
    subspaces: int = 1
    codes: int = 4
    probes: int = 2
    bucket_capacity: int = 16
    min_dense_donor_accuracy: float = 0.95
    min_learned_accuracy: float = 0.95
    min_forced_target_accuracy: float = 0.95
    min_control_margin: float = 0.2
    max_selected_mask_oracle_error: float = 1e-5

    @property
    def sequence_length(self) -> int:
        return 2 * self.pair_count + self.query_count


def make_batch(config: MQARConfig, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key_vocabulary = (config.vocab_size - 1) // 2
    value_vocabulary = config.vocab_size - 1 - key_vocabulary
    blank = config.vocab_size - 1
    if config.pair_count > key_vocabulary or value_vocabulary < 2:
        raise ValueError("vocabulary does not fit the task")
    inputs = torch.full(
        (config.batch_size, config.sequence_length), blank, dtype=torch.long
    )
    targets = torch.full_like(inputs, -100)
    target_blocks = torch.full_like(inputs, -1)
    for row in range(config.batch_size):
        keys = torch.randperm(key_vocabulary, generator=generator)[: config.pair_count]
        values = torch.randint(
            value_vocabulary, (config.pair_count,), generator=generator
        ) + key_vocabulary
        order = torch.randperm(config.pair_count, generator=generator)[: config.query_count]
        inputs[row, : 2 * config.pair_count : 2] = keys
        inputs[row, 1 : 2 * config.pair_count : 2] = values
        for query_index, pair_index in enumerate(order.tolist()):
            position = 2 * config.pair_count + query_index
            inputs[row, position] = keys[pair_index]
            targets[row, position] = values[pair_index]
            target_blocks[row, position] = pair_index
    return inputs, targets, target_blocks


def model_config(config: MQARConfig, selected_blocks: int) -> MonodraticConfig:
    return MonodraticConfig(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        block_size=config.block_size,
        n_selected_blocks=selected_blocks,
        local_blocks=config.local_blocks,
        phi_routing_dim=config.routing_dim,
        phi_subspaces=config.subspaces,
        phi_codes=config.codes,
        phi_probes=config.probes,
        phi_bucket_capacity=config.bucket_capacity,
        mlp_hidden_dim=4 * config.d_model,
    )


def supervised_router_loss(
    model: MonodraticModel,
    inputs: torch.Tensor,
    target_blocks: torch.Tensor,
) -> torch.Tensor:
    hidden = model.embedding(inputs)
    losses = []
    for block in model.blocks:
        normalized = block.norm(hidden)
        attention = block.mixer.attention
        batch, tokens, width = normalized.shape
        projected = attention.qkv(normalized).reshape(
            batch, tokens, 3, model.config.n_heads, attention.head_dim
        )
        query = attention._rope(projected[:, :, 0].transpose(1, 2))
        key = attention._rope(projected[:, :, 1].transpose(1, 2))
        query_route = attention.router.query_features(
            query.transpose(1, 2).reshape(batch, tokens, width)
        )[:, :, 0]
        key_route = attention.router.key_features(
            key.transpose(1, 2).reshape(batch, tokens, width)
        )
        complete_blocks = tokens // model.config.block_size
        block_features = key_route[:, : complete_blocks * model.config.block_size].reshape(
            batch,
            complete_blocks,
            model.config.block_size,
            model.config.phi_routing_dim,
        ).mean(dim=2)
        rows, positions = torch.nonzero(target_blocks >= 0, as_tuple=True)
        logits = torch.einsum(
            "nd,nbd->nb", query_route[rows, positions], block_features[rows]
        )
        losses.append(F.cross_entropy(logits, target_blocks[rows, positions]))
        hidden, _, _ = block(hidden, return_aux=False)
    return torch.stack(losses).mean()


def train(
    model: MonodraticModel,
    config: MQARConfig,
    *,
    steps: int,
    seed: int,
    router_only: bool,
    task_only: bool = False,
) -> None:
    if router_only and task_only:
        raise ValueError("router_only and task_only cannot both be true")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not router_only or ".router." in name)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        inputs, targets, target_blocks = make_batch(config, generator)
        output = model(inputs, targets=targets, return_aux=not task_only)
        if output.loss is None:
            raise RuntimeError("task loss is unavailable")
        if task_only:
            loss = output.loss
        else:
            if output.router_loss is None:
                raise RuntimeError("router loss is unavailable")
            route_loss = supervised_router_loss(model, inputs, target_blocks)
            loss = (
                route_loss
                if router_only
                else output.loss
                + config.router_loss_weight * (output.router_loss + route_loss)
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
    for parameter in model.parameters():
        parameter.requires_grad_(True)


@torch.no_grad()
def evaluate(
    model: MonodraticModel,
    config: MQARConfig,
    *,
    seed: int,
    force_target: bool = False,
) -> dict[str, object]:
    generator = torch.Generator().manual_seed(seed)
    correct = 0
    total = 0
    searched = 0
    probes = 0
    valid_posting_entries = 0
    posting_slots_materialized = 0
    overflow = 0
    oracle_error = 0.0
    layer_counts = [
        {"hit_correct": 0, "hit_wrong": 0, "miss_correct": 0, "miss_wrong": 0}
        for _ in range(config.n_layers)
    ]
    model.eval()
    for _ in range(config.evaluation_batches):
        inputs, targets, target_blocks = make_batch(config, generator)
        output = model(
            inputs,
            return_aux=True,
            forced_blocks=target_blocks if force_target else None,
        )
        mask = targets != -100
        predictions = output.logits.argmax(dim=-1)
        correct_mask = (predictions == targets) & mask
        correct += int(correct_mask.sum())
        total += int(mask.sum())
        for layer_index, layer in enumerate(output.telemetry):
            selected = layer["selected_blocks"][:, :, 0]
            hit = (
                (selected == target_blocks.unsqueeze(-1)) & mask.unsqueeze(-1)
            ).any(dim=-1)
            counts = layer_counts[layer_index]
            counts["hit_correct"] += int((hit & correct_mask).sum())
            counts["hit_wrong"] += int((hit & mask & ~correct_mask).sum())
            counts["miss_correct"] += int((~hit & correct_mask).sum())
            counts["miss_wrong"] += int((~hit & mask & ~correct_mask).sum())
        searched += sum(int(layer["search_rows"]) for layer in output.telemetry)
        probes += sum(int(layer["addresses_probed"]) for layer in output.telemetry)
        valid_posting_entries += sum(
            int(layer["valid_posting_entries"]) for layer in output.telemetry
        )
        posting_slots_materialized += sum(
            int(layer["posting_slots_materialized"]) for layer in output.telemetry
        )
        overflow += sum(int(layer["overflow_count"]) for layer in output.telemetry)
        for layer in output.telemetry:
            sparse = selected_attention(
                layer["query"],
                layer["key"],
                layer["value"],
                layer["selected_blocks"],
                block_size=config.block_size,
            )
            dense = dense_selected_mask_attention(
                layer["query"],
                layer["key"],
                layer["value"],
                layer["selected_blocks"],
                block_size=config.block_size,
            )
            oracle_error = max(oracle_error, float((sparse - dense).abs().max()))
    contingencies = []
    for layer_index, counts in enumerate(layer_counts):
        hit_total = counts["hit_correct"] + counts["hit_wrong"]
        miss_total = counts["miss_correct"] + counts["miss_wrong"]
        counted = hit_total + miss_total
        contingencies.append(
            {
                "layer": layer_index,
                **counts,
                "target_block_hits": hit_total,
                "target_block_total": counted,
                "target_block_hit_rate": hit_total / counted if counted else None,
                "accuracy_given_hit": counts["hit_correct"] / hit_total if hit_total else None,
                "accuracy_given_miss": counts["miss_correct"] / miss_total if miss_total else None,
                "conserved": counted == total,
            }
        )
    final = contingencies[-1]
    return {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
        "target_block_hits": final["target_block_hits"],
        "target_block_total": final["target_block_total"],
        "target_block_hit_rate": final["target_block_hit_rate"],
        "target_block_hit_rate_by_layer": [
            layer["target_block_hit_rate"] for layer in contingencies
        ],
        "correct_hit_contingency_by_layer": contingencies,
        "accuracy_given_hit": final["accuracy_given_hit"],
        "accuracy_given_miss": final["accuracy_given_miss"],
        "search_rows": searched,
        "addresses_probed": probes,
        "valid_posting_entries": valid_posting_entries,
        "posting_slots_materialized": posting_slots_materialized,
        "overflow_count": overflow,
        "selected_mask_oracle_max_error": oracle_error,
        "remote_selected_blocks": model.config.n_selected_blocks,
        "forced_target": force_target,
    }


def copy_nonrouter(source: MonodraticModel, target: MonodraticModel) -> None:
    target.load_state_dict(
        {
            name: value
            for name, value in source.state_dict().items()
            if ".router." not in name
        },
        strict=False,
    )


def run(config: MQARConfig) -> dict[str, object]:
    rows = []
    for seed in config.seeds:
        torch.manual_seed(seed)
        dense_donor = MonodraticModel(model_config(config, 64))
        train(
            dense_donor,
            config,
            steps=config.teacher_steps,
            seed=seed * 1000 + 1,
            router_only=False,
            task_only=True,
        )
        torch.manual_seed(seed)
        routed = MonodraticModel(model_config(config, config.selected_blocks))
        copy_nonrouter(dense_donor, routed)
        train(
            routed,
            config,
            steps=config.router_steps,
            seed=seed * 1000 + 2,
            router_only=True,
        )
        train(
            routed,
            config,
            steps=config.joint_steps,
            seed=seed * 1000 + 3,
            router_only=False,
        )
        local = MonodraticModel(model_config(config, 0))
        local.load_state_dict(routed.state_dict())
        torch.manual_seed(seed + 10000)
        untrained_router = MonodraticModel(
            model_config(config, config.selected_blocks)
        )
        copy_nonrouter(routed, untrained_router)
        all_eligible = MonodraticModel(model_config(config, 64))
        all_eligible.load_state_dict(routed.state_dict())
        evaluation_seed = seed * 1000 + 4
        dense_donor_metrics = evaluate(
            dense_donor,
            config,
            seed=evaluation_seed,
        )
        learned_metrics = evaluate(routed, config, seed=evaluation_seed)
        all_eligible_metrics = evaluate(
            all_eligible,
            config,
            seed=evaluation_seed,
        )
        forced_target_metrics = evaluate(
            routed,
            config,
            seed=evaluation_seed,
            force_target=True,
        )
        local_metrics = evaluate(local, config, seed=evaluation_seed)
        untrained_router_metrics = evaluate(
            untrained_router,
            config,
            seed=evaluation_seed,
        )
        rows.append(
            {
                "seed": seed,
                "dense_donor": dense_donor_metrics,
                "learned_r2": learned_metrics,
                "all_eligible_trained": all_eligible_metrics,
                "forced_target_r2": forced_target_metrics,
                "local_only": local_metrics,
                "untrained_router": untrained_router_metrics,
                "margin_over_local": learned_metrics["accuracy"]
                - local_metrics["accuracy"],
                "margin_over_untrained_router": learned_metrics["accuracy"]
                - untrained_router_metrics["accuracy"],
                "forced_target_gain": forced_target_metrics["accuracy"]
                - learned_metrics["accuracy"],
                "all_eligible_gain": all_eligible_metrics["accuracy"]
                - learned_metrics["accuracy"],
            }
        )
    def metric(control: str, name: str) -> list[float]:
        return [float(row[control][name]) for row in rows]

    learned_accuracies = metric("learned_r2", "accuracy")
    donor_accuracies = metric("dense_donor", "accuracy")
    all_eligible_accuracies = metric("all_eligible_trained", "accuracy")
    forced_accuracies = metric("forced_target_r2", "accuracy")
    hit_rates = metric("learned_r2", "target_block_hit_rate")
    summary = {
        "mean_dense_donor_accuracy": statistics.mean(donor_accuracies),
        "minimum_dense_donor_accuracy": min(donor_accuracies),
        "mean_learned_r2_accuracy": statistics.mean(learned_accuracies),
        "minimum_learned_r2_accuracy": min(learned_accuracies),
        "mean_all_eligible_trained_accuracy": statistics.mean(
            all_eligible_accuracies
        ),
        "minimum_all_eligible_trained_accuracy": min(all_eligible_accuracies),
        "mean_forced_target_r2_accuracy": statistics.mean(forced_accuracies),
        "minimum_forced_target_r2_accuracy": min(forced_accuracies),
        "mean_target_block_hit_rate": statistics.mean(hit_rates),
        "minimum_target_block_hit_rate": min(hit_rates),
        "mean_forced_target_gain": statistics.mean(
            float(row["forced_target_gain"]) for row in rows
        ),
        "mean_all_eligible_gain": statistics.mean(
            float(row["all_eligible_gain"]) for row in rows
        ),
        "minimum_margin_over_local": min(row["margin_over_local"] for row in rows),
        "minimum_margin_over_untrained_router": min(
            row["margin_over_untrained_router"] for row in rows
        ),
        "maximum_selected_mask_oracle_error": max(
            row["learned_r2"]["selected_mask_oracle_max_error"] for row in rows
        ),
        "zero_overflow": all(
            row[control]["overflow_count"] == 0
            for row in rows
            for control in (
                "dense_donor",
                "learned_r2",
                "all_eligible_trained",
                "forced_target_r2",
                "local_only",
                "untrained_router",
            )
        ),
        "non_bypass": all(
            row["learned_r2"]["search_rows"] > 0
            and row["learned_r2"]["addresses_probed"] > 0
            and row["learned_r2"]["valid_posting_entries"] > 0
            and row["learned_r2"]["posting_slots_materialized"]
            >= row["learned_r2"]["valid_posting_entries"]
            for row in rows
        ),
        "contingencies_conserved": all(
            layer["conserved"]
            for row in rows
            for control in (
                "dense_donor",
                "learned_r2",
                "all_eligible_trained",
                "forced_target_r2",
                "local_only",
                "untrained_router",
            )
            for layer in row[control]["correct_hit_contingency_by_layer"]
        ),
        "forced_target_complete": all(
            rate == 1.0
            for row in rows
            for rate in row["forced_target_r2"]["target_block_hit_rate_by_layer"]
        ),
    }
    pooled = {}
    for control in (
        "dense_donor",
        "learned_r2",
        "all_eligible_trained",
        "forced_target_r2",
        "local_only",
        "untrained_router",
    ):
        control_correct = sum(int(row[control]["correct"]) for row in rows)
        control_total = sum(int(row[control]["total"]) for row in rows)
        pooled[control] = {
            "correct": control_correct,
            "total": control_total,
            "accuracy": control_correct / control_total,
        }
    acceptance = {
        "dense_donor_accuracy": summary["minimum_dense_donor_accuracy"]
        >= config.min_dense_donor_accuracy,
        "learned_accuracy": summary["minimum_learned_r2_accuracy"]
        >= config.min_learned_accuracy,
        "forced_target_accuracy": summary["minimum_forced_target_r2_accuracy"]
        >= config.min_forced_target_accuracy,
        "local_margin": summary["minimum_margin_over_local"]
        >= config.min_control_margin,
        "untrained_router_margin": summary[
            "minimum_margin_over_untrained_router"
        ]
        >= config.min_control_margin,
        "selected_mask_oracle": summary["maximum_selected_mask_oracle_error"]
        <= config.max_selected_mask_oracle_error,
        "zero_overflow": summary["zero_overflow"],
        "non_bypass": summary["non_bypass"],
        "contingencies_conserved": summary["contingencies_conserved"],
        "forced_target_complete": summary["forced_target_complete"],
        "forced_target_width": all(
            row["forced_target_r2"]["remote_selected_blocks"]
            == config.selected_blocks
            for row in rows
        ),
    }
    report_config = {
        **asdict(config),
        "sequence_length": config.sequence_length,
        "maximum_remote_eligible_blocks": (
            (config.sequence_length - 1) // config.block_size
            - config.local_blocks
            + 1
        ),
        "evaluation_query_targets_per_seed": (
            config.batch_size * config.evaluation_batches * config.query_count
        ),
        "dense_donor_training_query_targets_per_seed": (
            config.teacher_steps * config.batch_size * config.query_count
        ),
        "router_only_training_query_targets_per_seed": (
            config.router_steps * config.batch_size * config.query_count
        ),
        "joint_training_query_targets_per_seed": (
            config.joint_steps * config.batch_size * config.query_count
        ),
    }
    return {
        "config": report_config,
        "rows": rows,
        "pooled": pooled,
        "summary": summary,
        "acceptance": acceptance,
        "pass": all(acceptance.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    config = (
        MQARConfig(
            seeds=(1,),
            batch_size=4,
            evaluation_batches=1,
            teacher_steps=4,
            router_steps=4,
            joint_steps=4,
            d_model=16,
            n_layers=1,
        )
        if arguments.smoke
        else MQARConfig()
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
