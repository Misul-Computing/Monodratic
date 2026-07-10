import json
import sys

import torch

from experiments.packed_scaling import ScalingConfig, run as run_scaling
from experiments.phi_mqar import (
    MQARConfig,
    main as mqar_main,
    make_batch,
    model_config,
    run as run_mqar,
)
from monodratic import MonodraticModel


def test_mqar_defaults_restore_stronger_training_schedule():
    config = MQARConfig()
    assert (config.teacher_steps, config.router_steps, config.joint_steps) == (
        300,
        120,
        200,
    )


def test_mqar_smoke_learns_route_and_executes_sparse_path():
    report = run_mqar(
        MQARConfig(
            seeds=(1,),
            batch_size=8,
            evaluation_batches=1,
            teacher_steps=20,
            router_steps=10,
            joint_steps=20,
            d_model=16,
            n_layers=1,
        )
    )
    row = report["rows"][0]
    learned = row["learned_r2"]
    assert row["dense_donor"]["total"] == 32
    assert row["all_eligible_trained"]["total"] == 32
    assert row["forced_target_r2"]["total"] == 32
    assert all(
        rate == 1.0
        for rate in row["forced_target_r2"]["target_block_hit_rate_by_layer"]
    )
    assert learned["search_rows"] > 0
    assert learned["addresses_probed"] > 0
    assert learned["valid_posting_entries"] > 0
    assert learned["posting_slots_materialized"] >= learned["valid_posting_entries"]
    assert learned["overflow_count"] == 0
    assert learned["selected_mask_oracle_max_error"] <= 1e-5
    for control in (
        "dense_donor",
        "learned_r2",
        "all_eligible_trained",
        "forced_target_r2",
        "local_only",
        "untrained_router",
    ):
        metrics = row[control]
        assert metrics["correct"] <= metrics["total"]
        for layer in metrics["correct_hit_contingency_by_layer"]:
            assert layer["conserved"] is True
            assert (
                layer["hit_correct"]
                + layer["hit_wrong"]
                + layer["miss_correct"]
                + layer["miss_wrong"]
                == metrics["total"]
            )
    assert set(report["acceptance"]) == {
        "contingencies_conserved",
        "dense_donor_accuracy",
        "forced_target_accuracy",
        "forced_target_complete",
        "forced_target_width",
        "learned_accuracy",
        "local_margin",
        "non_bypass",
        "selected_mask_oracle",
        "untrained_router_margin",
        "zero_overflow",
    }
    assert report["pooled"]["learned_r2"]["total"] == 32


def test_forced_target_replaces_one_remote_slot_at_constant_width():
    config = MQARConfig(
        seeds=(1,),
        batch_size=2,
        evaluation_batches=1,
        d_model=16,
        n_layers=2,
    )
    model = MonodraticModel(model_config(config, config.selected_blocks)).eval()
    inputs, targets, target_blocks = make_batch(
        config,
        torch.Generator().manual_seed(17),
    )
    with torch.no_grad():
        output = model(
            inputs,
            return_aux=True,
            forced_blocks=target_blocks,
        )
    mask = targets != -100
    for layer in output.telemetry:
        selected = layer["selected_blocks"][:, :, 0]
        assert selected.size(-1) == config.selected_blocks + config.local_blocks
        hit = (
            (selected == target_blocks.unsqueeze(-1)) & mask.unsqueeze(-1)
        ).any(dim=-1)
        assert bool(hit[mask].all())


def test_mqar_cli_writes_exact_json_report(tmp_path, monkeypatch):
    output = tmp_path / "mqar.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["phi_mqar.py", "--smoke", "--output", str(output)],
    )
    mqar_main()
    report = json.loads(output.read_text())
    assert report["config"]["sequence_length"] == 12
    assert report["config"]["codes"] == 4
    assert report["config"]["probes"] == 2
    assert report["rows"][0]["learned_r2"]["total"] == 16


def test_packed_scaling_smoke_has_constant_workspace_and_causal_routes():
    report = run_scaling(
        ScalingConfig(
            lengths=(128, 256, 512),
            selected_blocks=2,
            probes=2,
            warmups=0,
            repetitions=1,
        )
    )
    assert report["constant_workspace"] is True
    assert all(row["causal"] for row in report["rows"])
    assert all(row["overflow_count"] == 0 for row in report["rows"])
    assert all(row["search_rows"] > 0 for row in report["rows"])
    assert all(
        row["posting_slots_materialized"] >= row["valid_posting_entries"]
        for row in report["rows"]
    )
    assert report["input_distribution"] == "round_robin_balanced_addresses"
