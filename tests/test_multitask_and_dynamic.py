"""Tests for multi-task sentinel monitoring, dynamic sentinel updates, and targeted replay (CPU)."""

import torch
import torch.nn as nn

from geometric_sentinel import (
    AdaptiveController,
    ControllerConfig,
    ControllerState,
    RiskConfig,
    Sentinel,
    SentinelConfig,
)


def test_multitask_registration_and_targeted_replay():
    torch.manual_seed(0)
    # Two disjoint input subspaces feeding a shared hidden layer
    model = nn.Sequential(nn.Linear(16, 24), nn.ReLU(), nn.Linear(24, 4))
    sentinel = Sentinel(
        model,
        config=SentinelConfig(layers=[0], grouping="clustered", num_clusters=2, sentinel_count=16),
        layer_modules={0: model[0]},
    )

    task_a_x = torch.zeros(12, 16)
    task_a_x[:, :8] = torch.randn(12, 8)
    task_b_x = torch.zeros(12, 16)
    task_b_x[:, 8:] = torch.randn(12, 8)

    sentinel.register_task("task_a", task_a_x, noise_passes=0)
    sentinel.register_task("task_b", task_b_x, noise_passes=0)
    assert sentinel.list_tasks() == ["task_a", "task_b"]

    # Corrupt only the weights connected to task_a (cols 0..8)
    with torch.no_grad():
        model[0].weight[:, :8].add_(1.5 * torch.randn_like(model[0].weight[:, :8]))

    all_metrics = sentinel.probe_all()
    assert all_metrics["task_a"][0].drift_subspace > all_metrics["task_b"][0].drift_subspace

    agg, _ = sentinel.probe()
    assert sentinel.last_worst_task == "task_a"
    assert agg.drift_subspace == all_metrics["task_a"][0].drift_subspace

    controller = AdaptiveController(
        sentinel=sentinel,
        replay_dataset={
            "task_a": [("a", i) for i in range(6)],
            "task_b": [("b", i) for i in range(6)],
        },
        config=ControllerConfig(monitoring_interval=1, rehearsal_windows=1, cooldown_windows=0),
        risk_config=RiskConfig(calibration_mode="fixed", tau_subspace=0.05, tau_mei=1.5),
    )
    report = controller.audit()
    assert report.state == ControllerState.REHEARSE
    assert report.worst_task == "task_a"
    assert set(report.task_metrics.keys()) == {"task_a", "task_b"}

    # sample_replay should target the worst task ("task_a")
    sampled = controller.sample_replay(3)
    assert all(item[0] == "a" for item in sampled)

    sentinel.remove_task("task_b")
    assert sentinel.list_tasks() == ["task_a"]


def test_dynamic_sentinel_updates_modes():
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 4))
    sentinel = Sentinel(
        model,
        config=SentinelConfig(layers=[0], grouping="subspace_only", sentinel_count=8),
        layer_modules={0: model[0]},
    )

    init_x = torch.randn(6, 8)
    sentinel.calibrate(init_x, noise_passes=0)
    assert len(sentinel.tasks["default"].raw_items) == 6

    # Append capped at sentinel_count=8
    sentinel.update_sentinels(torch.randn(4, 8), mode="append")
    assert len(sentinel.tasks["default"].raw_items) == 8

    # Reservoir update keeps size capped at 8
    sentinel.update_sentinels(torch.randn(5, 8), mode="reservoir")
    assert len(sentinel.tasks["default"].raw_items) == 8

    # Replace swaps pool cleanly
    sentinel.update_sentinels(torch.randn(5, 8), mode="replace")
    assert len(sentinel.tasks["default"].raw_items) == 5
    m, _ = sentinel.probe()
    assert m.drift_subspace < 1e-5
