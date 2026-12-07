"""End-to-end tests for RiskEngine (3-way calibration), AdaptiveController FSM, and CPU continual learning."""

import json
import torch
import torch.nn as nn

from geometric_sentinel import (
    AdaptiveController,
    CalibrationMode,
    ControllerConfig,
    ControllerState,
    Policy,
    RiskConfig,
    RiskEngine,
    Sensitivity,
    Sentinel,
    SentinelConfig,
)
from geometric_sentinel.types import GeometryMetrics


def test_three_way_calibration_modes():
    # 1. Fixed mode
    r_fixed = RiskEngine(RiskConfig(calibration_mode=CalibrationMode.FIXED, tau_subspace=0.05, tau_mei=1.4))
    assert r_fixed.evaluate(GeometryMetrics(drift_subspace=0.01, mei_rel=1.0)).triggered is False
    assert r_fixed.evaluate(GeometryMetrics(drift_subspace=0.08, mei_rel=1.0)).triggered is True

    # 2. Z-score mode with sensitivity presets
    r_z = RiskEngine(RiskConfig(calibration_mode="zscore", sensitivity=Sensitivity.HIGH))
    r_z.seed_baseline({"drift_subspace": (0.01, 0.005), "mei_rel": (1.0, 0.02), "subspace_loss": (0.0, 0.005)})
    assert r_z.evaluate(GeometryMetrics(drift_subspace=0.012, mei_rel=1.01)).triggered is False
    assert r_z.evaluate(GeometryMetrics(drift_subspace=0.06, mei_rel=1.20)).triggered is True

    # 3. Percentile mode
    r_pct = RiskEngine(RiskConfig(calibration_mode="percentile", min_history=4, percentile=90.0))
    for v in (0.01, 0.012, 0.011, 0.013):
        res = r_pct.evaluate(GeometryMetrics(drift_subspace=v, mei_rel=1.0))
        assert res.triggered is False
    spike = r_pct.evaluate(GeometryMetrics(drift_subspace=0.08, mei_rel=1.2))
    assert spike.triggered is True


def test_controller_fsm_hysteresis_and_budgets(tmp_path):
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    sent_x = torch.randn(16, 8)
    sentinel = Sentinel(
        model,
        config=SentinelConfig(layers=[0], grouping="clustered", num_clusters=4, monitoring_interval=2),
        layer_modules={0: model[0]},
    )
    sentinel.calibrate(sent_x, noise_passes=0)

    transitions = []
    controller = AdaptiveController(
        sentinel=sentinel,
        replay_dataset=list(sent_x),
        config=ControllerConfig(
            monitoring_interval=2,
            rehearsal_windows=2,
            cooldown_windows=2,
            max_replay_fraction=0.5,
        ),
        risk_config=RiskConfig(calibration_mode="fixed", tau_subspace=0.02, tau_mei=1.1),
        on_state_change=lambda old, new, _rep: transitions.append((old, new)),
    )

    # Initial audit should be IDLE
    r0 = controller.audit()
    assert r0.state == ControllerState.IDLE
    assert r0.active_replay is False

    # Perturb weights enough to trigger REHEARSE
    with torch.no_grad():
        model[0].weight.add_(0.4 * torch.randn_like(model[0].weight))

    r1 = controller.audit()
    assert r1.intervention_triggered is True
    assert r1.state == ControllerState.REHEARSE
    assert r1.active_replay is True

    # Window 2 remains in REHEARSE
    r2 = controller.audit()
    assert r2.state == ControllerState.REHEARSE
    assert r2.active_replay is True

    # End of rehearsal window 2 transitions to COOL (window 1 of 2)
    r3 = controller.audit()
    assert r3.state == ControllerState.COOL
    assert r3.active_replay is False

    # Even if perturbed during cooldown, stays in COOL (window 2 of 2) and prevents chattering
    with torch.no_grad():
        model[0].weight.add_(0.4 * torch.randn_like(model[0].weight))
    r4 = controller.audit()
    assert r4.state == ControllerState.COOL
    assert r4.intervention_triggered is False

    # Cooldown completes -> back to IDLE (and perturbation may re-trigger or stay IDLE)
    r5 = controller.audit()
    assert (ControllerState.IDLE, ControllerState.REHEARSE) in transitions
    assert (ControllerState.REHEARSE, ControllerState.COOL) in transitions
    assert (ControllerState.COOL, ControllerState.IDLE) in transitions or r5.state in (
        ControllerState.IDLE,
        ControllerState.REHEARSE,
    )

    hist_path = controller.export_history(tmp_path / "history.json")
    loaded = json.loads(hist_path.read_text())
    assert len(loaded) == 6


def test_monitoring_only_never_activates_replay():
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    sent_x = torch.randn(16, 8)
    sentinel = Sentinel(model, config=SentinelConfig(layers=[0]), layer_modules={0: model[0]})
    sentinel.calibrate(sent_x, noise_passes=0)

    controller = AdaptiveController(
        sentinel=sentinel,
        policy=Policy.MONITORING_ONLY,
        risk_config=RiskConfig(calibration_mode="fixed", tau_subspace=0.001, tau_mei=1.01),
    )
    with torch.no_grad():
        model[0].weight.add_(0.5 * torch.randn_like(model[0].weight))
    report = controller.audit()
    assert report.state == ControllerState.IDLE
    assert report.active_replay is False
    assert report.intervention_triggered is False


def _make_task_data(seed: int, offset: float, n: int = 200):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 12, generator=g)
    # Linearly separable 4-class problem shifted by offset
    w = torch.randn(12, 4, generator=g)
    logits = (x + offset) @ w
    y = logits.argmax(dim=-1)
    return x, y


def _train_toy_continual(use_adaptive_replay: bool) -> float:
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))
    loss_fn = nn.CrossEntropyLoss()

    x_a, y_a = _make_task_data(seed=10, offset=0.0, n=240)
    x_a_train, y_a_train = x_a[:160], y_a[:160]
    x_a_sent, y_a_sent = x_a[160:192], y_a[160:192]
    x_a_test, y_a_test = x_a[192:], y_a[192:]

    # Train Task A
    opt_a = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(80):
        opt_a.zero_grad()
        loss_fn(model(x_a_train), y_a_train).backward()
        opt_a.step()

    sentinel = Sentinel(
        model,
        config=SentinelConfig(layers=[2], grouping="explicit", monitoring_interval=5, sentinel_count=32),
        layer_modules={2: model[2]},
    )
    sentinel.calibrate(list(zip(x_a_sent, y_a_sent.tolist())))

    replay_pool = list(zip(x_a_train, y_a_train.tolist()))
    controller = AdaptiveController(
        sentinel=sentinel,
        replay_dataset=replay_pool,
        policy=Policy.ADAPTIVE_REPLAY if use_adaptive_replay else Policy.MONITORING_ONLY,
        config=ControllerConfig(
            policy=Policy.ADAPTIVE_REPLAY if use_adaptive_replay else Policy.MONITORING_ONLY,
            monitoring_interval=5,
            rehearsal_windows=2,
            cooldown_windows=1,
        ),
        risk_config=RiskConfig(calibration_mode="zscore", sensitivity="high"),
    )

    # Task B with conflicting labels (inverted class mapping)
    x_b, y_b = _make_task_data(seed=10, offset=1.5, n=240)
    y_b = (y_b + 2) % 4

    opt_b = torch.optim.Adam(model.parameters(), lr=0.02)
    for step in range(80):
        idx = (step * 16) % len(x_b)
        xb, yb = x_b[idx : idx + 16], y_b[idx : idx + 16]
        if controller.active_replay:
            rep = controller.sample_replay(8)
            rx = torch.stack([r[0] for r in rep])
            ry = torch.tensor([r[1] for r in rep])
            xb = torch.cat([xb[:8], rx], dim=0)
            yb = torch.cat([yb[:8], ry], dim=0)
        opt_b.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt_b.step()
        controller.step(step)

    with torch.no_grad():
        model.eval()
        acc_a = float((model(x_a_test).argmax(dim=-1) == y_a_test).float().mean().item())
    return acc_a


def test_continual_learning_retains_more_with_adaptive_replay():
    acc_no_replay = _train_toy_continual(use_adaptive_replay=False)
    acc_adaptive = _train_toy_continual(use_adaptive_replay=True)
    assert acc_adaptive > acc_no_replay + 0.10
