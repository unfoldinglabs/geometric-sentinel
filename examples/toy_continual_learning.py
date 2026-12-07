"""Toy CPU example: 2-task continual learning with Geometric Sentinel."""

import torch
import torch.nn as nn

from geometric_sentinel import (
    AdaptiveController,
    ControllerConfig,
    Policy,
    RiskConfig,
    Sentinel,
    SentinelConfig,
)


def make_task(seed: int, active_slice: slice, n: int = 240):
    g = torch.Generator().manual_seed(seed)
    x = 0.2 * torch.randn(n, 16, generator=g)
    x[:, active_slice] = torch.randn(n, 8, generator=g)
    w = torch.randn(8, 4, generator=g)
    y = (x[:, active_slice] @ w).argmax(dim=-1)
    return x, y


def run_experiment(policy: Policy) -> tuple[float, float, int]:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(16, 48),
        nn.ReLU(),
        nn.Linear(48, 48),
        nn.ReLU(),
        nn.Linear(48, 4),
    )
    loss_fn = nn.CrossEntropyLoss()

    x_a, y_a = make_task(seed=1, active_slice=slice(0, 8), n=260)
    x_a_train, y_a_train = x_a[:180], y_a[:180]
    x_a_sent, y_a_sent = x_a[180:212], y_a[180:212]
    x_a_test, y_a_test = x_a[212:], y_a[212:]

    # 1. Converge on Task A
    opt_a = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(80):
        opt_a.zero_grad()
        loss_fn(model(x_a_train), y_a_train).backward()
        opt_a.step()

    # 2. Configure & calibrate Sentinel (explicit labels)
    sentinel = Sentinel(
        model=model,
        config=SentinelConfig(
            layers=[2],
            grouping="explicit",
            sentinel_count=32,
            monitoring_interval=5,
        ),
        layer_modules={2: model[2]},
    )
    sentinel.calibrate(list(zip(x_a_sent, y_a_sent.tolist())))

    replay_pool = list(zip(x_a_train, y_a_train.tolist()))
    controller = AdaptiveController(
        sentinel=sentinel,
        replay_dataset=replay_pool,
        config=ControllerConfig(
            policy=policy,
            monitoring_interval=5,
            rehearsal_windows=2,
            cooldown_windows=1,
        ),
        risk_config=RiskConfig(calibration_mode="zscore", sensitivity="high"),
    )

    # 3. Continual training on Task B (different input subspace)
    x_b, y_b = make_task(seed=2, active_slice=slice(8, 16), n=240)
    x_b_train, y_b_train = x_b[:192], y_b[:192]
    x_b_test, y_b_test = x_b[192:], y_b[192:]

    opt_b = torch.optim.Adam(model.parameters(), lr=0.015)
    replay_steps = 0
    for step in range(80):
        idx = (step * 16) % len(x_b_train)
        xb, yb = x_b_train[idx : idx + 16], y_b_train[idx : idx + 16]

        if controller.active_replay:
            replay_steps += 1
            rep = controller.sample_replay(8)
            rx = torch.stack([r[0] for r in rep])
            ry = torch.tensor([r[1] for r in rep])
            xb = torch.cat([xb[:8], rx], dim=0)
            yb = torch.cat([yb[:8], ry], dim=0)

        opt_b.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt_b.step()

        report = controller.step(step)
        if report is not None and policy == Policy.ADAPTIVE_REPLAY:
            print(
                f"  step={report.step:2d} state={report.state.value:8s} "
                f"d_sub={report.metrics.drift_subspace:.3f} "
                f"S_sub={report.metrics.subspace_preservation:.3f} "
                f"MEI={report.metrics.mei_rel:.2f}"
            )

    with torch.no_grad():
        model.eval()
        acc_a = float((model(x_a_test).argmax(dim=-1) == y_a_test).float().mean().item())
        acc_b = float((model(x_b_test).argmax(dim=-1) == y_b_test).float().mean().item())
    return acc_a, acc_b, replay_steps


if __name__ == "__main__":
    print("=== Monitoring Only (No Replay) ===")
    a_no, b_no, _ = run_experiment(Policy.MONITORING_ONLY)
    print(f"Final Task A retention: {a_no:.1%} | Task B acquisition: {b_no:.1%}\n")

    print("=== Adaptive Replay (Geometric Sentinel) ===")
    a_ad, b_ad, r_steps = run_experiment(Policy.ADAPTIVE_REPLAY)
    print(f"Final Task A retention: {a_ad:.1%} | Task B acquisition: {b_ad:.1%} | Replay steps: {r_steps}/80")
