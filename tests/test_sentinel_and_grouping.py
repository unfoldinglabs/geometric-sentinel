"""Tests for Sentinel hook-based extraction, 3-tier grouping, and state preservation (CPU)."""

import torch
import torch.nn as nn

from geometric_sentinel import GroupingStrategy, Sentinel, SentinelConfig


class ToyMLP(nn.Module):
    def __init__(self, in_dim: int = 16, hidden_dim: int = 24, num_classes: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.fc1(x)))
        h = self.act(self.fc2(h))
        return self.head(h)


def _make_toy_sentinels(n_per_class: int = 6):
    torch.manual_seed(42)
    xs, ys = [], []
    for c in range(4):
        center = torch.zeros(16)
        center[c * 4 : (c + 1) * 4] = 3.0
        for _ in range(n_per_class):
            xs.append(center + 0.2 * torch.randn(16))
            ys.append(c)
    return list(zip(xs, ys)), torch.stack(xs)


def test_three_tier_grouping_hierarchy():
    model = ToyMLP()
    labelled_data, unlabelled_tensor = _make_toy_sentinels()
    layer_modules = {0: model.fc1, 1: model.fc2}

    # Tier 1: Explicit labels (via auto and explicit)
    s_exp = Sentinel(
        model,
        config=SentinelConfig(layers=[0, 1], grouping="auto", sentinel_count=24),
        layer_modules=layer_modules,
    )
    m_exp = s_exp.calibrate(labelled_data)
    assert s_exp.grouping_used == GroupingStrategy.EXPLICIT
    assert m_exp.mei_rel == 1.0
    assert m_exp.margin > 0.0

    # Tier 2: Unlabelled -> auto-selects CLUSTERED (spherical k-means)
    s_clu = Sentinel(
        model,
        config=SentinelConfig(layers=[0, 1], grouping="auto", num_clusters=4, sentinel_count=24),
        layer_modules=layer_modules,
    )
    m_clu = s_clu.calibrate(unlabelled_tensor)
    assert s_clu.grouping_used == GroupingStrategy.CLUSTERED
    assert s_clu.strata is not None and len(set(s_clu.strata.tolist())) >= 2
    assert m_clu.mei_rel == 1.0

    # Tier 3: Subspace-only
    s_sub = Sentinel(
        model,
        config=SentinelConfig(layers=[0, 1], grouping="subspace_only", sentinel_count=24),
        layer_modules=layer_modules,
    )
    m_sub = s_sub.calibrate(labelled_data)
    assert s_sub.grouping_used == GroupingStrategy.SUBSPACE_ONLY
    assert m_sub.radius == 0.0


def test_preserves_training_mode_and_resets_local_reference():
    model = ToyMLP()
    labelled_data, _ = _make_toy_sentinels()
    sentinel = Sentinel(
        model,
        config=SentinelConfig(layers=[1], grouping="explicit", sentinel_count=24),
        layer_modules={1: model.fc2},
    )

    model.train()
    sentinel.calibrate(labelled_data)
    assert model.training is True

    model.eval()
    sentinel.probe()
    assert model.training is False

    # Mutate weights and verify local reset zeroes local drift while preserving pristine drift
    model.train()
    with torch.no_grad():
        model.fc2.weight.add_(0.25 * torch.randn_like(model.fc2.weight))

    m_before, _ = sentinel.probe()
    assert model.training is True
    assert m_before.drift_subspace > 0.01
    assert m_before.drift_scalar > 0.001

    sentinel.reset_local_reference()
    m_after, _ = sentinel.probe()
    assert m_after.drift_subspace < 1e-5
    assert m_after.drift_scalar_local < 1e-5
    assert m_after.drift_scalar > 0.001
