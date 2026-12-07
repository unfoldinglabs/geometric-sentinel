"""Unit tests for GeometryEngine math and invariants (CPU)."""

import numpy as np
import torch

from geometric_sentinel.geometry import GeometryEngine
from geometric_sentinel.types import GroupingStrategy


def test_identity_metrics():
    torch.manual_seed(0)
    engine = GeometryEngine(rank_subspace=4)
    H0 = torch.randn(24, 32)
    _, P0 = engine.fit_subspace(H0)
    strata = np.array([i % 4 for i in range(24)])

    m0 = engine.compute_layer_metrics(
        H_curr=H0,
        H_0=H0,
        P_0=P0,
        H_ref=H0,
        P_ref=P0,
        strata=strata,
        grouping=GroupingStrategy.EXPLICIT,
        compute_mei=True,
    )
    m = engine.compute_layer_metrics(
        H_curr=H0,
        H_0=H0,
        P_0=P0,
        H_ref=H0,
        P_ref=P0,
        strata=strata,
        grouping=GroupingStrategy.EXPLICIT,
        compute_mei=True,
        initial_mei=m0.mei_raw,
    )
    assert m.drift_scalar < 1e-5
    assert m.drift_subspace < 1e-5
    assert m.drift_nullspace < 1e-5
    assert abs(m.subspace_preservation - 1.0) < 1e-4
    assert abs(m.mei_rel - 1.0) < 1e-4


def test_orthogonal_nullspace_vs_in_subspace_drift():
    torch.manual_seed(1)
    engine = GeometryEngine(rank_subspace=4)
    # Create low-rank H0 in first 4 dims of 32-dim space
    H0 = torch.zeros(20, 32)
    H0[:, :4] = torch.randn(20, 4)
    _, P0 = engine.fit_subspace(H0)

    # Purely orthogonal shift (dims 10..20)
    H_null = H0.clone()
    H_null[:, 10:20] += 0.5 * torch.randn(20, 10)
    m_null = engine.compute_layer_metrics(H_null, H0, P0, H0, P0)
    assert m_null.null_energy_ratio > 0.95
    assert m_null.drift_subspace < 1e-4
    assert m_null.drift_nullspace > 0.1

    # Purely in-subspace shift (dims 0..4)
    H_sub = H0.clone()
    H_sub[:, :4] += 0.5 * torch.randn(20, 4)
    m_sub = engine.compute_layer_metrics(H_sub, H0, P0, H0, P0)
    assert m_sub.null_energy_ratio < 0.05
    assert m_sub.drift_subspace > 0.1


def test_mei_increases_when_clusters_disperse_and_merge():
    torch.manual_seed(2)
    engine = GeometryEngine(rank_subspace=4)
    strata = np.repeat(np.arange(4), 6)
    centroids = torch.eye(4, 16) * 4.0
    H0 = centroids[strata] + 0.05 * torch.randn(24, 16)
    _, P0 = engine.fit_subspace(H0)

    m0 = engine.compute_layer_metrics(
        H0, H0, P0, H0, P0, strata=strata, grouping=GroupingStrategy.EXPLICIT, compute_mei=True
    )

    # Corrupt class separation: shrink centroids & inflate intra-class noise
    H_entangled = 0.2 * centroids[strata] + 0.8 * torch.randn(24, 16)
    m_ent = engine.compute_layer_metrics(
        H_entangled,
        H0,
        P0,
        H0,
        P0,
        strata=strata,
        grouping=GroupingStrategy.EXPLICIT,
        compute_mei=True,
        initial_mei=m0.mei_raw,
    )
    assert m_ent.mei_rel > 1.5
    assert m_ent.radius > m0.radius


def test_dual_gram_svd_orthonormality_and_kmeans_clusters():
    torch.manual_seed(3)
    engine = GeometryEngine(rank_subspace=4)
    # K < d triggers Dual Gram SVD path
    H_wide = torch.randn(16, 64)
    V_wide, _ = engine.fit_subspace(H_wide)
    gram_v = V_wide.T @ V_wide
    assert torch.allclose(gram_v, torch.eye(4), atol=1e-4)

    # K > d triggers standard SVD path
    H_tall = torch.randn(64, 16)
    V_tall, _ = engine.fit_subspace(H_tall)
    gram_t = V_tall.T @ V_tall
    assert torch.allclose(gram_t, torch.eye(4), atol=1e-4)

    # Spherical k-means recovers 4 well-separated clusters
    centers = torch.eye(4, 16) * 5.0
    true_y = np.repeat(np.arange(4), 5)
    H_clustered = centers[true_y] + 0.05 * torch.randn(20, 16)
    pred_y = GeometryEngine.cluster_strata(H_clustered, num_clusters=4, seed=42)
    assert len(np.unique(pred_y)) == 4
    # Each true cluster maps cleanly to one predicted cluster
    for c in range(4):
        assert len(np.unique(pred_y[true_y == c])) == 1


def test_logit_kl_metric():
    torch.manual_seed(4)
    engine = GeometryEngine(rank_subspace=3)
    H0 = torch.randn(12, 16)
    _, P0 = engine.fit_subspace(H0)
    logits0 = torch.randn(12, 10)
    m_same = engine.compute_layer_metrics(H0, H0, P0, H0, P0, logits_curr=logits0, logits_0=logits0)
    assert m_same.logit_kl is not None and m_same.logit_kl < 1e-5

    logits_shifted = logits0 + 3.0 * torch.randn(12, 10)
    m_diff = engine.compute_layer_metrics(H0, H0, P0, H0, P0, logits_curr=logits_shifted, logits_0=logits0)
    assert m_diff.logit_kl is not None and m_diff.logit_kl > 0.1
