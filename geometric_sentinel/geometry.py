"""Framework-agnostic geometric diagnostics engine for representation manifolds."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .types import GeometryMetrics, GroupingStrategy


class GeometryEngine:
    """Computes scalar, subspace, Grassmannian, and MEI metrics from hidden states."""

    def __init__(self, rank_subspace: int = 8, eps: float = 1e-7):
        self.rank_subspace = max(1, rank_subspace)
        self.eps = eps

    def fit_subspace(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fit an orthonormal rank-r task subspace basis V_r and projector P_r = V_r V_r^T."""
        H_f = H.detach().to(torch.float32)
        H_c = H_f - H_f.mean(dim=0, keepdim=True)
        k, d = H_c.shape
        r = min(self.rank_subspace, max(1, k - 1), d)

        if k < d and k >= 2:
            # Dual Gram SVD optimization for K < d: eigendecompose H_c H_c^T in R^{K x K}
            gram = H_c @ H_c.T
            eigvals, eigvecs = torch.linalg.eigh(gram)
            idx = torch.argsort(eigvals, descending=True)[:r]
            top_vals = torch.clamp(eigvals[idx], min=self.eps)
            U_r = eigvecs[:, idx]
            V_r = H_c.T @ (U_r / torch.sqrt(top_vals).unsqueeze(0))
            # Re-orthonormalize for numerical stability
            V_r, _ = torch.linalg.qr(V_r, mode="reduced")
        else:
            _, _, Vt = torch.linalg.svd(H_c, full_matrices=False)
            V_r = Vt[:r, :].T

        P_r = V_r @ V_r.T
        return V_r, P_r

    @staticmethod
    def cluster_strata(H: torch.Tensor, num_clusters: int = 8, seed: int = 42, iters: int = 20) -> np.ndarray:
        """Assign deterministic spherical k-means++ pseudo-strata on unit-normalized centered states."""
        H_f = H.detach().to(torch.float32)
        n = H_f.shape[0]
        k = max(2, min(num_clusters, n))
        H_c = H_f - H_f.mean(dim=0, keepdim=True)
        Z = H_c / (H_c.norm(dim=-1, keepdim=True) + 1e-7)

        # Deterministic farthest-first (k-means++) initialization on cosine similarity
        rng = np.random.default_rng(seed)
        chosen = [int(rng.integers(0, n))]
        for _ in range(1, k):
            sims = Z @ Z[chosen].T  # (n, len(chosen))
            max_sim = sims.max(dim=1).values
            next_idx = int(torch.argmin(max_sim).item())
            chosen.append(next_idx)
        centroids = Z[chosen].clone()

        labels = torch.zeros(n, dtype=torch.long, device=Z.device)
        for _ in range(iters):
            sims = Z @ centroids.T
            new_labels = sims.argmax(dim=1)
            if torch.equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if mask.any():
                    mu = Z[mask].mean(dim=0)
                    centroids[c] = mu / (mu.norm() + 1e-7)

        return labels.cpu().numpy()

    def compute_layer_metrics(
        self,
        H_curr: torch.Tensor,
        H_0: torch.Tensor,
        P_0: torch.Tensor,
        H_ref: torch.Tensor,
        P_ref: torch.Tensor,
        strata: Optional[np.ndarray] = None,
        grouping: GroupingStrategy = GroupingStrategy.SUBSPACE_ONLY,
        compute_mei: bool = True,
        initial_mei: Optional[float] = None,
        logits_curr: Optional[torch.Tensor] = None,
        logits_0: Optional[torch.Tensor] = None,
    ) -> GeometryMetrics:
        """Compute all geometric diagnostics for a single layer."""
        Ht = H_curr.detach().to(torch.float32)
        H0 = H_0.detach().to(torch.float32)
        Href = H_ref.detach().to(torch.float32)
        P0 = P_0.detach().to(torch.float32)
        Pref = P_ref.detach().to(torch.float32)

        h0_n = H0 / (H0.norm(dim=-1, keepdim=True) + self.eps)
        href_n = Href / (Href.norm(dim=-1, keepdim=True) + self.eps)
        ht_n = Ht / (Ht.norm(dim=-1, keepdim=True) + self.eps)

        drift_scalar = float((1.0 - torch.clamp((ht_n * h0_n).sum(-1), -1.0, 1.0)).mean().item())
        drift_scalar_local = float((1.0 - torch.clamp((ht_n * href_n).sum(-1), -1.0, 1.0)).mean().item())

        delta_H = Ht - Href
        delta_par = delta_H @ Pref
        delta_perp = delta_H - delta_par
        norm_ref = Href.norm(dim=-1) + self.eps

        drift_subspace = float((delta_par.norm(dim=-1) / norm_ref).mean().item())
        drift_nullspace = float((delta_perp.norm(dim=-1) / norm_ref).mean().item())
        drift_subspace_pristine = float(
            (((Ht - H0) @ P0).norm(dim=-1) / (H0.norm(dim=-1) + self.eps)).mean().item()
        )
        null_energy_ratio = float((delta_perp.norm(dim=-1) ** 2).sum().item()) / (
            float((delta_H.norm(dim=-1) ** 2).sum().item()) + 1e-8
        )

        # Grassmannian subspace preservation S_subspace = ||V0^T Vt||_F^2 / r
        V0, _ = self.fit_subspace(H0)
        Vt, _ = self.fit_subspace(Ht)
        r_eff = min(V0.shape[1], Vt.shape[1])
        subspace_preservation = float((torch.norm(V0.T @ Vt, p="fro") ** 2 / max(r_eff, 1)).item())
        subspace_preservation = min(1.0, max(0.0, subspace_preservation))

        radius = 0.0
        margin = 1.0
        mei_raw = 1.0 / max(subspace_preservation, 1e-3)

        if compute_mei and grouping != GroupingStrategy.SUBSPACE_ONLY and strata is not None:
            unique_classes = np.unique(strata)
            if len(unique_classes) >= 2:
                Ht_c = Ht - Ht.mean(dim=0, keepdim=True)
                Ht_ang = (Ht_c / (Ht_c.norm(dim=-1, keepdim=True) + self.eps)).cpu()
                centroids, dispersions = [], []
                for c in unique_classes:
                    mask = strata == c
                    if not np.any(mask):
                        continue
                    ch = Ht_ang[mask]
                    mu = ch.mean(dim=0)
                    centroids.append(mu)
                    dispersions.append((ch - mu).norm(dim=-1).mean().item())
                if len(centroids) >= 2:
                    radius = float(np.mean(dispersions))
                    dist_m = torch.cdist(torch.stack(centroids), torch.stack(centroids), p=2)
                    dist_m.fill_diagonal_(float("inf"))
                    margin = float(dist_m.min(dim=1).values.mean().item())
                    mei_raw = radius / (max(margin, 1e-5) * max(subspace_preservation, 1e-3))

        mei_rel = mei_raw / max(initial_mei, 1e-6) if initial_mei is not None else 1.0

        logit_kl: Optional[float] = None
        if logits_curr is not None and logits_0 is not None:
            p0 = torch.softmax(logits_0.detach().to(torch.float32), dim=-1)
            log_pt = torch.log_softmax(logits_curr.detach().to(torch.float32), dim=-1)
            log_p0 = torch.log(p0.clamp(min=1e-8))
            kl = (p0 * (log_p0 - log_pt)).sum(dim=-1).mean().item()
            logit_kl = float(max(0.0, kl))

        return GeometryMetrics(
            drift_scalar=drift_scalar,
            drift_scalar_local=drift_scalar_local,
            drift_subspace=drift_subspace,
            drift_subspace_pristine=drift_subspace_pristine,
            drift_nullspace=drift_nullspace,
            null_energy_ratio=null_energy_ratio,
            subspace_preservation=subspace_preservation,
            radius=radius,
            margin=margin,
            mei_raw=mei_raw,
            mei_rel=mei_rel,
            logit_kl=logit_kl,
        )

    @staticmethod
    def aggregate_layers(layer_metrics: Dict[int, GeometryMetrics]) -> GeometryMetrics:
        """Aggregate metrics across multiple monitored layers."""
        if not layer_metrics:
            return GeometryMetrics()
        vals = list(layer_metrics.values())
        n = len(vals)
        kl_vals = [v.logit_kl for v in vals if v.logit_kl is not None]
        return GeometryMetrics(
            drift_scalar=sum(v.drift_scalar for v in vals) / n,
            drift_scalar_local=sum(v.drift_scalar_local for v in vals) / n,
            drift_subspace=sum(v.drift_subspace for v in vals) / n,
            drift_subspace_pristine=sum(v.drift_subspace_pristine for v in vals) / n,
            drift_nullspace=sum(v.drift_nullspace for v in vals) / n,
            null_energy_ratio=sum(v.null_energy_ratio for v in vals) / n,
            subspace_preservation=sum(v.subspace_preservation for v in vals) / n,
            radius=sum(v.radius for v in vals) / n,
            margin=sum(v.margin for v in vals) / n,
            mei_raw=sum(v.mei_raw for v in vals) / n,
            mei_rel=sum(v.mei_rel for v in vals) / n,
            logit_kl=(sum(kl_vals) / len(kl_vals)) if kl_vals else None,
        )
