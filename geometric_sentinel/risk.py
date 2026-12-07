"""Risk Engine: 3-way threshold calibration, trend tracking, and trigger evaluation."""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple, Union

import numpy as np

from .types import CalibrationMode, GeometryMetrics, RiskAssessment, Sensitivity


_SENSITIVITY_Z = {
    Sensitivity.LOW: (3.5, 1.5),
    Sensitivity.MEDIUM: (2.5, 1.0),
    Sensitivity.HIGH: (1.8, 0.7),
}

_SENSITIVITY_PCT = {
    Sensitivity.LOW: 98.0,
    Sensitivity.MEDIUM: 95.0,
    Sensitivity.HIGH: 90.0,
}


@dataclass
class RiskConfig:
    """Configuration for the Risk Engine supporting 3-way threshold calibration."""

    calibration_mode: Union[str, CalibrationMode] = CalibrationMode.ZSCORE
    sensitivity: Union[str, Sensitivity] = Sensitivity.MEDIUM

    # Fixed mode thresholds (defaults aligned with paper's canonical Banking77->CLINC150 run)
    tau_subspace: float = 0.07
    vel_subspace: float = 0.0161
    tau_mei: float = 1.521
    mei_hysteresis: float = 0.16
    mei_min_delta: float = 0.03

    # Z-score mode parameters
    enter_z: Optional[float] = None
    exit_z: Optional[float] = None
    ewma_alpha: float = 0.1
    min_subspace_floor: float = 0.015
    min_mei_floor: float = 1.08

    # Percentile mode parameters
    window_size: int = 30
    min_history: int = 5
    percentile: Optional[float] = None

    # Optional KL fallback threshold
    tau_logit_kl: Optional[float] = None


class RiskEngine:
    """Interprets raw geometric metrics into normalized risk scores and trigger decisions."""

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()
        self.mode = CalibrationMode(self.config.calibration_mode)
        self.sensitivity = Sensitivity(self.config.sensitivity)

        default_enter_z, default_exit_z = _SENSITIVITY_Z[self.sensitivity]
        self.enter_z = self.config.enter_z if self.config.enter_z is not None else default_enter_z
        self.exit_z = self.config.exit_z if self.config.exit_z is not None else default_exit_z
        self.percentile = (
            self.config.percentile
            if self.config.percentile is not None
            else _SENSITIVITY_PCT[self.sensitivity]
        )

        # Running baseline / trend state
        self._stats: Dict[str, Tuple[float, float]] = {
            "drift_subspace": (0.0, 0.01),
            "mei_rel": (1.0, 0.05),
            "subspace_loss": (0.0, 0.01),
        }
        self._history: Dict[str, Deque[float]] = {
            "drift_subspace": deque(maxlen=self.config.window_size),
            "mei_rel": deque(maxlen=self.config.window_size),
        }
        self._prev_subspace: Optional[float] = None
        self._post_replay_mei: float = 1.0
        self._has_replayed: bool = False

    def seed_baseline(self, baseline_stats: Dict[str, Tuple[float, float]]) -> None:
        """Initialize running mean/std from Sentinel.calibrate() noise estimates."""
        for key, (mu, sigma) in baseline_stats.items():
            if key in self._stats:
                floor = 0.005 if key != "mei_rel" else 0.03
                self._stats[key] = (mu, max(sigma, floor))

    def mark_post_replay(self, mei_rel: float) -> None:
        """Record post-rehearsal MEI floor and reset subspace velocity tracking."""
        self._post_replay_mei = mei_rel
        self._has_replayed = True
        self._prev_subspace = 0.0

    def update_cooldown_mei(self, mei_rel: float) -> None:
        """Track the lowest MEI observed during cooldown to anchor hysteresis delta."""
        self._post_replay_mei = min(self._post_replay_mei, mei_rel)

    def _update_ewma(self, key: str, value: float) -> None:
        mu, sigma = self._stats[key]
        a = self.config.ewma_alpha
        new_mu = (1.0 - a) * mu + a * value
        diff = abs(value - mu)
        new_sigma = max((1.0 - a) * sigma + a * diff, 0.005 if key != "mei_rel" else 0.03)
        self._stats[key] = (new_mu, new_sigma)

    def evaluate(
        self,
        metrics: GeometryMetrics,
        can_trigger: bool = True,
        update_baseline: bool = True,
    ) -> RiskAssessment:
        """Compute risk score and whether a rehearsal intervention should be triggered."""
        d_sub = metrics.drift_subspace
        d_vel = max(0.0, d_sub - self._prev_subspace) if self._prev_subspace is not None else 0.0
        self._prev_subspace = d_sub

        mei_delta = (metrics.mei_rel - self._post_replay_mei) if self._has_replayed else 0.0
        sub_loss = 1.0 - metrics.subspace_preservation

        velocities = {"drift_subspace": d_vel, "mei_delta_post": mei_delta}
        z_scores: Dict[str, float] = {}
        reasons = []
        triggered = False
        should_exit = False
        risk_score = 0.0

        if self.mode == CalibrationMode.FIXED:
            trig_sub = (d_sub >= self.config.tau_subspace) or (d_vel >= self.config.vel_subspace)
            trig_mei = (mei_delta >= self.config.mei_hysteresis) or (
                metrics.mei_rel >= self.config.tau_mei
                and (not self._has_replayed or mei_delta > self.config.mei_min_delta)
            )
            if trig_sub:
                reasons.append("subspace_threshold")
            if trig_mei:
                reasons.append("mei_threshold")
            triggered = can_trigger and (trig_sub or trig_mei)
            risk_score = max(
                d_sub / max(self.config.tau_subspace, 1e-6),
                metrics.mei_rel / max(self.config.tau_mei, 1e-6),
            )
            should_exit = (d_sub < self.config.tau_subspace * 0.6) and (
                metrics.mei_rel < self.config.tau_mei * 0.85
            )

        elif self.mode == CalibrationMode.ZSCORE:
            for key, val in (("drift_subspace", d_sub), ("mei_rel", metrics.mei_rel), ("subspace_loss", sub_loss)):
                mu, sigma = self._stats[key]
                z_scores[key] = (val - mu) / max(sigma, 1e-5)

            z_sub = z_scores["drift_subspace"]
            z_mei = z_scores["mei_rel"]
            z_loss = z_scores["subspace_loss"]
            max_z = max(z_sub, z_mei, z_loss)
            risk_score = max(0.0, max_z / self.enter_z)

            sub_ok = d_sub >= self.config.min_subspace_floor
            mei_ok = metrics.mei_rel >= self.config.min_mei_floor
            trig_z = (z_sub >= self.enter_z and sub_ok) or (z_mei >= self.enter_z and mei_ok) or (z_loss >= self.enter_z and sub_ok)
            if trig_z:
                reasons.append(f"zscore_exceeded({max_z:.2f}>={self.enter_z:.2f})")
            triggered = can_trigger and trig_z
            should_exit = max_z <= self.exit_z

            if update_baseline and not triggered:
                self._update_ewma("drift_subspace", d_sub)
                self._update_ewma("mei_rel", metrics.mei_rel)
                self._update_ewma("subspace_loss", sub_loss)

        elif self.mode == CalibrationMode.PERCENTILE:
            hist_sub = self._history["drift_subspace"]
            hist_mei = self._history["mei_rel"]

            if len(hist_sub) >= self.config.min_history:
                p_sub = float(np.percentile(list(hist_sub), self.percentile))
                p_mei = float(np.percentile(list(hist_mei), self.percentile))
                trig_sub = d_sub > max(p_sub, self.config.min_subspace_floor)
                trig_mei = metrics.mei_rel > max(p_mei, self.config.min_mei_floor)
                if trig_sub:
                    reasons.append("percentile_subspace")
                if trig_mei:
                    reasons.append("percentile_mei")
                triggered = can_trigger and (trig_sub or trig_mei)
                risk_score = max(
                    d_sub / max(p_sub, self.config.min_subspace_floor, 1e-6),
                    metrics.mei_rel / max(p_mei, self.config.min_mei_floor, 1e-6),
                )
                should_exit = (d_sub <= p_sub * 0.8) and (metrics.mei_rel <= p_mei * 0.95)
            else:
                risk_score = 0.0
                triggered = False
                should_exit = True

            if update_baseline:
                hist_sub.append(d_sub)
                hist_mei.append(metrics.mei_rel)

        # Optional KL divergence fallback check
        if (
            self.config.tau_logit_kl is not None
            and metrics.logit_kl is not None
            and metrics.logit_kl >= self.config.tau_logit_kl
        ):
            reasons.append("logit_kl_threshold")
            if can_trigger:
                triggered = True
            risk_score = max(risk_score, metrics.logit_kl / max(self.config.tau_logit_kl, 1e-6))

        return RiskAssessment(
            risk_score=float(risk_score),
            triggered=bool(triggered),
            should_exit_rehearsal=bool(should_exit),
            reason=", ".join(reasons) if reasons else "nominal",
            z_scores=z_scores,
            velocities=velocities,
        )
