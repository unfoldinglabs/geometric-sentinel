"""Core data types and enumerations for Geometric Sentinel."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class GroupingStrategy(str, Enum):
    """3-tier grouping hierarchy for Manifold Entanglement Index (MEI) computation."""

    EXPLICIT = "explicit"
    CLUSTERED = "clustered"
    SUBSPACE_ONLY = "subspace_only"


class CalibrationMode(str, Enum):
    """3-way threshold calibration mode for the Risk Engine."""

    ZSCORE = "zscore"
    FIXED = "fixed"
    PERCENTILE = "percentile"


class Sensitivity(str, Enum):
    """High-level sensitivity presets for automatic threshold calibration."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ControllerState(str, Enum):
    """Operational states of the adaptive rehearsal controller."""

    IDLE = "idle"
    REHEARSE = "rehearse"
    COOL = "cool"


class Policy(str, Enum):
    """Supported intervention policies."""

    ADAPTIVE_REPLAY = "adaptive_replay"
    MONITORING_ONLY = "monitoring_only"
    PERIODIC = "periodic"


@dataclass
class GeometryMetrics:
    """Geometric diagnostics computed from sentinel hidden-state representations."""

    drift_scalar: float = 0.0
    drift_scalar_local: float = 0.0
    drift_subspace: float = 0.0
    drift_subspace_pristine: float = 0.0
    drift_nullspace: float = 0.0
    null_energy_ratio: float = 0.0
    subspace_preservation: float = 1.0
    radius: float = 0.0
    margin: float = 1.0
    mei_raw: float = 0.0
    mei_rel: float = 1.0
    logit_kl: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "drift_scalar": self.drift_scalar,
            "drift_scalar_local": self.drift_scalar_local,
            "drift_subspace": self.drift_subspace,
            "drift_subspace_pristine": self.drift_subspace_pristine,
            "drift_nullspace": self.drift_nullspace,
            "null_energy_ratio": self.null_energy_ratio,
            "subspace_preservation": self.subspace_preservation,
            "radius": self.radius,
            "margin": self.margin,
            "mei_raw": self.mei_raw,
            "mei_rel": self.mei_rel,
            "logit_kl": self.logit_kl,
        }


@dataclass
class RiskAssessment:
    """Output of the Risk Engine evaluating current geometric metrics."""

    risk_score: float
    triggered: bool
    should_exit_rehearsal: bool = False
    reason: str = "nominal"
    z_scores: Dict[str, float] = field(default_factory=dict)
    velocities: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "risk_score": self.risk_score,
            "triggered": self.triggered,
            "should_exit_rehearsal": self.should_exit_rehearsal,
            "reason": self.reason,
            "z_scores": dict(self.z_scores),
            "velocities": dict(self.velocities),
        }


@dataclass
class AuditReport:
    """Structured observability report returned by controller.audit()."""

    step: int
    state: ControllerState
    intervention_triggered: bool
    active_replay: bool
    replay_ratio: float
    metrics: GeometryMetrics
    risk: RiskAssessment
    grouping_used: GroupingStrategy
    layer_metrics: Dict[int, GeometryMetrics] = field(default_factory=dict)
    task_metrics: Dict[str, GeometryMetrics] = field(default_factory=dict)
    worst_task: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "state": self.state.value,
            "intervention_triggered": self.intervention_triggered,
            "active_replay": self.active_replay,
            "replay_ratio": self.replay_ratio,
            "metrics": self.metrics.to_dict(),
            "risk": self.risk.to_dict(),
            "grouping_used": self.grouping_used.value,
            "layer_metrics": {k: v.to_dict() for k, v in self.layer_metrics.items()},
            "task_metrics": {k: v.to_dict() for k, v in self.task_metrics.items()},
            "worst_task": self.worst_task,
        }
