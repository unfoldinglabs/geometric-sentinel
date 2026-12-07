"""Geometric Sentinel: adaptive geometric monitoring and closed-loop rehearsal control."""

from .controller import AdaptiveController, ControllerConfig
from .geometry import GeometryEngine
from .risk import RiskConfig, RiskEngine
from .sentinel import Sentinel, SentinelConfig
from .types import (
    AuditReport,
    CalibrationMode,
    ControllerState,
    GeometryMetrics,
    GroupingStrategy,
    Policy,
    RiskAssessment,
    Sensitivity,
)

__version__ = "0.1.0"

__all__ = [
    "AdaptiveController",
    "AuditReport",
    "CalibrationMode",
    "ControllerConfig",
    "ControllerState",
    "GeometryEngine",
    "GeometryMetrics",
    "GroupingStrategy",
    "Policy",
    "RiskAssessment",
    "RiskConfig",
    "RiskEngine",
    "Sensitivity",
    "Sentinel",
    "SentinelConfig",
]
