"""Controller & Observability Engine: 3-state hysteresis FSM, replay budgets, and audit history."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from .risk import RiskConfig, RiskEngine
from .sentinel import Sentinel
from .types import AuditReport, ControllerState, GeometryMetrics, Policy, RiskAssessment


@dataclass
class ControllerConfig:
    """Configuration for the AdaptiveController state machine and replay safeguards."""

    policy: Union[str, Policy] = Policy.ADAPTIVE_REPLAY
    monitoring_interval: int = 20
    rehearsal_windows: int = 2
    cooldown_windows: int = 2
    base_replay_ratio: float = 0.5
    max_replay_ratio: float = 0.75
    max_replay_fraction: Optional[float] = None
    periodic_every: int = 3
    adaptive_ratio_scaling: bool = True
    seed: int = 42


class AdaptiveController:
    """Closed-loop 3-state hysteresis controller (IDLE -> REHEARSE -> COOL)."""

    def __init__(
        self,
        sentinel: Sentinel,
        replay_dataset: Optional[Union[Sequence[Any], Dict[str, Sequence[Any]]]] = None,
        policy: Union[str, Policy] = Policy.ADAPTIVE_REPLAY,
        config: Optional[ControllerConfig] = None,
        risk_config: Optional[RiskConfig] = None,
        on_state_change: Optional[Callable[[ControllerState, ControllerState, AuditReport], None]] = None,
        on_intervention: Optional[Callable[[AuditReport], None]] = None,
    ):
        self.sentinel = sentinel
        if isinstance(replay_dataset, dict):
            self.replay_tasks: Dict[str, List[Any]] = {k: list(v) for k, v in replay_dataset.items()}
            self.replay_dataset: List[Any] = [item for items in self.replay_tasks.values() for item in items]
        else:
            flat = list(replay_dataset) if replay_dataset is not None else []
            self.replay_dataset = flat
            self.replay_tasks = {"default": flat} if flat else {}
        self._task_cursors: Dict[str, int] = {k: 0 for k in self.replay_tasks}
        self.config = config or ControllerConfig(
            policy=policy,
            monitoring_interval=sentinel.config.monitoring_interval,
        )
        self.policy = Policy(self.config.policy)
        self.risk_engine = RiskEngine(risk_config)
        if sentinel.baseline_stats:
            self.risk_engine.seed_baseline(sentinel.baseline_stats)

        self.on_state_change = on_state_change
        self.on_intervention = on_intervention

        self.state: ControllerState = ControllerState.IDLE
        self.step_count: int = 0
        self.audit_count: int = 0
        self._rehearsal_remaining: int = 0
        self._cooldown_remaining: int = 0
        self._replay_steps_taken: int = 0
        self._replay_cursor: int = 0
        self._rng = random.Random(self.config.seed)

        self.history: List[AuditReport] = []
        self.last_report: Optional[AuditReport] = None

    @property
    def active_replay(self) -> bool:
        return self.state == ControllerState.REHEARSE and self.policy != Policy.MONITORING_ONLY

    @property
    def replay_ratio(self) -> float:
        if not self.active_replay:
            return 0.0
        if self.config.adaptive_ratio_scaling and self.last_report is not None:
            # Scale replay ratio smoothly between base and max if risk remains high
            excess = max(0.0, self.last_report.risk.risk_score - 1.0)
            scaled = self.config.base_replay_ratio + 0.15 * excess
            return min(self.config.max_replay_ratio, max(self.config.base_replay_ratio, scaled))
        return self.config.base_replay_ratio

    def _budget_exhausted(self) -> bool:
        if self.config.max_replay_fraction is None or self.step_count == 0:
            return False
        return (self._replay_steps_taken / max(1, self.step_count)) >= self.config.max_replay_fraction

    def _transition(self, new_state: ControllerState, report: Optional[AuditReport] = None) -> None:
        if new_state == self.state:
            return
        old_state = self.state
        self.state = new_state
        if self.on_state_change is not None and report is not None:
            self.on_state_change(old_state, new_state, report)

    def register_replay_task(self, task_id: str, replay_dataset: Sequence[Any]) -> None:
        """Register or replace a per-task replay buffer for multi-task rehearsal."""
        items = list(replay_dataset)
        self.replay_tasks[task_id] = items
        self._task_cursors.setdefault(task_id, 0)
        self.replay_dataset = [item for buf in self.replay_tasks.values() for item in buf]

    def sample_replay(self, batch_size: int, task_id: Optional[str] = None) -> List[Any]:
        """Draw `batch_size` examples from replay buffers, targeting the highest-risk task when multi-task."""
        if batch_size <= 0:
            return []

        target_id = task_id
        if target_id is None and self.sentinel.last_worst_task in self.replay_tasks:
            target_id = self.sentinel.last_worst_task

        if target_id is not None and self.replay_tasks.get(target_id):
            buf = self.replay_tasks[target_id]
            cur = self._task_cursors.get(target_id, 0)
            n = len(buf)
            batch = [buf[(cur + i) % n] for i in range(batch_size)]
            self._task_cursors[target_id] = (cur + batch_size) % n
            return batch

        if not self.replay_dataset:
            return []
        n = len(self.replay_dataset)
        batch = [self.replay_dataset[(self._replay_cursor + i) % n] for i in range(batch_size)]
        self._replay_cursor = (self._replay_cursor + batch_size) % n
        return batch

    def step(self, step_idx: Optional[int] = None) -> Optional[AuditReport]:
        """Advance one training step; runs `audit()` automatically at monitoring_interval."""
        self.step_count = (step_idx + 1) if step_idx is not None else (self.step_count + 1)
        if self.active_replay:
            self._replay_steps_taken += 1

        interval = max(1, self.config.monitoring_interval)
        if self.step_count % interval == 0:
            return self.audit()
        return None

    def audit(self) -> AuditReport:
        """Probe sentinels, evaluate risk, and advance the 3-state hysteresis controller."""
        if not self.sentinel.is_calibrated:
            raise RuntimeError("Sentinel must be calibrated before calling controller.audit().")

        self.audit_count += 1
        metrics, layer_metrics = self.sentinel.probe()
        prev_state = self.state
        intervention_triggered = False

        # Handle window progression at audit boundary
        if self.state == ControllerState.REHEARSE:
            self._rehearsal_remaining -= 1
            if self._rehearsal_remaining <= 0:
                self.sentinel.reset_local_reference()
                self.risk_engine.mark_post_replay(metrics.mei_rel)
                if self.config.cooldown_windows > 0:
                    self._cooldown_remaining = self.config.cooldown_windows
                    self.state = ControllerState.COOL
                else:
                    self.state = ControllerState.IDLE
        elif self.state == ControllerState.COOL:
            self.risk_engine.update_cooldown_mei(metrics.mei_rel)
            self._cooldown_remaining -= 1
            if self._cooldown_remaining <= 0:
                self.state = ControllerState.IDLE

        can_trigger = (
            self.state == ControllerState.IDLE
            and not self._budget_exhausted()
            and self.policy != Policy.MONITORING_ONLY
        )

        if self.policy == Policy.PERIODIC:
            triggered = can_trigger and (self.audit_count % max(1, self.config.periodic_every) == 0)
            risk = RiskAssessment(
                risk_score=1.0 if triggered else 0.0,
                triggered=triggered,
                reason="periodic_schedule" if triggered else "nominal",
            )
        else:
            risk = self.risk_engine.evaluate(
                metrics,
                can_trigger=can_trigger,
                update_baseline=(self.state == ControllerState.IDLE),
            )
            triggered = risk.triggered

        if triggered and can_trigger:
            intervention_triggered = True
            self.state = ControllerState.REHEARSE
            self._rehearsal_remaining = max(1, self.config.rehearsal_windows)

        report = AuditReport(
            step=self.step_count,
            state=self.state,
            intervention_triggered=intervention_triggered,
            active_replay=self.active_replay,
            replay_ratio=self.replay_ratio,
            metrics=metrics,
            risk=risk,
            grouping_used=self.sentinel.grouping_used,
            layer_metrics=layer_metrics,
            task_metrics=dict(self.sentinel.last_task_metrics),
            worst_task=self.sentinel.last_worst_task,
        )

        if prev_state != self.state and self.on_state_change is not None:
            self.on_state_change(prev_state, self.state, report)
        if intervention_triggered and self.on_intervention is not None:
            self.on_intervention(report)

        self.last_report = report
        self.history.append(report)
        return report

    def apply(self) -> List[Any]:
        """Return a replay batch sized according to current replay_ratio (convenience helper)."""
        if not self.active_replay or not self.replay_dataset:
            return []
        count = max(1, int(round(len(self.replay_dataset) * 0.05 * self.replay_ratio)))
        return self.sample_replay(min(count, len(self.replay_dataset)))

    def export_history(self, path: Union[str, Path]) -> Path:
        """Write full audit history as JSON for observability and post-hoc analysis."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([r.to_dict() for r in self.history], indent=2))
        return out
