"""Sentinel Engine: anchor dataset management, hook-based extraction, and baseline calibration."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .geometry import GeometryEngine
from .types import GeometryMetrics, GroupingStrategy


def _find_transformer_blocks(model: nn.Module) -> Optional[nn.ModuleList]:
    """Locate transformer block ModuleList across common HF and PEFT model wrappers."""
    candidates = [
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("encoder", "layer"),
        ("layers",),
    ]
    roots = [model]
    for attr in ("base_model", "model"):
        if hasattr(model, attr):
            sub = getattr(model, attr)
            roots.append(sub)
            if hasattr(sub, "model"):
                roots.append(sub.model)

    for root in roots:
        for path in candidates:
            cur = root
            ok = True
            for part in path:
                if hasattr(cur, part):
                    cur = getattr(cur, part)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, (nn.ModuleList, Sequence)) and len(cur) > 0:
                return cur  # type: ignore[return-value]
    return None


@dataclass
class TaskSentinelState:
    """Per-task sentinel pool, baseline subspaces, and geometry state."""

    task_id: str
    raw_items: List[Any] = field(default_factory=list)
    encoded_sentinels: Any = None
    strata: Optional[np.ndarray] = None
    grouping_used: GroupingStrategy = GroupingStrategy.SUBSPACE_ONLY
    num_tokens: int = 0
    h0_layer: Dict[int, torch.Tensor] = field(default_factory=dict)
    P0_subspace: Dict[int, torch.Tensor] = field(default_factory=dict)
    h_ref_layer: Dict[int, torch.Tensor] = field(default_factory=dict)
    P_ref_subspace: Dict[int, torch.Tensor] = field(default_factory=dict)
    logits_0: Optional[torch.Tensor] = None
    initial_mei: Optional[float] = None
    baseline_stats: Dict[str, Tuple[float, float]] = field(default_factory=dict)


@dataclass
class SentinelConfig:
    """Configuration for Sentinel probing and geometric representation extraction."""

    layers: Union[str, List[int]] = "auto"
    decision_layers: Union[str, List[int]] = "auto"
    sentinel_count: int = 32
    max_length: int = 96
    rank_subspace: int = 8
    grouping: Union[str, GroupingStrategy] = "auto"
    num_clusters: int = 8
    track_logit_kl: bool = False
    monitoring_interval: int = 20
    seed: int = 42
    device: Optional[Union[str, torch.device]] = None


class Sentinel:
    """Manages sentinel inputs, hook-based hidden-state extraction, and baseline geometry."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any = None,
        config: Optional[SentinelConfig] = None,
        layer_modules: Optional[Dict[int, nn.Module]] = None,
        extract_fn: Optional[Callable[[nn.Module, Any], Dict[int, torch.Tensor]]] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or SentinelConfig()
        self.extract_fn = extract_fn
        self.geometry = GeometryEngine(rank_subspace=self.config.rank_subspace)

        if self.config.device is not None:
            self.device = torch.device(self.config.device)
        else:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")

        self.layer_modules = layer_modules or self._resolve_layer_modules()
        self.target_layers = sorted(self.layer_modules.keys())
        self.decision_layers = self._resolve_decision_layers()

        # Populated during calibrate() / register_task()
        self.tasks: Dict[str, TaskSentinelState] = {}
        self.is_calibrated: bool = False
        self.encoded_sentinels: Any = None
        self.strata: Optional[np.ndarray] = None
        self.grouping_used: GroupingStrategy = GroupingStrategy.SUBSPACE_ONLY
        self.num_tokens: int = 0

        self.h0_layer: Dict[int, torch.Tensor] = {}
        self.P0_subspace: Dict[int, torch.Tensor] = {}
        self.h_ref_layer: Dict[int, torch.Tensor] = {}
        self.P_ref_subspace: Dict[int, torch.Tensor] = {}
        self.logits_0: Optional[torch.Tensor] = None
        self.initial_mei: Optional[float] = None
        self.baseline_stats: Dict[str, Tuple[float, float]] = {}
        self.last_task_metrics: Dict[str, GeometryMetrics] = {}
        self.last_worst_task: Optional[str] = None

    def _resolve_layer_modules(self) -> Dict[int, nn.Module]:
        if self.extract_fn is not None:
            if isinstance(self.config.layers, list):
                return {idx: nn.Identity() for idx in self.config.layers}
            return {0: nn.Identity()}

        blocks = _find_transformer_blocks(self.model)
        if blocks is not None:
            n_layers = len(blocks)
            if self.config.layers == "auto":
                # Pick ~50%, ~75%, ~95% depth (deduplicated)
                raw = [
                    max(0, min(n_layers - 1, int(round(frac * (n_layers - 1)))))
                    for frac in (0.5, 0.75, 0.95)
                ]
                indices = sorted(set(raw))
            else:
                indices = [i if i >= 0 else n_layers + i for i in self.config.layers]
            return {idx: blocks[idx] for idx in indices}

        # Fallback for simple PyTorch models (e.g., Sequential / MLP): hook Linear/Module children
        children = [
            m for m in self.model.modules()
            if m is not self.model and len(list(m.children())) == 0
        ]
        if not children:
            raise ValueError(
                "Could not auto-discover layers. Pass `layer_modules={idx: module}` or `extract_fn`."
            )
        if self.config.layers == "auto":
            idx = max(0, len(children) - 2) if len(children) > 1 else 0
            return {idx: children[idx]}
        return {idx: children[idx] for idx in self.config.layers}  # type: ignore[index]

    def _resolve_decision_layers(self) -> List[int]:
        if self.config.decision_layers == "auto":
            if len(self.target_layers) >= 2:
                return self.target_layers[-2:]
            return list(self.target_layers)
        return sorted(i for i in self.config.decision_layers if i in self.target_layers) or list(self.target_layers)

    def _prepare_inputs(self, anchor_dataset: Any) -> Tuple[Any, Optional[np.ndarray], int]:
        """Normalize text, dict, or tensor sentinel datasets into model-ready batch + optional strata."""
        limit = self.config.sentinel_count
        strata: Optional[np.ndarray] = None

        # Case 1: Tensor or dict of tensors directly
        if isinstance(anchor_dataset, torch.Tensor):
            batch = anchor_dataset[:limit].to(self.device)
            return batch, None, int(batch.shape[0])

        if isinstance(anchor_dataset, dict) and "input_ids" in anchor_dataset:
            batch = {
                k: v[:limit].to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in anchor_dataset.items()
                if k not in ("labels", "class_id", "strata")
            }
            raw_labels = anchor_dataset.get("class_id", anchor_dataset.get("strata", anchor_dataset.get("labels")))
            if raw_labels is not None:
                strata = np.asarray(raw_labels[:limit])
            n_tok = int(batch["attention_mask"].sum().item()) if "attention_mask" in batch else int(batch["input_ids"].numel())
            return batch, strata, n_tok

        # Case 2: Sequence of (tensor, label) tuples or tensors
        items = list(anchor_dataset)[:limit]
        if not items:
            raise ValueError("anchor_dataset must contain at least 1 item.")

        if isinstance(items[0], (tuple, list)) and isinstance(items[0][0], torch.Tensor):
            xs = torch.stack([x[0] for x in items]).to(self.device)
            ys = np.array([int(x[1]) if isinstance(x[1], (int, np.integer, torch.Tensor)) else str(x[1]) for x in items])
            return xs, ys, int(xs.shape[0])

        if isinstance(items[0], torch.Tensor):
            xs = torch.stack(items).to(self.device)
            return xs, None, int(xs.shape[0])

        # Case 3: Strings or dicts with prompts + optional labels
        prompts: List[str] = []
        labels: List[Any] = []
        has_labels = True
        for item in items:
            if isinstance(item, str):
                prompts.append(item)
                has_labels = False
            elif isinstance(item, dict):
                text = item.get("prompt") or item.get("text") or item.get("input")
                if text is None:
                    raise ValueError("Dict items in anchor_dataset must contain 'prompt', 'text', or 'input'.")
                prompts.append(text)
                lbl = item.get("class_id", item.get("label", item.get("task", item.get("domain"))))
                if lbl is None:
                    has_labels = False
                else:
                    labels.append(lbl)
            else:
                raise TypeError(f"Unsupported sentinel item type: {type(item)}")

        if self.tokenizer is None:
            raise ValueError("A tokenizer is required when anchor_dataset contains text prompts.")

        orig_pad = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        if getattr(self.tokenizer, "pad_token_id", None) is None and getattr(self.tokenizer, "eos_token", None) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        encoded = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        self.tokenizer.padding_side = orig_pad
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        n_tok = int(encoded["attention_mask"].sum().item()) if "attention_mask" in encoded else int(encoded["input_ids"].numel())
        if has_labels and len(labels) == len(prompts):
            strata = np.asarray(labels)
        return encoded, strata, n_tok

    @torch.inference_mode()
    def _extract_states(
        self, eval_mode: bool = True, encoded_inputs: Any = None
    ) -> Tuple[Dict[int, torch.Tensor], Optional[torch.Tensor]]:
        """Extract hidden states at target layers using lightweight forward hooks."""
        batch = self.encoded_sentinels if encoded_inputs is None else encoded_inputs
        if self.extract_fn is not None:
            was_training = self.model.training
            if eval_mode:
                self.model.eval()
            try:
                res = self.extract_fn(self.model, batch)
                if isinstance(res, tuple):
                    return res[0], res[1]
                return res, None
            finally:
                self.model.train(was_training)

        captured: Dict[int, torch.Tensor] = {}
        hooks = []

        def _make_hook(layer_idx: int):
            def _hook(_module, _inp, output):
                tensor = output[0] if isinstance(output, (tuple, list)) else output
                if tensor.ndim == 3:
                    # Sequence model: take final token representation (left-padded or unpadded)
                    captured[layer_idx] = tensor[:, -1, :].detach().to(torch.float32).clone()
                elif tensor.ndim == 2:
                    captured[layer_idx] = tensor.detach().to(torch.float32).clone()
                else:
                    captured[layer_idx] = tensor.reshape(tensor.shape[0], -1).detach().to(torch.float32).clone()
            return _hook

        was_training = self.model.training
        if eval_mode:
            self.model.eval()
        try:
            for lyr, mod in self.layer_modules.items():
                hooks.append(mod.register_forward_hook(_make_hook(lyr)))

            if isinstance(batch, dict):
                kwargs = dict(batch)
                try:
                    out = self.model(**kwargs, use_cache=False)
                except TypeError:
                    out = self.model(**kwargs)
            else:
                out = self.model(batch)

            logits: Optional[torch.Tensor] = None
            if self.config.track_logit_kl:
                raw_logits = out.logits if hasattr(out, "logits") else (out if isinstance(out, torch.Tensor) else None)
                if raw_logits is not None:
                    logits = raw_logits[:, -1, :].detach().to(torch.float32).clone() if raw_logits.ndim == 3 else raw_logits.detach().to(torch.float32).clone()
        finally:
            for h in hooks:
                h.remove()
            self.model.train(was_training)

        return captured, logits

    def _resolve_grouping(self, states: Dict[int, torch.Tensor], explicit_strata: Optional[np.ndarray]) -> Tuple[GroupingStrategy, Optional[np.ndarray]]:
        requested = GroupingStrategy(self.config.grouping) if self.config.grouping != "auto" else None

        if requested == GroupingStrategy.SUBSPACE_ONLY:
            return GroupingStrategy.SUBSPACE_ONLY, None

        if requested == GroupingStrategy.EXPLICIT:
            if explicit_strata is None or len(np.unique(explicit_strata)) < 2:
                raise ValueError("grouping='explicit' requires >= 2 distinct class/strata labels in anchor_dataset.")
            return GroupingStrategy.EXPLICIT, explicit_strata

        if requested == GroupingStrategy.CLUSTERED:
            dec_lyr = self.decision_layers[-1]
            clusters = self.geometry.cluster_strata(
                states[dec_lyr], num_clusters=self.config.num_clusters, seed=self.config.seed
            )
            return GroupingStrategy.CLUSTERED, clusters

        # Auto mode: explicit -> clustered -> subspace_only
        if explicit_strata is not None and len(np.unique(explicit_strata)) >= 2:
            return GroupingStrategy.EXPLICIT, explicit_strata

        dec_lyr = self.decision_layers[-1]
        if states[dec_lyr].shape[0] >= 4:
            clusters = self.geometry.cluster_strata(
                states[dec_lyr], num_clusters=self.config.num_clusters, seed=self.config.seed
            )
            if len(np.unique(clusters)) >= 2:
                return GroupingStrategy.CLUSTERED, clusters

        return GroupingStrategy.SUBSPACE_ONLY, None

    @staticmethod
    def _to_raw_items(anchor_dataset: Any) -> List[Any]:
        if isinstance(anchor_dataset, torch.Tensor):
            return [anchor_dataset[i] for i in range(anchor_dataset.shape[0])]
        if isinstance(anchor_dataset, dict):
            return [anchor_dataset]
        return list(anchor_dataset)

    def _sync_primary_attrs(self, task: TaskSentinelState) -> None:
        self.encoded_sentinels = task.encoded_sentinels
        self.strata = task.strata
        self.grouping_used = task.grouping_used
        self.num_tokens = task.num_tokens
        self.h0_layer = task.h0_layer
        self.P0_subspace = task.P0_subspace
        self.h_ref_layer = task.h_ref_layer
        self.P_ref_subspace = task.P_ref_subspace
        self.logits_0 = task.logits_0
        self.initial_mei = task.initial_mei
        self.baseline_stats = task.baseline_stats

    def calibrate(
        self, anchor_dataset: Any, noise_passes: int = 4, task_id: str = "default"
    ) -> GeometryMetrics:
        """Capture baseline sentinel representations, fit subspaces, and estimate noise floor."""
        encoded, explicit_strata, num_tokens = self._prepare_inputs(anchor_dataset)
        states, logits = self._extract_states(eval_mode=True, encoded_inputs=encoded)

        grouping_used, strata = self._resolve_grouping(states, explicit_strata)
        task = TaskSentinelState(
            task_id=task_id,
            raw_items=self._to_raw_items(anchor_dataset)[: self.config.sentinel_count],
            encoded_sentinels=encoded,
            strata=strata,
            grouping_used=grouping_used,
            num_tokens=num_tokens,
            logits_0=logits,
        )

        for lyr, H0 in states.items():
            _, P_r = self.geometry.fit_subspace(H0)
            task.h0_layer[lyr] = H0
            task.P0_subspace[lyr] = P_r
            task.h_ref_layer[lyr] = H0.clone()
            task.P_ref_subspace[lyr] = P_r.clone()

        self.tasks[task_id] = task
        baseline_metrics, _ = self._compute_task_from_states(task, states, logits)
        task.initial_mei = max(baseline_metrics.mei_raw, 1e-6)
        self.is_calibrated = True

        # Estimate baseline noise floor for ZSCORE calibration
        if noise_passes > 0:
            sub_samples, mei_samples, pres_samples = [], [], []
            for _ in range(noise_passes):
                noisy_states, noisy_logits = self._extract_states(eval_mode=False, encoded_inputs=encoded)
                m, _ = self._compute_task_from_states(task, noisy_states, noisy_logits)
                sub_samples.append(m.drift_subspace)
                mei_samples.append(m.mei_rel)
                pres_samples.append(1.0 - m.subspace_preservation)
            task.baseline_stats = {
                "drift_subspace": (float(np.mean(sub_samples)), max(float(np.std(sub_samples)), 1e-4)),
                "mei_rel": (float(np.mean(mei_samples)), max(float(np.std(mei_samples)), 1e-3)),
                "subspace_loss": (float(np.mean(pres_samples)), max(float(np.std(pres_samples)), 1e-4)),
            }

        if task_id == "default" or len(self.tasks) == 1:
            self._sync_primary_attrs(task)

        baseline_metrics, _ = self._compute_task_from_states(task, states, logits)
        return baseline_metrics

    def register_task(
        self, task_id: str, anchor_dataset: Any, noise_passes: int = 4
    ) -> GeometryMetrics:
        """Register and calibrate an additional task's sentinel pool and subspace."""
        return self.calibrate(anchor_dataset=anchor_dataset, noise_passes=noise_passes, task_id=task_id)

    def list_tasks(self) -> List[str]:
        """Return all registered task IDs."""
        return list(self.tasks.keys())

    def remove_task(self, task_id: str) -> None:
        """Remove a registered task from sentinel monitoring."""
        self.tasks.pop(task_id, None)
        if not self.tasks:
            self.is_calibrated = False

    def update_sentinels(
        self,
        new_items: Any,
        task_id: str = "default",
        mode: str = "append",
        max_size: Optional[int] = None,
        noise_passes: int = 0,
    ) -> GeometryMetrics:
        """Dynamically update a task's sentinel pool ('append', 'replace', or 'reservoir')."""
        if task_id not in self.tasks:
            return self.calibrate(new_items, noise_passes=noise_passes, task_id=task_id)

        task = self.tasks[task_id]
        incoming = self._to_raw_items(new_items)
        cap = max_size or self.config.sentinel_count

        if mode == "replace":
            merged = incoming[:cap]
        elif mode == "append":
            merged = (task.raw_items + incoming)[-cap:]
        elif mode == "reservoir":
            merged = list(task.raw_items)
            rng = np.random.default_rng(self.config.seed + len(merged))
            for item in incoming:
                if len(merged) < cap:
                    merged.append(item)
                else:
                    j = int(rng.integers(0, len(merged) + 1))
                    if j < cap:
                        merged[j] = item
        else:
            raise ValueError(f"Unsupported update_sentinels mode: {mode!r}. Use 'append', 'replace', or 'reservoir'.")

        return self.calibrate(merged, noise_passes=noise_passes, task_id=task_id)

    def reset_local_reference(self, task_id: Optional[str] = None) -> None:
        """Reset local reference H_ref and P_ref to current representations (post-rehearsal)."""
        if not self.is_calibrated:
            raise RuntimeError("Sentinel must be calibrated before resetting local reference.")
        target_ids = [task_id] if task_id is not None else list(self.tasks.keys())
        for tid in target_ids:
            task = self.tasks[tid]
            states, _ = self._extract_states(eval_mode=True, encoded_inputs=task.encoded_sentinels)
            for lyr, H_curr in states.items():
                _, P_r = self.geometry.fit_subspace(H_curr)
                task.h_ref_layer[lyr] = H_curr
                task.P_ref_subspace[lyr] = P_r
        if "default" in self.tasks:
            self._sync_primary_attrs(self.tasks["default"])
        elif self.tasks:
            self._sync_primary_attrs(next(iter(self.tasks.values())))

    def _compute_task_from_states(
        self, task: TaskSentinelState, states: Dict[int, torch.Tensor], logits: Optional[torch.Tensor]
    ) -> Tuple[GeometryMetrics, Dict[int, GeometryMetrics]]:
        layer_metrics: Dict[int, GeometryMetrics] = {}
        for lyr in self.target_layers:
            layer_metrics[lyr] = self.geometry.compute_layer_metrics(
                H_curr=states[lyr],
                H_0=task.h0_layer[lyr],
                P_0=task.P0_subspace[lyr],
                H_ref=task.h_ref_layer[lyr],
                P_ref=task.P_ref_subspace[lyr],
                strata=task.strata,
                grouping=task.grouping_used,
                compute_mei=(lyr in self.decision_layers),
                initial_mei=task.initial_mei,
                logits_curr=logits,
                logits_0=task.logits_0,
            )
        return self.geometry.aggregate_layers(layer_metrics), layer_metrics

    def probe_all(self) -> Dict[str, Tuple[GeometryMetrics, Dict[int, GeometryMetrics]]]:
        """Probe every registered task and return per-task (aggregated, layer_metrics)."""
        if not self.tasks:
            raise RuntimeError("Sentinel must be calibrated via `calibrate()` before probing.")
        results: Dict[str, Tuple[GeometryMetrics, Dict[int, GeometryMetrics]]] = {}
        for tid, task in self.tasks.items():
            states, logits = self._extract_states(eval_mode=True, encoded_inputs=task.encoded_sentinels)
            results[tid] = self._compute_task_from_states(task, states, logits)
        return results

    def probe(self, task_id: Optional[str] = None) -> Tuple[GeometryMetrics, Dict[int, GeometryMetrics]]:
        """Run a forward-only audit. For multi-task sentinels, aggregates worst-case risk across tasks."""
        if not self.tasks:
            raise RuntimeError("Sentinel must be calibrated via `calibrate()` before probing.")
        if task_id is not None:
            task = self.tasks[task_id]
            states, logits = self._extract_states(eval_mode=True, encoded_inputs=task.encoded_sentinels)
            agg, layers = self._compute_task_from_states(task, states, logits)
            self.last_task_metrics = {task_id: agg}
            self.last_worst_task = task_id
            return agg, layers

        all_res = self.probe_all()
        self.last_task_metrics = {tid: pair[0] for tid, pair in all_res.items()}
        if len(all_res) == 1:
            only_id = next(iter(all_res))
            self.last_worst_task = only_id
            return all_res[only_id]

        # Worst-case aggregation across tasks so any single degrading task triggers protection
        worst_id = max(
            all_res.keys(),
            key=lambda tid: max(all_res[tid][0].mei_rel, 1.0 + all_res[tid][0].drift_subspace),
        )
        self.last_worst_task = worst_id
        worst_agg, worst_layers = all_res[worst_id]
        return worst_agg, worst_layers
