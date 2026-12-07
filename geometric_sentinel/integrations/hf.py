"""Optional Hugging Face Transformers TrainerCallback and AdaptiveReplayTrainer integration."""

from typing import Any, Callable, Dict, List, Optional

import torch

from ..controller import AdaptiveController

try:
    from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False
    Trainer = object  # type: ignore[misc, assignment]
    TrainerCallback = object  # type: ignore[misc, assignment]


class SentinelTrainerCallback(TrainerCallback):
    """Logs geometric sentinel metrics and controller state transitions inside HF Trainer."""

    def __init__(self, controller: AdaptiveController):
        if not _HAS_TRANSFORMERS:
            raise ImportError(
                "transformers is required for SentinelTrainerCallback. "
                "Install with `pip install geometric-sentinel[hf]`."
            )
        self.controller = controller
        self.last_report = None

    def on_step_end(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        **kwargs,
    ):
        report = self.controller.step(state.global_step - 1)
        if report is not None:
            self.last_report = report
        return control

    def on_log(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        logs: Optional[dict] = None,
        **kwargs,
    ):
        if logs is not None and self.last_report is not None:
            r = self.last_report
            logs["sentinel/state"] = r.state.value
            logs["sentinel/active_replay"] = float(r.active_replay)
            logs["sentinel/drift_subspace"] = r.metrics.drift_subspace
            logs["sentinel/subspace_preservation"] = r.metrics.subspace_preservation
            logs["sentinel/mei_rel"] = r.metrics.mei_rel
            logs["sentinel/risk_score"] = r.risk.risk_score
            if r.worst_task is not None:
                logs["sentinel/worst_task"] = r.worst_task


def _pad_or_trim_2d(tensor: torch.Tensor, target_len: int, pad_value: int) -> torch.Tensor:
    cur_len = tensor.shape[1]
    if cur_len == target_len:
        return tensor
    if cur_len > target_len:
        return tensor[:, :target_len]
    pad = torch.full(
        (tensor.shape[0], target_len - cur_len),
        pad_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor, pad], dim=1)


class AdaptiveReplayTrainer(Trainer):
    """Hugging Face Trainer with active event-driven replay batch injection."""

    def __init__(
        self,
        *args,
        controller: AdaptiveController,
        replay_collator: Optional[Callable[[List[Any], torch.device], Dict[str, torch.Tensor]]] = None,
        **kwargs,
    ):
        if not _HAS_TRANSFORMERS:
            raise ImportError(
                "transformers is required for AdaptiveReplayTrainer. "
                "Install with `pip install geometric-sentinel[hf]`."
            )
        self.controller = controller
        self.replay_collator = replay_collator
        self.replay_batches_injected = 0

        callbacks = list(kwargs.pop("callbacks", []) or [])
        if not any(isinstance(cb, SentinelTrainerCallback) for cb in callbacks):
            callbacks.append(SentinelTrainerCallback(controller))
        super().__init__(*args, callbacks=callbacks, **kwargs)

    def _collate_replay_items(
        self, items: List[Any], device: torch.device, max_len: int
    ) -> Dict[str, torch.Tensor]:
        if self.replay_collator is not None:
            return self.replay_collator(items, device)

        first = items[0]
        if isinstance(first, dict) and "input_ids" in first:
            pad_id = getattr(self.controller.sentinel.tokenizer, "pad_token_id", 0) or 0
            seq_len = min(max_len, max(int(torch.as_tensor(x["input_ids"]).numel()) for x in items))
            input_ids, attn_masks, labels = [], [], []
            for x in items:
                ids = torch.as_tensor(x["input_ids"], dtype=torch.long, device=device).reshape(1, -1)
                mask = (
                    torch.as_tensor(x["attention_mask"], dtype=torch.long, device=device).reshape(1, -1)
                    if "attention_mask" in x
                    else torch.ones_like(ids)
                )
                lbl = (
                    torch.as_tensor(x["labels"], dtype=torch.long, device=device).reshape(1, -1)
                    if "labels" in x
                    else ids.clone()
                )
                input_ids.append(_pad_or_trim_2d(ids, seq_len, pad_id))
                attn_masks.append(_pad_or_trim_2d(mask, seq_len, 0))
                labels.append(_pad_or_trim_2d(lbl, seq_len, -100))
            return {
                "input_ids": torch.cat(input_ids, dim=0),
                "attention_mask": torch.cat(attn_masks, dim=0),
                "labels": torch.cat(labels, dim=0),
            }

        # Raw text strings or dicts with prompt/text
        texts = [
            x if isinstance(x, str) else (x.get("prompt") or x.get("text") or x.get("input"))
            for x in items
        ]
        tok = self.controller.sentinel.tokenizer
        if tok is None:
            raise ValueError("Tokenizer is required to collate text replay items in AdaptiveReplayTrainer.")
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        labels = enc["input_ids"].clone()
        if "attention_mask" in enc:
            labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return dict(enc)

    def _inject_replay_into_inputs(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if "input_ids" not in inputs or not self.controller.replay_dataset:
            return inputs

        base_ids = inputs["input_ids"]
        batch_size, base_len = base_ids.shape
        n_replay = max(1, int(round(batch_size * self.controller.replay_ratio)))
        if batch_size > 1:
            n_replay = min(n_replay, batch_size - 1)
        else:
            n_replay = 1
        n_keep = max(0, batch_size - n_replay)

        replay_items = self.controller.sample_replay(n_replay)
        if not replay_items:
            return inputs

        rep_batch = self._collate_replay_items(replay_items, base_ids.device, max_len=max(base_len, 32))
        rep_len = rep_batch["input_ids"].shape[1]
        target_len = max(base_len, rep_len)
        pad_id = getattr(self.controller.sentinel.tokenizer, "pad_token_id", 0) or 0

        mixed = dict(inputs)
        for key in ("input_ids", "attention_mask", "labels"):
            if key not in inputs or key not in rep_batch:
                continue
            pad_val = -100 if key == "labels" else (0 if key == "attention_mask" else pad_id)
            rep_t = _pad_or_trim_2d(rep_batch[key], target_len, pad_val)
            if n_keep > 0:
                base_t = _pad_or_trim_2d(inputs[key][:n_keep], target_len, pad_val)
                mixed[key] = torch.cat([base_t, rep_t], dim=0)
            else:
                mixed[key] = rep_t

        self.replay_batches_injected += 1
        return mixed

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.controller.active_replay:
            inputs = self._inject_replay_into_inputs(inputs)
        if num_items_in_batch is not None:
            return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        return super().training_step(model, inputs)
