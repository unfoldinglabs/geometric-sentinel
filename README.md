# Geometric Sentinel

**Adaptive geometric monitoring and closed-loop rehearsal control for continual fine-tuning.**

Geometric Sentinel tracks the geometry of internal hidden-state representations during fine-tuning to detect when learning a new task begins to damage earlier capabilities—and converts those signals into event-driven rehearsal decisions.

---

## Research Overview (High Level)

Continual fine-tuning (e.g., LoRA adaptation across sequential tasks) faces a stability–plasticity dilemma: training on new data causes catastrophic forgetting, while fixed or periodic experience replay wastes compute and dilutes new-task gradients.

The accompanying research in [`research/`](research/) (*Geometric Sentinel Auditing: Timely Rehearsal in Adapter-Based Continual Learning*, Nassim Berrada, Unfolding Labs) shows that:
1. **Representational drift precedes accuracy collapse:** Auditing a small frozen pool of anchor inputs (*sentinels*) in a single forward pass (`2P` FLOPs/token) anticipates behavioral forgetting ahead of held-out accuracy drops.
2. **Scalar cosine drift is not enough:** Step-to-step cosine drift suffers from late-stage saturation (flatlining after reference resets while class margins collapse) and false alarms during benign null-space shifts.
3. **Manifold geometry separates benign vs. destructive drift:** Decomposing drift into task-subspace vs. orthogonal null-space components, Grassmannian subspace preservation ($\mathcal{S}_{\mathrm{subspace}}$), and the **Relative Manifold Entanglement Index ($\mathrm{MEI}_{\mathrm{rel}}$)** enables reliable, event-driven rehearsal.

To reproduce the original paper experiments and figures, see [`research/README.md`](research/README.md).

---

## Installation

```bash
pip install -e .
# Optional: Hugging Face Transformers + PEFT integration
pip install -e ".[hf]"
# Development / tests
pip install -e ".[dev]"
```

---

## Quickstart

```python
from geometric_sentinel import (
    AdaptiveController,
    ControllerConfig,
    RiskConfig,
    Sentinel,
    SentinelConfig,
)

# 1. Attach forward-only hooks to selected layers (auto-discovered by depth)
sentinel = Sentinel(
    model=model,
    tokenizer=tokenizer,
    config=SentinelConfig(
        layers="auto",          # ~50%, ~75%, ~95% depth
        grouping="auto",        # explicit -> clustered -> subspace_only
        sentinel_count=32,
        monitoring_interval=20,
    ),
)

# 2. Capture baseline geometry & estimate noise floor
sentinel.calibrate(anchor_dataset)

# 3. Create closed-loop controller (IDLE -> REHEARSE -> COOL)
controller = AdaptiveController(
    sentinel=sentinel,
    replay_dataset=retained_task_dataset,
    config=ControllerConfig(policy="adaptive_replay", monitoring_interval=20),
    risk_config=RiskConfig(calibration_mode="zscore", sensitivity="medium"),
)

# 4. Training loop
for step, batch in enumerate(train_loader):
    if controller.active_replay:
        replay_batch = controller.sample_replay(batch_size=len(batch) // 2)
        # Mix replay_batch into your training step

    train_step(batch)
    report = controller.step(step)  # automatically audits every monitoring_interval steps
```

---

## Architecture

- **`Sentinel` (`sentinel.py`)**: Manages sentinel datasets, registers lightweight `register_forward_hook`s only on target layers (avoiding `output_hidden_states=True` memory overhead), preserves `model.training` state, and runs under `torch.inference_mode()`.
- **`GeometryEngine` (`geometry.py`)**: Framework-agnostic math computing scalar drift, subspace/null-space decomposition ($D_{\mathrm{subspace}}, D_{\mathrm{nullspace}}, \mathcal{E}_{\mathrm{null}}$), Grassmannian alignment ($\mathcal{S}_{\mathrm{subspace}}$), $\mathrm{MEI}_{\mathrm{rel}}$, and optional last-token logit KL divergence. Uses Dual Gram SVD when $K < d$.
- **`RiskEngine` (`risk.py`)**: Converts raw geometric metrics into normalized risk scores and trigger decisions using 3-way threshold calibration.
- **`AdaptiveController` (`controller.py`)**: 3-state hysteresis FSM (`IDLE → REHEARSE → COOL`) with replay ratio scaling, cooldowns, `max_replay_fraction` safeguards, and JSON audit history export (`export_history()`).
- **`SentinelTrainerCallback` (`integrations/hf.py`)**: Drop-in Hugging Face `TrainerCallback` for logging sentinel telemetry during `Trainer.train()`.

---

## Configuration & Parameters

### 1. `SentinelConfig` (3-Tier Grouping Hierarchy)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `layers` | `"auto"` | Layer indices to hook, or `"auto"` to select ~50%, ~75%, and ~95% depth. |
| `decision_layers` | `"auto"` | Subset of `layers` used for MEI calculation (defaults to top 2 probe layers). |
| `sentinel_count` | `32` | Maximum number of sentinel examples to retain from `anchor_dataset`. |
| `max_length` | `96` | Max tokenization length for text sentinels (left-padded). |
| `rank_subspace` | `8` | Rank $r$ of the SVD task subspace projector $P_{\mathrm{ref}}$. |
| `grouping` | `"auto"` | **3-tier MEI grouping:**<br>• `"explicit"`: Uses `class_id`/`label`/`task`/`domain` tags for exact intra-class radius $R_M$ and margin $\Delta_{\mathrm{margin}}$.<br>• `"clustered"`: Runs spherical $k$-means on baseline activations during `calibrate()` for label-free instruction/generative tasks.<br>• `"subspace_only"`: Skips clustering and relies on $D_{\mathrm{subspace}}$ + Grassmannian $\mathcal{S}_{\mathrm{subspace}}$.<br>• `"auto"`: Picks `explicit` → `clustered` → `subspace_only` based on data. |
| `num_clusters` | `8` | Number of spherical $k$-means clusters when `grouping="clustered"`. |
| `track_logit_kl` | `False` | Also track last-token output logit KL divergence against baseline as a behavioral fallback. |
| `monitoring_interval` | `20` | Default step interval between audits. |

### 2. `RiskConfig` (3-Way Threshold Calibration)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `calibration_mode` | `"zscore"` | **3-way calibration:**<br>• `"zscore"`: Normalizes metrics against baseline $\mu, \sigma$ (seeded by `calibrate()` noise passes and updated via EWMA in `IDLE`).<br>• `"fixed"`: Uses explicit static thresholds (`tau_subspace`, `vel_subspace`, `tau_mei`, `mei_hysteresis`).<br>• `"percentile"`: Triggers when metrics exceed a rolling historical percentile (`percentile` over `window_size`). |
| `sensitivity` | `"medium"` | Preset (`"low"`, `"medium"`, `"high"`) mapping to z-score bounds (`3.5/1.5`, `2.5/1.0`, `1.8/0.7`) or percentile cutoffs (`98`, `95`, `90`). |
| `tau_subspace`, `vel_subspace` | `0.07`, `0.0161` | Subspace displacement and velocity thresholds for `calibration_mode="fixed"`. |
| `tau_mei`, `mei_hysteresis` | `1.521`, `0.16` | Relative MEI ceiling and post-rehearsal hysteresis delta for `calibration_mode="fixed"`. |
| `tau_logit_kl` | `None` | Optional KL-divergence threshold when `track_logit_kl=True`. |

### 3. `ControllerConfig` (State Machine & Safeguards)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `policy` | `"adaptive_replay"` | `"adaptive_replay"`, `"monitoring_only"` (never activates replay), or `"periodic"`. |
| `monitoring_interval` | `20` | Optimizer steps between `audit()` calls in `controller.step()`. |
| `rehearsal_windows` | `2` | Number of audit windows to remain in `REHEARSE` once triggered. |
| `cooldown_windows` | `2` | Mandatory `COOL` windows after rehearsal to prevent trigger chattering. |
| `base_replay_ratio` | `0.5` | Baseline fraction of batch slots allocated to replay during `REHEARSE`. |
| `max_replay_ratio` | `0.75` | Upper bound when `adaptive_ratio_scaling=True`. |
| `max_replay_fraction` | `None` | Optional cap on total fraction of training steps spent in `REHEARSE` (e.g., `0.25`). |

---

## Running Tests & Examples (CPU)

All tests and examples run on CPU with no GPU required:

```bash
# Run unit and end-to-end tests
pytest -v

# Toy 2-task MLP continual learning example
python examples/toy_continual_learning.py

# Hugging Face + PEFT LoRA example (defaults to tiny-gpt2 with offline fallback)
python examples/hf_lora_cpu_example.py
```
