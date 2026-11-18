# Geometric Sentinel Auditing for Timely Rehearsal in Adapter-Based Continual Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official implementation and experimental artifact repository for the paper:  
**"Geometric Sentinel Auditing for Timely Rehearsal in Adapter-Based Continual Learning"**  
*Nassim Berrada (Unfolding Labs)* — `nassim@unfoldinglabs.ai`

---

## 📌 Overview

Continual adaptation of large language models using parameter-efficient fine-tuning (LoRA) faces an operational dilemma: updating an adapter on a continuous data stream causes catastrophic forgetting, yet standard experience replay relies on **static mixing** or **blind periodic schedules** that waste compute and degrade incoming task plasticity.

**Geometric Sentinel Auditing** converts timely rehearsal into a lightweight, event-driven detection problem:
1. **Prospective Lead Time:** Auditing last-token activations of a small frozen pool of anchor prompts (*sentinels*, $K=32$) in a forward-only pass ($2P$ FLOPs/tok at layer $l=18$) anticipates behavioral degradation by **$\Delta t = +10$ gradient steps** before accuracy collapses.
2. **The Scalar Drift Paradox:** Step-to-step cosine displacement flatlines following local reference resets, remaining silent while class boundaries quietly compress. In addition, benign syntactic shifts cause harmless rotations that trigger false alarms under naive scalar metrics.
3. **Manifold Geometry Resolution:** We decompose representations into low-rank task subspaces, Grassmannian angles ($\mathcal{S}_{\mathrm{subspace}}$), and the scale-invariant **Relative Manifold Entanglement Index ($\mathrm{MEI}_{\mathrm{rel}}$)**, capturing intra-class dispersion relative to inter-class nearest-neighbor margins.
4. **Pareto Dominance:** Closing the loop with a 4-state hysteresis controller secures a **$+2.8\,\mathrm{pp}$ retention gain** over scalar tracking ($74.8\%$ vs. $72.0\%$) with negligible plasticity cost ($79.6\%$ vs. $80.2\%$), strictly dominating periodic and loss-forecasting baselines at a lower compute footprint ($146\text{k}$ GFLOPs).

---

## 📂 Repository Structure

```text
├── main.py                     # Unified CLI pipeline for all benchmarks and ablations
├── requirements.txt            # Minimal Python dependencies
├── paper/                      # LaTeX source, style files, and figures
│   ├── main.tex
│   ├── references.bib
│   └── figures/
├── runs/                       # Experimental run artifacts (checkpoints, metrics, plots)
│   └── canonical/
│       ├── checkpoints/        # Converged Skill A adapter weights
│       ├── results/            # JSON trace logs and silence diagnostics
│       └── frozen_thresholds.json
└── README.md
```

---

## ⚙️ Environment Setup

### Prerequisites
* Linux / CUDA-compatible environment (validated on NVIDIA T4 16GB)
* Python 3.10+
* PyTorch 2.4+ and CUDA 12.x

### Installation
```bash
# Clone the repository
git clone https://github.com/unfolding-labs/geometric-sentinel-auditing.git
cd geometric-sentinel-auditing

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

*Minimal dependencies (`requirements.txt`):*
```text
torch>=2.4.0
transformers>=4.44.0
peft>=0.12.0
datasets>=2.20.0
numpy>=1.26.0
matplotlib>=3.8.0
scipy>=1.13.0
```

---

## 🚀 Reproducing Experiments

The entire benchmark suite runs through `main.py`. Evaluation preserves a strict **prompt-slot invariant** ($B=4, S=20$ steps/chunk, $M=30$ chunks = $2{,}400$ total prompt slots) on `Qwen/Qwen2.5-0.5B` (LoRA $r=16, \alpha=32$).

### 1. Independent Calibration Phase
Derive and freeze operational tripwire thresholds on an independent seed (`seed=1042`):
```bash
python main.py --exp calibrate --model_id Qwen/Qwen2.5-0.5B --device cuda
```
*Outputs `runs/<run_id>/frozen_thresholds.json`.*

---

### 2. Core Empirical Results (Section 4)

#### Exp 4.1: The Early-Warning Phenomenon (Fig. 3)
Tracks unmitigated sentinel drift synchronously against validation loss and accuracy collapse:
```bash
python main.py --exp 4.1 --run_dir runs/canonical
```

#### Exp 4.2: The Scalar Drift Paradox (Fig. 4)
Benchmarks scalar sentinel probing against `no_replay`, `uniform_20`, `periodic_c3`, and `sample_forecasting`:
```bash
python main.py --exp 4.2 --run_dir runs/canonical
```

#### Exp 4.3: Cross-Regime Geometric Diagnosis (Fig. 5)
Contrasts Regime 1 (`Banking77 -> CLINC150`, semantic clash) against Regime 2 (`MNLI -> SNLI`, syntactic shift):
```bash
python main.py --exp 4.3 --regime all --run_dir runs/canonical
```

#### Exp 4.4: Closed-Loop Manifold Pareto Dominance (Fig. 6)
Executes the closed-loop manifold controller with dual subspace and $\mathrm{MEI}_{\mathrm{rel}}$ tripwires:
```bash
python main.py --exp 4.4 --run_dir runs/canonical
```

---

### 3. Ablation Studies (Section 5)

#### Exp 5.1: Probe Depth, Pool Size $K$, and MEI Sample Sensitivity (Fig. 7)
```bash
python main.py --exp 5.1 --run_dir runs/canonical
```

#### Exp 5.2: Rehearsal Actuation Dynamics (Fig. 8)
Sweeps mixing ratio $\alpha \in [0.0, 1.0]$, window size $W$, and cooldown $C$:
```bash
python main.py --exp 5.2 --sweep all --run_dir runs/canonical
```

#### Exp 5.3: Causal Timing Sweep & Static Threshold Frontier (Fig. 9)
Evaluates interventional delay $\delta \in \{0, 1, 2, 3\}$ chunks post-detection and static tripwire sweeps:
```bash
python main.py --exp 5.3 --sweep delay tau --run_dir runs/canonical
```

---

### 4. Fast Plot Regeneration
To re-render all publication figures from pre-computed JSON metric traces without retraining:
```bash
python main.py --exp all --plot_only --run_dir runs/canonical
```
Generated vector PDFs and high-res PNGs are saved to `runs/canonical/figures/`.

---

## 📊 Summary of Main Results

| Policy | Skill A Retention (%) | Skill B Acquisition (%) | Stream AUC | RAR | Total GFLOPs | Replay Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_replay` | 42.5 | **81.2** | 0.485 | 0.509 | **124,180** | 0 |
| `sample_forecasting` | 64.5 | **81.2** | 0.668 | 0.772 | 171,230 | 13,440 |
| `random_matched` | 68.5 | 76.5 | 0.691 | 0.820 | 130,210 | 17,280 |
| `periodic_c3` | 72.0 | 80.0 | 0.724 | 0.862 | 132,450 | 21,760 |
| `uniform_20` | **78.0** | 77.8 | **0.782** | **0.934** | 132,010 | 32,640 |
| `sentinel_probing` (Scalar) | 72.1 | 80.2 | 0.731 | 0.863 | 149,820 | 17,280 |
| **`sentinel_probing_manifold`** | **74.8** | 79.6 | 0.752 | 0.896 | 146,120 | 17,280 |

*All runs evaluated on `Qwen2.5-0.5B` under strict prompt-slot budgeting (2,400 total prompt slots).*

---

## 🧮 Compute Accounting

We calculate cumulative compute using standard parameter-token floating point operations:
$$\mathrm{FLOPs}_{\mathrm{total}} = 6P \cdot T_{\mathrm{base}} + 6P \cdot T_{\mathrm{replay}} + 2P \cdot T_{\mathrm{sentinel}}$$
* **Forward-only sentinel probe:** $2P \text{ FLOPs/tok}$ (avoids backward passes and KV-caching).
* **Dual Gram SVD optimization:** Computes eigendecomposition on $G = \bar{H}\bar{H}^T \in \mathbb{R}^{32 \times 32}$ rather than the $896 \times 896$ sample covariance, yielding a **$610\times$ theoretical speedup** ($<0.2\,\mathrm{ms}$ latency overhead per chunk).

---

## 📝 Citation

If you find this codebase or paper useful in your research, please cite:

```bibtex
@article{berrada2026geometric,
  title     = {Geometric Sentinel Auditing for Timely Rehearsal in Adapter-Based Continual Learning},
  author    = {Berrada, Nassim},
  year      = {2026}
}
```

---

## 📄 License
This repository is released under the [MIT License](LICENSE).
