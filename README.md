# DAC: Dual-Granularity Adaptive Calibration

Official PyTorch implementation of:

> **DAC: Dual-Granularity Adaptive Calibration via Per-Sample Uncertainty for CNN–Transformer Medical Image Classification**  
> Rohul Amin, Md. Mehedi Rahman Rana, Sumya Aktar  
> *Department of CSE, Bangladesh Army University of Science and Technology (BAUST)*  
> *Department of CSE, Rajshahi University of Engineering and Technology (RUET)*

---

## Overview

DAC reframes CNN–Transformer fusion as a **per-sample prediction reliability calibration problem**. Instead of fixed or feature-conditioned fusion weights, it estimates the reliability of each branch for every input using three complementary signals and routes trust accordingly.

| Component | Description | Equation |
|---|---|---|
| Predictive Entropy | Aleatoric uncertainty per branch | Eq. 4 |
| Jensen–Shannon Divergence | Inter-branch epistemic disagreement | Eq. 5 |
| EMA Feature Consistency | Out-of-distribution detection per branch | Eqs. 6–7 |
| CGCG Gate | 5→2 MLP producing per-sample fusion weights | Eqs. 8–9 |
| Adaptive Prototype Classifier | Distance-based calibrated classification | Eq. 11 |
| Reliability Calibration Loss | Supervises gate toward oracle branch assignment | Eq. 14 |

---

## Results

### HAM10000 (7-class skin lesion, n=10,015)

| Method | Acc (%) | AUC | Macro-F1 | ECE |
|---|---|---|---|---|
| EfficientNet-B4 | 87.91 | 0.944 | 0.870 | — |
| ConvNeXt-V2 | 91.20 | 0.958 | 0.887 | — |
| TransFuse | 90.10 | 0.951 | 0.878 | — |
| **DAC (ours)** | **93.74** | **0.976** | **0.921** | **0.031** |

### Kermany Retinal OCT (4-class, n=92,484)

| Method | Acc (%) | AUC | Macro-F1 | ECE |
|---|---|---|---|---|
| EfficientNet-B4 | 95.20 | 0.989 | 0.951 | — |
| ConvNeXt-V2 | 96.40 | 0.992 | 0.963 | — |
| TransFuse | 96.20 | 0.992 | 0.961 | — |
| **DAC (ours)** | **98.30** | **0.997** | **0.982** | **0.018** |

### Backbone generalisation (Table 4)

| Config | CNN | ViT | Avg Acc | DAC Acc | ΔAcc |
|---|---|---|---|---|---|
| DAC-A | EfficientNet-B3 | DINOv2-small | 88.62 | 93.74 | +5.12 |
| DAC-B | ConvNeXt-V2-T | ViT-B/16 | 90.31 | 94.58 | +4.27 |
| DAC-C | MaxViT-T | Swin-B | 89.87 | 94.11 | +4.24 |

---

## Repository structure

```
DAC-release/
├── configs/              # YAML experiment configs
│   ├── dac_a_ham10000.yaml
│   ├── dac_a_kermany.yaml
│   ├── dac_b_ham10000.yaml
│   └── dac_c_ham10000.yaml
├── data/                 # Dataset classes and DataLoader factories
│   ├── ham10000.py       # HAM10000 with stratified 80/10/10 split
│   └── kermany.py        # Kermany OCT with official splits
├── models/               # Model components
│   ├── branches.py       # CNN and ViT branch constructors
│   ├── gate.py           # CGCG — reliability cues + MLP gate (Eqs. 4–9)
│   ├── classifier.py     # Adaptive Prototype Classifier (Eqs. 10–11)
│   └── dac.py            # Full DACModel assembling all components
├── losses/
│   └── dac_loss.py       # L_CE + L_ECE + L_rel + L_div (Eqs. 12–15)
├── engine/
│   ├── trainer.py        # Training loop — Algorithm 1
│   └── evaluator.py      # Test-set evaluation (all paper metrics)
├── utils/
│   ├── ema.py            # EMA feature bank (Eqs. 6–7)
│   ├── metrics.py        # Accuracy, Macro-F1, AUC, ECE
│   └── seed.py           # Deterministic seeding
├── scripts/
│   ├── train.py          # Training entrypoint
│   ├── evaluate.py       # Evaluation entrypoint
│   └── run_ablation.py   # Reproduces all 10 rows of Table 3
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/<your-username>/DAC-release.git
cd DAC-release
pip install -r requirements.txt
```

Tested on Python 3.10, PyTorch 2.1, CUDA 12.1. Training uses a single NVIDIA A100 80 GB; DAC-A on HAM10000 takes ~2.5 hours.

---

## Datasets

**HAM10000** — download from Kaggle:  
`https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000`

Expected layout:
```
data/ham10000/
  HAM10000_images_part_1/   *.jpg
  HAM10000_images_part_2/   *.jpg
  HAM10000_metadata.csv
```

**Kermany Retinal OCT** — download from Kaggle:  
`https://www.kaggle.com/datasets/paultimothymooney/kermany2018`

Expected layout:
```
data/kermany/
  train/  CNV/  DME/  DRUSEN/  NORMAL/
  val/    CNV/  DME/  DRUSEN/  NORMAL/
  test/   CNV/  DME/  DRUSEN/  NORMAL/
```

Update `root` in the YAML configs to point to your local paths, or pass `--data_root` at runtime.

---

## Training

```bash
# DAC-A on HAM10000 (primary config)
python scripts/train.py --config configs/dac_a_ham10000.yaml

# DAC-A on Kermany OCT
python scripts/train.py --config configs/dac_a_kermany.yaml

# Backbone generalisation
python scripts/train.py --config configs/dac_b_ham10000.yaml
python scripts/train.py --config configs/dac_c_ham10000.yaml

# Override data root without editing the config
python scripts/train.py --config configs/dac_a_ham10000.yaml \
  --data_root /path/to/ham10000 --device cuda:0
```

Best checkpoint and training history are saved to `checkpoints/<experiment_name>/`.

---

## Evaluation

```bash
python scripts/evaluate.py \
  --config configs/dac_a_ham10000.yaml \
  --checkpoint checkpoints/dac_a_ham10000/best_checkpoint.pt
```

Prints Acc, AUC, Macro-F1, ECE, per-class F1, mean gate weights [r_L, r_G], and saves `test_results.json` alongside the checkpoint.

---

## Ablation study

Reproduces all 10 rows of Table 3:

```bash
python scripts/run_ablation.py \
  --data_root data/ham10000 \
  --device cuda:0 \
  --output ablation_results.json
```

---

## Key hyperparameters

| Hyperparameter | Value | Notes |
|---|---|---|
| Optimizer | AdamW | lr=1e-4, wd=0.01 |
| Scheduler | CosineAnnealingLR | T_max=27, eta_min=1e-6 |
| Batch size | 32 | |
| Max epochs | 30 | Early stop patience=6 |
| λ₁ (L_ECE) | 0.4 | |
| λ₂ (L_rel) | 0.1 | |
| λ₃ (L_div) | 0.05 | |
| EMA momentum | 0.99 | |
| η (L_rel stability) | 0.1 | |
| Prototype dim | 512 | |
| Warmup epochs | 3 | Linear warmup |

---

## Citation

If you use this code, please cite:

```bibtex
@article{amin2025dac,
  title   = {{DAC}: Dual-Granularity Adaptive Calibration via Per-Sample
             Uncertainty for {CNN}--Transformer Medical Image Classification},
  author  = {Amin, Rohul and Rana, Md. Mehedi Rahman and Aktar, Sumya},
  year    = {2025}
}
```

---

## License

MIT License. See `LICENSE` for details.
