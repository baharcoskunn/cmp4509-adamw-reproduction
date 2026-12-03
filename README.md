# Reproducing “Decoupled Weight Decay Regularization” (AdamW)

CMP4509 Introduction to Deep Learning, term project.
Original paper: Ilya Loshchilov and Frank Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019 ([OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7)).

| Part | Claim tested | Notebook | Runtime |
|---|---|---|---|
| 1. Theory and optimizer validation | L2 = weight decay for SGD (Prop. 1) but not for Adam (Prop. 2); Adam + L2 shrinks small-gradient weights more | [`part1/part1_theory.ipynb`](part1/part1_theory.ipynb) | ~1 min, CPU |
| 2. Learning rate × weight decay heatmap | _added separately_ | | |
| 3. Generalization of AdamW vs Adam + L2 | _added separately_ | | |

## How to run Part 1

1. Open `part1/part1_theory.ipynb` in Google Colab (File → Upload notebook, or open it from GitHub).
2. Select a CPU runtime (Runtime → Change runtime type → CPU).
3. Runtime → Run all.

The notebook needs only PyTorch, scikit-learn, NumPy, pandas and Matplotlib, which Colab already has. The Digits dataset ships with scikit-learn, so nothing is downloaded. It prints the library versions it used, runs every check and experiment with seeds 0, 1 and 2, and writes the numbers and the figure used in the report to `results/`:

| File | Content |
|---|---|
| `part1_equivalence.csv` | Experiment 1: SGD and Adam gap for λ′ = λ/α (mean, std, seeds) |
| `part1_l2_sweep.csv` | Experiment 1: Adam + L2 sweep over λ′, per seed, max-abs and relative L2 gaps |
| `part1_l2_sweep_diagnostic.csv` | Experiment 1b: largest parameter movement per run and where the max gap occurs |
| `part1_shrinkage.csv` | Experiment 2: raw final weight ratio per gradient-scale group |
| `part1_shrinkage_normalized.csv` | Experiment 2: normalized ratios |
| `part1_shrinkage_by_seed.csv` | Experiment 2: per-seed raw data |
| `part1_regularization.png` | Report figure (panels A–C) |

The committed `results/` folder holds the outputs of the run used in the report. Re-running on another PyTorch version can change the smallest gaps in the last digits but no conclusion.
