# Reproducing “Decoupled Weight Decay Regularization” (AdamW)

CMP4509 Introduction to Deep Learning, term project.
Original paper: Ilya Loshchilov and Frank Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019 ([OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7)).

| Part | Claim tested | Notebook | Runtime |
|---|---|---|---|
| 1. Theory and optimizer validation | L2 = weight decay for SGD (Prop. 1) but not for Adam (Prop. 2); Adam + L2 shrinks small-gradient weights more | [`part1/part1_theory.ipynb`](part1/part1_theory.ipynb) | ~1 min, CPU |
| 2. Learning rate × weight decay heatmap (paper Fig. 2) | With Adam + L2 the best weight decay shifts with the learning rate; with AdamW it stays fixed | [`part2/part2_lr_wd_heatmap.ipynb`](part2/part2_lr_wd_heatmap.ipynb) | ~72 s per run on a T4 GPU, 120 runs (~2.5 h) |
| 3. Generalization of AdamW vs Adam + L2 (paper Sec. 4.3, Fig. 3; Sec. 4.4) | With the weight decay tuned per method at lr = 1e-3, AdamW reaches a lower test error than Adam + L2 (paper: ~15% relative) | [`part3/part3_generalization.ipynb`](part3/part3_generalization.ipynb) | ~77 s per run on a T4 GPU, 18 runs (~25 min) |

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

## How to run Part 2

1. Open `part2/part2_lr_wd_heatmap.ipynb` in Google Colab and select a **T4 GPU** runtime (Runtime → Change runtime type → T4 GPU). On Kaggle: Settings → Accelerator → GPU T4, Internet on.
2. Runtime → Run all, and allow Google Drive access when asked. Results are written to `MyDrive/CMP4509_AdamW/results/`, so if the session disconnects, Run all again continues where it stopped.
3. CIFAR-10 is downloaded by torchvision on the first run.

Setup: a 6-layer CNN (~1.1M parameters) on CIFAR-10 with a fixed 45k/5k train/validation split and the 10k test set; 15 epochs, batch size 128, cosine schedule; seeds 0, 1 and 2. Main grid: learning rate ∈ {1e-4, 3e-4, 1e-3, 3e-3} × 4 weight-decay values per method (96 runs), plus one edge-check column per method (AdamW λ = 3e-3, Adam + L2 λ′ = 3e-2; 24 runs). Each run takes about 72 s on a T4. Hyperparameters are chosen on the **validation** error; the test error is reported only for the selected settings.

**Reusing our results without retraining.** Training cells skip every (method, lr, wd, seed) that is already in the CSVs. Copy `part2/results/part2_grid_val.csv` and `part2/results/part2_grid_ext.csv` into `MyDrive/CMP4509_AdamW/results/` (or into `results/` next to the notebook when running outside Colab) and Run all: the notebook only rebuilds the heatmaps and tables.

| File | Content |
|---|---|
| `part2_grid_val.csv` | Main grid, 96 runs: method, lr, wd, seed, train loss, validation error, test error |
| `part2_grid_ext.csv` | Edge-check column, 24 runs, same columns |
| `part2_heatmaps_final.png` | Report figure: validation-error heatmaps for Adam + L2 and AdamW (mean over 3 seeds) |

## How to run Part 3

1. Open `part3/part3_generalization.ipynb` in Google Colab and select a **T4 GPU** runtime (Runtime → Change runtime type → T4 GPU).
2. Runtime → Run all, and allow Google Drive access when asked. Results are written to `MyDrive/CMP4509_AdamW/results/part3/`. If the session disconnects, Run all again continues where it stopped (finished runs are read from `part3_runs.csv`).
3. CIFAR-10 is downloaded by torchvision on the first run (about 30 minutes through Colab's slow connection) and then copied to `MyDrive/CMP4509_AdamW/data`, so later sessions skip the download. The notebook uses the same data split (seed 12345), model, `MyAdam` optimizer, augmentation and cosine schedule as Part 2.

Setup: lr = 1e-3 for Adam, Adam + L2 and AdamW; weight decay 1e-3 for Adam + L2 (λ′) and AdamW (λ), which are the values with the lowest **validation** error at lr = 1e-3 in the Part 2 grid; 15 epochs, batch size 128; seeds 0–4 (SGD with momentum, an *untuned* reference: seeds 0–2). Validation error and training loss (on a fixed 5,000-image subset of the training data, without augmentation) are recorded after every epoch. The test error is computed once at the end of each run, for the last-epoch model.

The notebook reports the main claim (paired AdamW vs Adam + L2 test error), the same-training-loss comparison, the effect of L2 on plain Adam, and a mechanism check (median weight ratio against plain Adam by gradient-scale group, the CIFAR-10 version of Part 1, Experiment 2).

**Results of the run used in the report** are in `part3/results/`: `part3_summary.txt` (the notebook's printed summary: all numbers) and `screenshots/` (the Colab output and figures of that run). The full CSVs and figures that the notebook writes (`part3_runs.csv`, `part3_curves.csv`, `part3_table.csv`, `part3_fig3.png`, `part3_mechanism.png`, `part3_mechanism.csv`) are produced when you run it.

| File written to `results/part3/` | Content |
|---|---|
| `part3_runs.csv` | One row per run: method, seed, lr, wd, training loss, validation error, test error, seconds |
| `part3_curves.csv` | One row per epoch and run: validation error/loss, training loss |
| `part3_table.csv`, `part3_summary.txt` | Final table and all reported numbers |
| `part3_fig3.png` | Validation error and training loss curves, validation error against training loss (small version of the paper's Figure 3) |
| `part3_mechanism.csv`, `part3_mechanism.png` | Weight ratio by gradient-scale group |

Headline numbers (test error, mean ± std): AdamW 9.21 ± 0.27 %, Adam + L2 10.04 ± 0.16 %, Adam 10.88 ± 0.34 %; Adam + L2 minus AdamW = 0.83 ± 0.22 points, AdamW better in 5 of 5 paired seeds (8.3 % relative; the paper reports about 15 % with a much larger network and 1800 epochs).

## Notes

- Colab and Kaggle free GPUs were used; every scale-down from the paper is listed in the report.
