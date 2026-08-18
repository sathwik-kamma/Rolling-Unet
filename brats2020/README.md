# BraTS 2020 Rolling U-Net — Multi-Label Brain Tumor Segmentation

A PyTorch pipeline that segments brain tumors from multi-modal MRI (BraTS
2020) into three overlapping labels — whole tumor (WT), tumor core (TC), and
enhancing tumor (ET) — using the same Rolling U-Net architecture as the
[`covid19/`](../covid19/) project, adapted here with different input/output
channels (4-channel multi-modal MRI in, 3-channel multi-label logits out).

See the [repo root README](../README.md) for the shared paper citation and
background on rolling convolution filters.

A single base kernel is circularly shifted along the channel dimension to
generate the full filter bank, substantially cutting parameter count while
preserving representational capacity. This implementation replaces the
original loop-based filter construction with a vectorized circulant index
lookup for a ~10–50× GPU speedup.

## Pipeline overview

The notebook (`brats2020-rolling-unet.ipynb`) walks through the full
workflow end to end:

1. **Imports & configuration** — central `Config` class for all
   hyperparameters (batch size, epochs, LR, loss weights, split ratios).
2. **Seeding & reproducibility** — fixes seeds across NumPy/PyTorch/CUDA.
3. **Rolling UNet model** — vectorized rolling-convolution U-Net; 4-channel
   MRI input, 3-channel multi-label output (WT/TC/ET).
4. **Dataset & splitting** — loads `.h5` slices, extracts volume IDs, and
   performs a volume-level 70/15/15 train/val/test split (no patient
   leakage across slices).
5. **Loss** — combined Dice + weighted BCE loss.
6. **Evaluation metrics** — Dice, and 95th-percentile Hausdorff distance,
   computed per label (WT/TC/ET).
7. **Checkpointing** — full training-state save/resume (model, optimizer,
   scheduler, scaler, epoch, best val Dice) to survive Kaggle session
   timeouts.
8. **GPU memory logging & CSV logging** — per-epoch training telemetry.
9. **Training & validation loops** — mixed-precision (AMP), optional
   multi-GPU (`DataParallel`).
10. **Main training run** — with automatic batch-size halving on OOM.
11. **Checkpoint resume support** — restore from a previously uploaded
    Kaggle checkpoint dataset after a crash.
12. **Metrics & training curves** — plots loss/Dice curves, prints summary.
13. **Prediction visualization** — scans all test volumes, ranks slices by
    tumor size, and saves the top-N best slices (with and without overlay).
14. **Export** — zips all outputs (checkpoints, metrics, figures) for
    download.

## Dataset

Uses the public Kaggle dataset
[`awsaf49/brats2020-training-data`](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data),
a preprocessed 2D-slice (`.h5`) version of the BraTS 2020 training set. On
Kaggle, add that dataset to your notebook and the default `cfg.DATA_DIR`
path will resolve automatically. If running elsewhere, update
`Config.DATA_DIR` to point at your local copy.

To resume a crashed/interrupted training run, upload your previous
`/kaggle/working/output` folder as a Kaggle dataset and set
`Config.RESUME_DIR` to its input path.

## Outputs

Running the full notebook produces:

- Trained model checkpoints (`.pth`) with full resume state
- Per-epoch training/validation metrics (`.csv`)
- Training curve plots and an evaluation summary
- Best-slice prediction visualizations, with and without tumor overlay
- A single ZIP bundling all of the above for download

These are written to the working directory and are not tracked in git (see
the root `.gitignore`) since they're large and regenerable.
