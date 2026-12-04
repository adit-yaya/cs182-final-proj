# Muon spectral filtering

Compare eight momentum filters and an all-Adam baseline on FineWeb with a fixed 4096-token BPE.

## Environment

Use Python 3.11 on a Mac with PyTorch MPS support. Install dependencies with `python -m pip install -r requirements.txt`.

## Run

`python -u scripts/run_w256.py` runs all configurations. To split the sweep, use e.g. `python -u scripts/run_w256.py --methods ns5 pe3 pe5 --seeds 24 25 26`. See `--help` for all method names.

Each run uses width 256, six blocks, eight heads, context 512, batch 12, and 10,000 updates. Validation uses 40 fixed batches every 100 steps. Each Muon method sweeps LRs 0.002, 0.005, 0.01, 0.02. Adam uses LR 0.001 and zero decay for auxiliary parameters and in the all-Adam baseline. Training uses FP32. Exact and regularized polar updates compute their SVD on CPU. PE uses its initial normalization margin and removes coefficient safety scaling on the last executed iteration.

Runs write to results/CONFIG/seedN. Completed runs are skipped. Move an interrupted output directory aside before retrying. Run `python scripts/analyze.py` to generate training and validation loss plots (mean and sample SD across seeds) and per-matrix spectral metrics.
