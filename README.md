# Muon spectral filtering

Compare momentum filters on FineWeb using a six-block, width-256 transformer with a fixed 4,096-token BPE tokenizer and a context length of 512.

## Reproduce the reported runs

Use Python 3.11 with a CUDA GPU and install dependencies from the repo root.

```sh
python -m pip install -r requirements.txt
```

The commands below use BF16 mixed precision, seeds 24–26, and the pinned FineWeb revision in the launcher. Each run processes 73,728,000 training tokens.  

```sh
common="ns5 pe5 tikh_0 tikh_1e-8 tikh_1e-4 tikh_1e-2 pe3 adam"

python -u scripts/run_sweep.py --device cuda --precision bf16-mixed \
  --batch 24 --steps 6000 --methods $common \
  --lrs 0.002 0.005 0.01 0.02 --seeds 24 25 26

python -u scripts/run_sweep.py --device cuda --precision bf16-mixed \
  --batch 48 --steps 3000 --methods $common \
  --lrs 0.002 0.005 0.01 0.02 --seeds 24 25 26

python -u scripts/run_sweep.py --device cuda --precision bf16-mixed \
  --batch 96 --steps 1500 --methods $common \
  --lrs 0.002 0.005 0.01 0.02 --seeds 24 25 26
```

We select each method's LR by the lowest mean final validation loss over the three seeds. 

Each run saves per-update training loss, validation loss every 100 updates, and momentum spectra to `results/CONFIG/seedN`. Completed runs are skipped.

## Analyze the results

Run `python scripts/analyze.py` to generate aggregate loss curves and a per-matrix spectral CSV from run folders directly under `results/`. 

To run on Colab, open `colab.ipynb` and choose a GPU runtime. Set the notebook's batch sizes, methods, and learning rates to match the commands above. It mounts Google Drive and saves runs under `MyDrive/cs182-muon-batch-sweep`.

## Released checkpoints and results 

Model checkpoints and collected loss and spectrum data are shared here: https://drive.google.com/file/d/1v4scj0hO2FvQFQxAlndlyGS5UQs960uz/view?usp=sharing
