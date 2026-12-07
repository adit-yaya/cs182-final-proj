# Reproduce the V2 batch and spectral analysis

## Environment

Use the repository's Python 3.11 environment and dependencies:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Input archives

Obtain these existing exports separately; they are intentionally not committed because together they are about 7.3 GB:

- Both `best_lr-20261207T014620Z-1-*.zip` parts (three seeds, all best-LR methods).
- All three `cs182-muon-batch-size-20261207T063836Z-1-*.zip` parts (batches 4 and 96).

The defaults look for matching names in `../Downloads`. To use another location, pass the archive paths explicitly:

```sh
.venv/bin/python scripts/complete_v2_report.py \
  --best-archives /data/best_lr-...-001.zip /data/best_lr-...-002.zip \
  --batch-archives /data/batch-...-001.zip /data/batch-...-002.zip /data/batch-...-003.zip \
  --out results/final-analysis/v2-report
```

The script processes saved captures and loss histories only; it does not train models. It writes tables and figures to `--out`, overwriting files with matching names. The report documents the analyses and validation-data limitations.
