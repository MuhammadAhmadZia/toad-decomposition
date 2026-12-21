# A Four-Factor Decomposition of Memory Compression in Boosted Tree Ensembles

Replication package, version 2 (journal version).

Published compression figures for compact tree ensembles bundle several
separate choices into one number. This package separates four factors and
measures each on its own: the learner, the model size settings, the storage
layout, and the coding of split thresholds and leaf values. Every fitted
ensemble is priced under a reimplementation of the layout of Herrmann et al.
(ICLR 2026), read from their source code, so arms that never touch the training
algorithm can be compared with arms that do, without forking LightGBM.

## What changed from version 1

- All eight benchmarks of Herrmann et al.: kin8nm, Wine Quality and 7-class
  Covertype are added, with multiclass support throughout.
- A train / validation / test split. Models are chosen on validation data and
  quality is reported on test data.
- A hybrid layout that stores each tree in whichever of the reference and
  succinct encodings is smaller, with one selector bit per tree.
- Edited models are scored by LightGBM itself: edited values are written back
  into the model text. An independent NumPy traversal checks this in the tests.
- 95% confidence intervals over seeds (log scale), Wilcoxon signed-rank tests
  with Holm correction at fixed budgets, a per-edit accuracy table, the depth of
  the matched-quality winners, and a variance decomposition of log stored size.
- Every matched-quality comparison uses the 255-bin models, because value coding
  is applied to those; a separate row shows what tuning the bin count adds.
- A bit-level encoder and decoder (`codec.py`) that write every layout out,
  read it back and re-score it, so counted sizes are checked against stored
  ones (`scripts/check_codec.py`).
- Figures are drawn at the final printed width as vector PDF.

## Install

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

## Reproduce

```bash
python -m pytest tests/ -q                                  # under a minute
python scripts/run_grid.py --ckpt checkpoints --cache cache  # the full grid
python scripts/make_results.py --ckpt checkpoints --out results --cache cache
python scripts/make_figures.py --results results --out figures
python scripts/make_methodology_figure.py figures/fig1_methodology.pdf  # and .png
python scripts/check_codec.py --cache cache --out results/codec_check.csv  # encode, decode, re-score
python scripts/check_float32_thresholds.py --cache cache --out results/float32_threshold_effect.csv
```

`run_grid.py` writes one checkpoint per (dataset, seed) cell, so an interrupted
run resumes. Use `--seeds 1` for a quick check, and `--datasets` to run a subset.
Set `TOAD_THREADS=1` to run two workers side by side on a two-core machine. On
Colab, use `notebooks/toad_v2_colab.ipynb`, which keeps everything on Google
Drive.

Checkpoints are keyed on dataset and seed, not on grid contents, so clear the
checkpoint folder after editing the grid in `src/toaddecomp/experiment.py`.

## Layout

```
src/toaddecomp/
  trees.py        parsing, traversal, writing edited values back into LightGBM
  accounting.py   reference, succinct and hybrid layouts, in bits
  coding.py       threshold clustering, leaf clustering, leaf quantisation
  data.py         benchmark loading with a cache, train/validation/test split
  metrics.py      accuracy, R-squared, adaptive ECE
  experiment.py   the grid, one checkpointed cell per dataset and seed
  analysis.py     matched-quality ratios, CIs, tests, depth table, decomposition
  figures.py      Figures 2 to 4
scripts/          run_grid, make_results, make_figures, make_methodology_figure, check_codec
tests/            predictor, accounting and encoder round-trip checks
docs/             what was read from source and what is a modelling choice
notebooks/        Colab runner
```

## Scope

Memory is counted, not measured on a device. Latency and energy are not
measured. The succinct and hybrid layouts add decode work at inference time
that is not measured here.

## License

MIT. See `LICENSE`.
