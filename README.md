# Recoverability audit for clinical model stacks

Code for the JBI manuscript *When should we route? A recoverability audit for changing a clinical reference model in breast cancer recurrence prediction*.

Repository: [https://github.com/baisiyou/paper2](https://github.com/baisiyou/paper2)

This is a **governance / recoverability audit**, not a new fusion architecture. Primary operational margin \(\gamma=0.01\). Primary soft candidate: Cal simplex mixture-NLL ensemble. Logistic stacking and MoE are sensitivity only.

Reported numbers used **scikit-learn 1.9.0**.

## What is not in this repo

- METABRIC / TCGA / I-SPY1 patient tables (obtain from the original distributors).
- Raw imaging. I-SPY1 uses public clinical + radiomics tables only.
- Experiment `outputs/` (regenerate with the commands below).
- The parked `miccai/` pixel track (not part of this paper).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prepare cohorts (after placing source files where the scripts expect them):

```bash
python scripts/prepare_metabric.py
python scripts/prepare_tcga.py
python scripts/download_ispy1_tables.py && python scripts/prepare_ispy1.py
```

## Holdout runs (seed 7)

```bash
python experiments/run_pipeline.py --config configs/metabric.yaml
python experiments/run_pipeline.py --config configs/tcga.yaml
python experiments/run_pipeline.py --config configs/ispy1.yaml
```

## Paper tables

```bash
python experiments/make_metabric_repeats_table.py   # Table 7, including L_soft-gated
cd paper/jbi
tectonic --keep-intermediates --keep-logs main.tex
tectonic --keep-intermediates --keep-logs supplement.tex
```

100-split mix-NLL audit (does not refit the hard router):

```bash
python experiments/rerun_repeats_mixnll.py
python experiments/make_metabric_repeats_table.py
```

## Layout

| Path | Role |
|------|------|
| `src/srr/` | Baselines, calibration, SRR router, mix-NLL, certificates |
| `configs/` | METABRIC / TCGA / I-SPY1 / synthetic |
| `experiments/` | Pipeline, 100-split audit, table generators |
| `scripts/` | Cohort preparation |
| `paper/jbi/` | JBI manuscript + supplement |

## License for data

Source cohorts remain under METABRIC, TCGA, and TCIA/I-SPY1 (CC BY 3.0 for the I-SPY1 tables) licenses. Do not redistribute derived `cohort.csv` files from this repository.
