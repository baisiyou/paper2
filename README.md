# Recoverability audit for clinical model stacks

Code for *When Should We Replace a Recurrence Risk Model?* — a recoverability audit
for gated selective prediction in breast cancer recurrence (JAMIA submission draft).

Repository: [https://github.com/baisiyou/paper2](https://github.com/baisiyou/paper2)

This is a **governance / recoverability audit**, not a new fusion architecture.
Primary operational margin \(\gamma=0.01\). Primary soft candidate: Cal simplex
mixture-NLL ensemble. Logistic stacking and MoE are sensitivity only.

Reported numbers used **scikit-learn 1.9.0**.

## What is not in this repo

- METABRIC / TCGA / I-SPY1 patient tables (obtain from the original distributors).
- Raw imaging. I-SPY1 uses public clinical + radiomics tables only.
- Experiment `outputs/` (regenerate with the commands below).
- Full `paper/main.tex` (local authoring copy; JAMIA draft in `paper/jamia/`).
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

## Canonical pipeline (single entry point)

```bash
# Full cohort runs + all table sync + lint
PYTHONPATH=src python experiments/run_canonical.py

# Regenerate tables from existing outputs only
PYTHONPATH=src python experiments/run_canonical.py --sync-only --skip-aux-pipeline
```

## Holdout runs (seed 7)

```bash
PYTHONPATH=src python experiments/run_pipeline.py --config configs/metabric.yaml
PYTHONPATH=src python experiments/run_pipeline.py --config configs/tcga.yaml
PYTHONPATH=src python experiments/run_pipeline.py --config configs/ispy1.yaml
PYTHONPATH=src python experiments/run_pipeline.py --config configs/default.yaml
```

## Key experiments

| Script | Output |
|--------|--------|
| `run_metabric_repeats.py` | Hard + soft repeated-split audit (`paper/tables/metabric_*_repeats.tex`) |
| `run_o3_null.py` / `run_o3_k_sensitivity.py` | O3 seed-null calibration + K-sensitivity |
| `run_action_recovery.py` | Simulator action recovery (Table + Figure) |
| `run_review_sens.py` | TCGA GBM ref, IPCW, legacy ref sensitivities |
| `run_ric_partition.py` | Finite-partition plug-in ceiling |

## JAMIA manuscript

```bash
cd paper/jamia
tectonic main.tex
tectonic supplement.tex
```

See `paper/jamia/SUBMISSION.md` for ScholarOne checklist and Word export notes.

## Layout

| Path | Role |
|------|------|
| `src/srr/` | Baselines, calibration, SRR router, mix-NLL, certificates, canonical I/O |
| `configs/` | METABRIC / TCGA / I-SPY1 / synthetic + sensitivity configs |
| `experiments/` | Pipeline, canonical orchestrator, audits, table generators |
| `scripts/` | Cohort preparation |
| `paper/jamia/` | JAMIA main + supplement + cover letter |
| `paper/tables/` | Auto-generated LaTeX tables (synced from `outputs/`) |
| `tests/` | Unit tests for bootstrap UCB, phase-2, ref calibration |

## License for data

Source cohorts remain under METABRIC, TCGA, and TCIA/I-SPY1 (CC BY 3.0 for the
I-SPY1 tables) licenses. Do not redistribute derived `cohort.csv` files from this
repository.
