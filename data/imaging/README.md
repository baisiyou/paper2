# Imaging as a feature source (not a training target)

SRR never trains end-to-end on BUS/MRI pixels. Images are exported once into a
table, then frozen.

| Source | What we take | What we do **not** do |
|--------|----------------|------------------------|
| **I-SPY1 / ACRIN 6657** (public clinical line) | TCIA clinical+RFS + Chitalia 2022 radiomics xlsx | Download 76 GB DICOM or train a 3D CNN |
| **BUS folder** (institutional / BUS-CoT) | Handcrafted 2D intensity/shape/texture, or a **frozen** ImageNet encoder | Fine-tune EfficientNet/ViT on pixels |
| **MRI NIfTI** (optional later) | Same: slice-wise handcrafted or frozen encoder → patient mean | End-to-end 3D segmentation/diagnosis as the paper claim |

## I-SPY1 tables (recommended public cohort)

```bash
python scripts/download_ispy1_tables.py   # clinical xlsx + radiomics xlsx only
python scripts/prepare_ispy1.py           # join → data/imaging/ispy1/processed/cohort.csv
python experiments/run_pipeline.py --config configs/ispy1.yaml
```

- Endpoint: `rfs_ind` (recurrence-free survival event).
- Imaging: CaPTk radiomics on expert STV (histogram bins dropped).
- Trajectory flags: serial MRI longest diameter (baseline / 1–3d AC / inter-regimen / pre-surgery).

Cite TCIA + Hylton 2016 (RFS) + Chitalia 2022 (radiomics). CC BY 3.0.

## BUS / any PNG folder

```bash
python scripts/export_imaging_features.py \
  --images_dir data/imaging/bus/raw \
  --mode handcrafted \
  --patient_mean \
  --out data/imaging/bus/features.csv
```

Frozen-encoder ablation (still not trained):

```bash
python scripts/export_imaging_features.py \
  --images_dir data/imaging/bus/raw \
  --mode frozen --backbone efficientnet_b0 \
  --patient_mean \
  --out data/imaging/bus/features_frozen.csv
```

Join to an EHR table on `patient_id` and point `configs/*.yaml` at the fused CSV
(`source: csv`, `cohort_csv: ...`).

## MICCAI pixel track

Parked under `miccai/`. Not the MLHC selling point.
