#!/usr/bin/env python3
"""Single entry point: canonical summaries → all paper tables + prose snippets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from srr.canonical_io import (  # noqa: E402
    CANONICAL_RUN,
    CERT_D_PATHS,
    CONFIG_PATHS,
    SUMMARY_PATHS,
    cert_scalars,
    load_patient_level,
)
from srr.canonical_registry import write_registry  # noqa: E402

COHORT_RUNS = [
    ("Synthetic", "configs/default.yaml"),
    ("METABRIC", "configs/metabric.yaml"),
    ("TCGA-BRCA", "configs/tcga.yaml"),
    ("I-SPY1", "configs/ispy1.yaml"),
]

AUX_RUNS = [
    ("tcga_gbm_ref", "configs/tcga_gbm_ref.yaml"),
    ("metabric_lr_ref", "configs/metabric_lr_ref.yaml"),
    ("metabric_lr_uncal_ref", "configs/metabric_lr_uncal_ref.yaml"),
]


def _run(cmd: list[str], label: str) -> None:
    print(f"=== {label} ===")
    subprocess.run(cmd, cwd=ROOT, check=True, env={**dict(__import__("os").environ), "PYTHONPATH": str(ROOT / "src")})


def _archive_cert_d() -> dict:
    out = ROOT / "outputs" / "canonical"
    out.mkdir(parents=True, exist_ok=True)
    archived = {}
    for label in ("METABRIC", "TCGA-BRCA"):
        pl = load_patient_level(label)
        raw = pl.get("cert_d")
        if not raw:
            raise RuntimeError(f"{label}: missing cert_d in summary")
        d = np.asarray(raw, dtype=float)
        path = CERT_D_PATHS[label]
        np.save(path, d)
        scal = cert_scalars(pl)
        archived[label] = {
            "path": str(path.relative_to(ROOT)),
            "n": int(len(d)),
            "mean_D_archived": float(np.mean(d)),
            "mean_D_summary": scal["mean_D"],
            "mean_match": abs(float(np.mean(d)) - scal["mean_D"]) < 0.002,
            "U_boot_summary": scal["U_boot"],
        }
    return archived


def _build_manifest(archived: dict) -> dict:
    tables = {}
    for cohort, path in SUMMARY_PATHS.items():
        if not path.exists():
            continue
        pl = load_patient_level(cohort)
        scal = cert_scalars(pl)
        tables[cohort] = {
            "summary": str(path.relative_to(ROOT)),
            "config": str(CONFIG_PATHS[cohort].relative_to(ROOT)),
            **scal,
        }
    return {
        **CANONICAL_RUN,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cohorts": tables,
        "cert_d_archive": archived,
        "registry": "outputs/canonical/registry.json",
        "table_sources": {
            "clinical_main": "paper/make_clinical_tables.py",
            "clinical_cert": "paper/make_cert_tables.py",
            "d_diagnostics": "paper/sync_canonical_tables.py",
            "synth_main": "paper/sync_prose.py",
            "leakage_control": "paper/sync_prose.py ← outputs/summary.json",
            "strong_ref_synth": "experiments/run_strong_ref_synth.py ← outputs/summary.json",
            "loss_ladder_fig": "paper/make_figures.py ← outputs/summary.json",
            "tcga_gbm_ref": "experiments/run_review_sens.py ← outputs/tcga_gbm_ref",
            "formal_ni_grid": "experiments/run_formal_ni_grid.py",
            "o3_null": "experiments/run_o3_null.py",
            "metabric_repeats": "experiments/run_metabric_repeats.py",
            "metabric_soft_repeats": "experiments/run_metabric_repeats.py (soft block)",
            "o3_k_sens": "experiments/run_o3_k_sensitivity.py",
            "action_recovery": "experiments/run_action_recovery.py",
            "ric_partition": "experiments/run_ric_partition.py",
        },
    }


def sync_all(*, skip_aux_pipeline: bool = False) -> None:
    py = sys.executable
    _run([py, str(ROOT / "paper" / "sync_canonical_tables.py")], "sync_canonical_tables")
    _run([py, str(ROOT / "experiments" / "run_formal_ni_grid.py")], "formal_ni_grid")
    for script in ("make_clinical_tables.py", "make_cert_tables.py"):
        _run([py, str(ROOT / "paper" / script)], script)
    _run([py, str(ROOT / "paper" / "make_figures.py")], "make_figures")
    _run([py, str(ROOT / "experiments" / "run_strong_ref_synth.py")], "strong_ref_synth")
    if not skip_aux_pipeline:
        for _tag, cfg in AUX_RUNS:
            if (ROOT / cfg).exists():
                _run([py, str(ROOT / "experiments" / "run_pipeline.py"), "--config", cfg], cfg)
    _run([py, str(ROOT / "experiments" / "run_review_sens.py")], "review_sens")
    _run([py, str(ROOT / "experiments" / "run_o3_null.py")], "o3_null")
    _run([py, str(ROOT / "experiments" / "run_o3_k_sensitivity.py")], "o3_k_sensitivity")
    _run([py, str(ROOT / "experiments" / "run_action_recovery.py")], "action_recovery")
    _run([py, str(ROOT / "experiments" / "run_metabric_repeats.py")], "metabric_repeats")
    _run([py, str(ROOT / "experiments" / "run_ric_partition.py")], "ric_partition")
    _run([py, str(ROOT / "experiments" / "run_ipcw_sensitivity.py")], "ipcw_sens")
    _run([py, str(ROOT / "paper" / "merge_appendix_tables.py")], "merge_appendix")
    write_registry()
    _run([py, str(ROOT / "paper" / "sync_prose.py")], "sync_prose")
    _run([py, str(ROOT / "paper" / "lint_canonical.py")], "lint_canonical")


def main() -> None:
    ap = argparse.ArgumentParser(description="Canonical run: pipeline + all table sync")
    ap.add_argument("--sync-only", action="store_true", help="Skip main cohort pipelines")
    ap.add_argument("--skip-aux-pipeline", action="store_true", help="Do not re-run auxiliary ref configs")
    args = ap.parse_args()
    py = sys.executable

    if not args.sync_only:
        for _name, cfg in COHORT_RUNS:
            _run([py, str(ROOT / "experiments" / "run_pipeline.py"), "--config", cfg], cfg)

    archived = _archive_cert_d()
    manifest = _build_manifest(archived)
    man_path = ROOT / "outputs" / "canonical" / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    sync_all(skip_aux_pipeline=args.skip_aux_pipeline or args.sync_only)
    print(f"Wrote {man_path} and registry")


if __name__ == "__main__":
    main()
