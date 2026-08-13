#!/usr/bin/env python3
"""Print paper-ready numbers from summary.json files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(p: Path):
    return json.loads(p.read_text())


def fmt(x, nd=3):
    return f"{x:.{nd}f}" if x == x else "---"


def synth_block(s):
    pl = s["patient_level"]
    leak = s.get("admission_level_leaky", {})
    m = pl["metrics"]
    opp = pl["opportunity"]
    print("=== SYNTHETIC (patient-level test) ===")
    print(
        f"Δhind={fmt(opp['delta_hindsight'])} Δpop={fmt(opp.get('delta_pop_hat', opp.get('delta_pop')))} "
        f"Δfs={fmt(opp.get('delta_fs_hat'))} Δest={fmt(opp.get('delta_est'))} Δinfo={fmt(opp.get('delta_info'))}"
    )
    for k in ["ref", "moe_gate", "weighted_ensemble", "stacking", "crr", "srr", "O_RIC", "O_RIC_star", "O3_hindsight"]:
        if k in m:
            print(f"  {k}: NLL={fmt(m[k]['nll'])} Brier={fmt(m[k]['brier'])} AUROC={fmt(m[k]['auroc'])}")
    boot = pl.get("bootstrap_crr_minus_ref_nll") or {}
    print(f"  CRR−ref ΔNLL={fmt(boot.get('delta'))} CI={boot.get('ci95')}")
    print(f"  cert={pl.get('crr_certified')} B_cert={fmt(pl.get('B_cert'))}")
    print(f"  RIC gap closed CRR={fmt(pl.get('o3_gap_closed_crr'), 3)}")
    if leak:
        lm = leak["metrics"]
        print("=== SYNTHETIC (admission leaky) ===")
        print(f"  ref NLL={fmt(lm['ref']['nll'])} CRR={fmt(lm['crr']['nll'])}")
        print(f"  RIC gap closed CRR={fmt(leak.get('o3_gap_closed_crr'), 3)}")


def clinical(name, path):
    pl = _load(path)["patient_level"]
    m = pl["metrics"]
    print(f"=== {name} ===")
    print(f"  cert={pl.get('crr_certified')} deployed={pl.get('crr_deployed')}")
    for k in ["ref", "stacking", "weighted_ensemble", "crr", "srr"]:
        if k in m:
            print(f"  {k}: NLL={fmt(m[k]['nll'])}")


if __name__ == "__main__":
    synth_block(_load(ROOT / "outputs/summary.json"))
    clinical("METABRIC", ROOT / "outputs/metabric/summary.json")
    clinical("TCGA", ROOT / "outputs/tcga_brca/summary.json")
    rel = ROOT / "outputs/cert_reliability.json"
    if rel.exists():
        r = _load(rel)
        print("=== CERT RELIABILITY ===")
        for k in ["false_cert_rate_null_self", "false_cert_rate_null_harmful", "power_alt_srr", "n_seeds"]:
            print(f"  {k}={r.get(k)}")
