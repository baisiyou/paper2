#!/usr/bin/env python3
"""Normalize all metabric_repeats seed JSON to a common schema."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/metabric_repeats"
GAMMA = 0.01


def normalize(d: dict) -> dict:
    nll_ref = float(d.get("nll_ref_re", d["nll_ref"]))
    nll_srr = float(d["nll_srr"])
    nll_mix = float(d.get("nll_mix", "nan"))
    u_boot = float(d["U_boot"])
    u_soft = float(d.get("U_soft_mix", "nan"))
    delta_srr = float(d.get("delta_srr_test", nll_srr - nll_ref))
    delta_mix = float(d.get("delta_mix_test", d.get("delta_mix", nll_mix - nll_ref)))
    gate_pass = bool(d.get("gate_pass", u_boot < -GAMMA))
    soft_pass = bool(
        d.get("soft_gate_pass", d.get("soft_pass_primary", u_soft == u_soft and u_soft < -GAMMA))
    )
    return {
        "seed": d["seed"],
        "ref_name": d.get("ref_name"),
        "n_cert": d.get("n_cert"),
        "mean_D_cert": d.get("mean_D_cert"),
        "U_boot": u_boot,
        "gate_pass": gate_pass,
        "U_soft_mix": u_soft,
        "soft_gate_pass": soft_pass,
        "mean_D_soft_cert": d.get("mean_D_soft_cert"),
        "delta_srr_test": delta_srr,
        "delta_mix_test": delta_mix,
        "delta_srr_improve": bool(delta_srr < 0),
        "delta_mix_improve": bool(delta_mix < 0) if delta_mix == delta_mix else False,
        "delta_mix_margin_improve": bool(delta_mix < -GAMMA) if delta_mix == delta_mix else False,
        "nll_ref": nll_ref,
        "nll_srr": nll_srr,
        "nll_mix": nll_mix if nll_mix == nll_mix else None,
        "nll_stacking": d.get("nll_stacking"),
        "nll_crr": d.get("nll_crr"),
        "delta_crr_test": float(d.get("delta_crr_test", d.get("delta_test_nll", 0.0))),
    }


def main() -> None:
    for path in sorted(OUT.glob("seed_*.json")):
        raw = json.loads(path.read_text())
        path.write_text(json.dumps(normalize(raw), indent=2, default=str))
    print("Normalized", len(list(OUT.glob("seed_*.json"))), "seed files")


if __name__ == "__main__":
    main()
