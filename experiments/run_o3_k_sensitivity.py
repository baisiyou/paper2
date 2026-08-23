#!/usr/bin/env python3
"""O3 seed-null K-sensitivity and repeated triplet groups (METABRIC + synthetic)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_o3_null import run_o3_null  # noqa: E402


def _summarize_fracs(rows: list[dict]) -> dict:
    fr = np.array([r["frac_explained_by_null"] for r in rows], dtype=float)
    fr = fr[np.isfinite(fr)]
    if len(fr) == 0:
        return {"median": float("nan"), "q25": float("nan"), "q75": float("nan"), "n": 0}
    return {
        "median": float(np.median(fr)),
        "q25": float(np.quantile(fr, 0.25)),
        "q75": float(np.quantile(fr, 0.75)),
        "mean": float(np.mean(fr)),
        "n": int(len(fr)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--configs",
        nargs="+",
        default=["configs/metabric.yaml", "configs/default.yaml"],
    )
    ap.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5, 10])
    ap.add_argument("--n-triplets", type=int, default=20, help="Independent seed-triplet groups")
    ap.add_argument("--triplet-seed-step", type=int, default=7919)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "o3_k_sens")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper_tab = ROOT / "paper" / "tables"

    all_rows = []
    for cfg_path in args.configs:
        base_cfg = yaml.safe_load((ROOT / cfg_path).read_text())
        cohort = base_cfg.get("source", Path(cfg_path).stem)
        for k in args.k_values:
            trip_rows = []
            for t in range(args.n_triplets):
                cfg = dict(base_cfg)
                cfg["seed"] = int(base_cfg.get("seed", 7)) + t * args.triplet_seed_step
                print(f"  {cohort} K={k} triplet {t+1}/{args.n_triplets}", flush=True)
                row = run_o3_null(cfg, k=k, n_boot_refit=0, n_perm=0)
                row["triplet"] = t
                row["cohort"] = cohort
                trip_rows.append(row)
            summ = _summarize_fracs(trip_rows)
            agg = {
                "cohort": cohort,
                "k": k,
                "n_triplets": args.n_triplets,
                **summ,
                "delta_hind_obs_median": float(
                    np.median([r["delta_hind_obs"] for r in trip_rows])
                ),
                "delta_hind_null_median": float(
                    np.median([r["delta_hind_null"] for r in trip_rows])
                ),
            }
            all_rows.append(agg)
            print(json.dumps(agg, indent=2))

    (args.out_dir / "summary.json").write_text(json.dumps(all_rows, indent=2))

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{O3 seed-null $K$-sensitivity: fraction of observed hindsight gap "
        r"reproduced by same-architecture seed refits "
        r"($\Delta_{\mathrm{hind}}^{\mathrm{seed}}/\Delta_{\mathrm{hind}}^{\mathrm{obs}}$). "
        rf"{args.n_triplets} independent triplet groups per $K$ (distinct base seeds). "
        r"Median [IQR] across triplets; not a noise fraction---seed variation may "
        r"include unstable function differences.}",
        r"\label{tab:o3_k_sens}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Cohort & $K$ & Median frac. & [Q25, Q75] & $n$ triplets \\",
        r"\midrule",
    ]
    for r in all_rows:
        c = str(r["cohort"]).replace("_", r"\_")
        med = r["median"]
        lo, hi = r["q25"], r["q75"]
        lines.append(
            f"{c} & {r['k']} & {med:.3f} & [{lo:.3f}, {hi:.3f}] & {r['n_triplets']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    tex = "\n".join(lines)
    (args.out_dir / "o3_k_sens.tex").write_text(tex)
    (paper_tab / "o3_k_sens.tex").write_text(tex)
    print("Wrote", args.out_dir / "summary.json", paper_tab / "o3_k_sens.tex")


if __name__ == "__main__":
    main()
