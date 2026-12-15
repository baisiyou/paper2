#!/usr/bin/env python3
"""Recompute IPCW NLL/Brier sensitivity with G fit on all raw non-Test patients.

Reports un-normalized max(1/G) alongside mean-normalized weighted losses so the
weight scale matches the IPCW decision-curve tables. I-SPY1 is omitted (repeated
CV; complete-case only in the main exploratory reports).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_ipcw_sensitivity import (  # noqa: E402
    RAW_SPECS,
    _load_raw_survival,
    fit_test_predictions,
    paired_delta_boot,
)
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.eom import case_losses  # noqa: E402
from srr.metrics import evaluate_probs  # noqa: E402
from srr.survival import binary_at_horizon, km_censoring_survival, weighted_brier, weighted_nll  # noqa: E402

PAPER = ROOT / "paper" / "tables"
OUT = ROOT / "outputs" / "mdm_ipcw_nll_sens"
HORIZON_DEFAULT = 60.0


def weights_unnormalized(raw, pids, exclude, horizon):
    fit = raw.loc[~raw["patient_id"].isin(exclude)]
    G = km_censoring_survival(fit["time"].to_numpy(), fit["event"].to_numpy())
    te = raw.set_index("patient_id").reindex(list(pids))
    pack = binary_at_horizon(te["time"].to_numpy(), te["event"].to_numpy(), horizon)
    t_star = np.minimum(te["time"].to_numpy(), horizon)
    g = np.clip(G(t_star), 1e-3, 1.0)
    w_raw = np.zeros(len(pids), float)
    ev = pack["evaluable"]
    w_raw[ev] = 1.0 / g[ev]
    w_norm = w_raw.copy()
    if ev.any():
        w_norm[ev] = w_raw[ev] / w_raw[ev].mean()
    meta = {
        "n_fit_G": int(len(fit)),
        "n_test": int(len(pids)),
        "n_evaluable": int(ev.sum()),
        "n_censored_pre": int((~ev).sum()),
        "w_raw_mean": float(w_raw[ev].mean()) if ev.any() else float("nan"),
        "w_raw_max": float(w_raw[ev].max()) if ev.any() else float("nan"),
        "w_norm_max": float(w_norm[ev].max()) if ev.any() else float("nan"),
        "ess": float((w_norm[ev].sum() ** 2) / np.sum(w_norm[ev] ** 2)) if ev.any() else float("nan"),
        "G_mean": float(g[ev].mean()) if ev.any() else float("nan"),
    }
    return w_raw, w_norm, pack["y"], meta


def fmt(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and x != x):
            return "---"
        return f"{float(x):.{nd}f}"
    except Exception:
        return "---"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Graft METABRIC censored-pre into Test exclusion set for G (same as DCA)
    graft = json.loads((ROOT / "outputs/mdm_ipcw_dca/summary.json").read_text())
    grafted_test = graft["cens_assign_counts"]["test"]  # count only; pids rebuilt below
    # rebuild grafted test pids via same script logic
    from run_mdm_ipcw_dca import _assign_censored, _load_raw as load_meta_raw
    from srr.data import patient_level_split
    from srr.survival import binary_at_horizon as bah

    summary = {"cohorts": {}}
    rows = []

    for key in ("metabric", "tcga_brca"):
        spec = RAW_SPECS[key]
        cfg = yaml.safe_load(spec["config"].read_text())
        print(f"=== {key} ===", flush=True)
        cohort = load_cohort_from_config(cfg, ROOT)
        hold = fit_test_predictions(cfg, cohort)
        raw = _load_raw_survival(spec)
        pids = list(hold["pids_te"])
        if key == "metabric":
            raw_m = load_meta_raw()
            pack_all = bah(raw_m["time"].to_numpy(), raw_m["event"].to_numpy(), 60.0)
            cens = raw_m.loc[~pack_all["evaluable"], "patient_id"].astype(str).to_numpy()
            assign = _assign_censored(cens)
            pids_expanded = pids + assign["test"]
            exclude = set(pids_expanded)
            # NLL still on locked evaluable test predictions; G uses expanded exclude
            w_raw, w_norm, y_raw, meta = weights_unnormalized(raw, pids, exclude, spec["horizon"])
            meta["n_grafted_in_test_for_G"] = len(assign["test"])
            meta["n_exclude_for_G"] = len(exclude)
        else:
            exclude = set(pids)
            w_raw, w_norm, y_raw, meta = weights_unnormalized(raw, pids, exclude, spec["horizon"])

        y = hold["y_te"]
        if not hold.get("crr_certified", False):
            hold["p"]["crr"] = hold["p"]["ref"]
        methods = [
            ("ref", "Ref"),
            ("crr", r"CRR-Boot (primary $\gamma{=}0.01$)"),
            ("srr", "SRR uncapped"),
            ("stacking", "Stacking"),
        ]
        crow = {"weights": meta, "methods": {}, "ref_name": hold["ref_name"]}
        for mkey, lab in methods:
            p = hold["p"].get(mkey)
            if p is None:
                continue
            cc = evaluate_probs(y, p)
            nll_w = weighted_nll(y, p, w_norm)
            br_w = weighted_brier(y, p, w_norm)
            crow["methods"][mkey] = {
                "label": lab,
                "nll_cc": cc["nll"],
                "nll_ipcw": nll_w,
                "brier_cc": cc["brier"],
                "brier_ipcw": br_w,
            }
            print(f"  {lab}: NLL {cc['nll']:.3f}->{nll_w:.3f}", flush=True)

        for mkey in ("crr", "srr", "stacking"):
            p = hold["p"].get(mkey)
            if p is None:
                continue
            if mkey == "crr" and not hold.get("crr_certified", False):
                crow["methods"][mkey]["delta_cc"] = {"delta": 0.0, "ci": [0.0, 0.0]}
                crow["methods"][mkey]["delta_ipcw"] = {"delta": 0.0, "ci": [0.0, 0.0]}
                continue
            d_cc = paired_delta_boot(y, p, hold["p"]["ref"], np.ones_like(w_norm), n_boot=1000, seed=cfg["seed"] + 11)
            d_w = paired_delta_boot(y, p, hold["p"]["ref"], w_norm, n_boot=1000, seed=cfg["seed"] + 12)
            crow["methods"][mkey]["delta_cc"] = d_cc
            crow["methods"][mkey]["delta_ipcw"] = d_w

        summary["cohorts"][key] = crow
        name = "METABRIC" if key == "metabric" else "TCGA-BRCA"
        first = True
        for mkey, lab in methods:
            m = crow["methods"][mkey]
            if "delta_cc" in m:
                dc, dw = m["delta_cc"], m["delta_ipcw"]
                delta = (
                    f"{fmt(dc['delta'])} [{fmt(dc['ci'][0])},{fmt(dc['ci'][1])}] & "
                    f"{fmt(dw['delta'])} [{fmt(dw['ci'][0])},{fmt(dw['ci'][1])}]"
                )
            else:
                delta = "--- & ---"
            left = (
                (
                    f"{name} (ESS={meta['ess']:.0f}/{meta['n_test']}; "
                    f"$w_{{\\max}}^{{\\mathrm{{raw}}}}={meta['w_raw_max']:.2f}$, "
                    f"$w_{{\\max}}^{{\\mathrm{{norm}}}}={meta['w_norm_max']:.2f}$)"
                )
                if first
                else ""
            )
            first = False
            rows.append(
                f"{left} & {lab} & {fmt(m['nll_cc'])} & {fmt(m['nll_ipcw'])} & "
                f"{fmt(m['brier_cc'])} & {fmt(m['brier_ipcw'])} & {delta} \\\\"
            )
        rows.append(r"\midrule")

    if rows and rows[-1] == r"\midrule":
        rows.pop()

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    note = (
        r"IPCW NLL/Brier on locked horizon-evaluable Test (models frozen). "
        r"Censoring survival $\widehat G$ is fit on \emph{all} raw non-Test patients "
        r"(including pre-horizon-censored). For METABRIC, Test exclusion for $\widehat G$ "
        r"also removes the 30 grafted pre-horizon-censored Test assignees used in the "
        r"IPCW decision-curve tables. Losses use mean-normalized weights among evaluable "
        r"cases; $w_{\max}^{\mathrm{raw}}=\max 1/\widehat G$ is reported for scale "
        r"comparability with the DCA tables. TCGA shows large IPCW shifts because "
        r"censoring survival near the horizon is low ($\bar G$ small), so weights are "
        r"highly variable (low ESS). I-SPY1 is repeated-CV and is reported complete-case "
        r"only."
    )
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{note}}}",
        r"\label{tab:ipcw_sens}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Cohort & Method & NLL (CC) & NLL (IPCW) & Brier (CC) & Brier (IPCW) & "
        r"$\Delta$NLL (CC) & $\Delta$NLL (IPCW) \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    (PAPER / "ipcw_sens.tex").write_text("\n".join(tex))
    print("Wrote", PAPER / "ipcw_sens.tex")


if __name__ == "__main__":
    main()
