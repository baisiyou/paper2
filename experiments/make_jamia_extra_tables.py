#!/usr/bin/env python3
"""Generate calibration-slope and NPI-reference tables from locked summaries."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import run_once  # noqa: E402
from srr.certify import certify_from_differences  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.eom import case_losses  # noqa: E402
from srr.metrics import nll as nll_fn  # noqa: E402
from srr.metrics import summarize  # noqa: E402

PRIMARY_GAMMA = 0.01
PAPER = ROOT / "paper" / "tables"


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Fit logit(P(Y=1)) = intercept + slope * logit(p_hat) on Test."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        lr.fit(lp, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _row_from_locked(summary_path: Path, cohort: str) -> dict:
    pl = json.loads(summary_path.read_text())["patient_level"]
    y = np.asarray(pl["test_y"], float)
    p = np.asarray(pl["test_p_ref"], float)
    slope, intercept = calibration_slope_intercept(y, p)
    met = summarize(y, p)
    # Prefer locked metrics for NLL/AUROC/ECE so table matches clinical_main.
    locked = pl.get("metrics", {}).get("ref", {})
    return {
        "cohort": cohort,
        "n_test": int(locked.get("n", len(y))),
        "slope": slope,
        "intercept": intercept,
        "auroc": float(locked.get("auroc", met["auroc"])),
        "ece": float(locked.get("ece", met["ece"])),
        "nll": float(locked.get("nll", met["nll"])),
    }


def _ispy_median_from_folds(summary_path: Path) -> dict:
    raw = json.loads(summary_path.read_text())
    slopes, intercepts, aucs, eces, nlls, ns = [], [], [], [], [], []
    for fold in raw.get("folds", []):
        pl = fold.get("patient_level", fold)
        if "test_y" not in pl or "test_p_ref" not in pl:
            continue
        y = np.asarray(pl["test_y"], float)
        p = np.asarray(pl["test_p_ref"], float)
        s, b = calibration_slope_intercept(y, p)
        met = summarize(y, p)
        locked = pl.get("metrics", {}).get("ref", {})
        slopes.append(s)
        intercepts.append(b)
        aucs.append(float(locked.get("auroc", met["auroc"])))
        eces.append(float(locked.get("ece", met["ece"])))
        nlls.append(float(locked.get("nll", met["nll"])))
        ns.append(int(locked.get("n", len(y))))
    if not slopes:
        raise RuntimeError("I-SPY1 folds lack test_y/test_p_ref; cannot build calibration row")
    return {
        "cohort": "I-SPY1",
        "n_test": int(np.median(ns)),
        "slope": float(np.median(slopes)),
        "intercept": float(np.median(intercepts)),
        "auroc": float(np.median(aucs)),
        "ece": float(np.median(eces)),
        "nll": float(np.median(nlls)),
    }


def _npi_probs(frame, splits: dict) -> dict[str, np.ndarray]:
    X = frame[["NPI"]].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    tr, cal, cert, te = splits["train"], splits["cal"], splits["cert"], splits["test"]
    lr = LogisticRegression(max_iter=1000, random_state=7)
    lr.fit(X[tr], y[tr])
    p_cal_raw = lr.predict_proba(X[cal])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_cal_raw, y[cal])

    def _cal(idx):
        return iso.predict(lr.predict_proba(X[idx])[:, 1])

    return {
        "cal": _cal(cal),
        "cert": _cal(cert),
        "test": _cal(te),
        "y_cal": y[cal],
        "y_cert": y[cert],
        "y_test": y[te],
    }


def _canonical_metabric_row() -> dict:
    pl = json.loads((ROOT / "outputs/metabric/summary.json").read_text())["patient_level"]
    m = pl["metrics"]
    cert = pl["certification"]
    u = float(cert["U"])
    return {
        "L_ref": float(m["ref"]["nll"]),
        "L_srr": float(m["srr"]["nll"]),
        "L_crr": float(m["crr"]["nll"]),
        "U_boot": u,
        "mean_D": float(cert["mean_D"]),
        "action": "refuse" if u >= -PRIMARY_GAMMA else "pass",
    }


def _npi_metabric_audit() -> dict:
    """NPI logistic reference on locked METABRIC split; specialists from pipeline."""
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    splits = patient_level_split(
        cohort.frame,
        seed=int(cfg["seed"]),
        ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
    )
    assert_patient_level(cohort.frame, splits)
    pl = run_once(splits, cohort, cfg, tag="METABRIC_NPI")
    npi = _npi_probs(cohort.frame, splits)
    y_cert = npi["y_cert"]
    arrays = pl["audit_arrays"]["cert"]
    d = case_losses(y_cert, arrays["p_srr"]) - case_losses(y_cert, npi["cert"])
    cert = certify_from_differences(
        d, alpha=0.05, n_boot=1000, seed=7, method="bootstrap", margin_gamma=PRIMARY_GAMMA
    )
    u = float(cert.U)
    canonical = _canonical_metabric_row()
    l_ref = float(nll_fn(npi["y_test"], npi["test"]))
    refuse = u >= -PRIMARY_GAMMA
    return {
        "L_ref": l_ref,
        "L_srr": canonical["L_srr"],
        "L_crr": l_ref if refuse else canonical["L_srr"],
        "U_boot": u,
        "mean_D": float(np.mean(d)),
        "action": "refuse" if refuse else "pass",
    }


def _tex_calibration(rows: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Test-set calibration of the deployed reference after isotonic scaling "
        r"(ideal: slope $1$, intercept $0$). Slope/intercept from "
        r"$\mathrm{logit}\,P(Y{=}1)=\beta_0+\beta_1\,\mathrm{logit}(\hat p)$ on locked "
        r"Test predictions in \texttt{outputs/*/summary.json}. Slope ${<}1$ $=$ "
        r"overconfidence (predicted risks too extreme). TCGA slope/intercept are unstable "
        r"at $n_{\mathrm{te}}{=}41$ (exploratory). I-SPY1: fold-wise medians.}",
        r"\label{tab:calibration_slope}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Cohort & $n_{\mathrm{te}}$ & Slope & Intercept & AUROC & ECE & NLL \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['cohort']} & {r['n_test']} & {r['slope']:.3f} & {r['intercept']:.3f} & "
            f"{r['auroc']:.3f} & {r['ece']:.3f} & {r['nll']:.3f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _tex_npi(canonical: dict, npi: dict) -> str:
    def row(name: str, r: dict) -> str:
        return (
            f"{name} & {r['L_ref']:.3f} & {r['L_srr']:.3f} & {r['L_crr']:.3f} & "
            f"{r['mean_D']:.3f} & {r['U_boot']:.4f} & {r['action']} \\\\"
        )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{METABRIC clinical-reference sensitivity: canonical GBM incumbent "
        r"(Cal-NLL argmin in $\{\mathrm{LR},\mathrm{GBM}\}$) vs.\ isotonic-calibrated "
        r"logistic regression on Nottingham Prognostic Index (NPI) alone. Specialists/"
        r"router use the full feature stack; only reference probabilities on Cert/Test "
        r"change. Boot primary $\gamma{=}0.01$; refuse $\Rightarrow$ CRR equals ref.}",
        r"\label{tab:npi_ref_sens}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Reference & $L_{\mathrm{ref}}$ & $L_{\mathrm{SRR}}$ & $L_{\mathrm{CRR}}$ & "
        r"$\bar D$ & $U_{\mathrm{Boot}}$ & Action \\",
        r"\midrule",
        row(r"GBM (canonical)", canonical),
        row(r"NPI logistic (cal.)", npi),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    cal_rows = [
        _row_from_locked(ROOT / "outputs/metabric/summary.json", "METABRIC"),
        _row_from_locked(ROOT / "outputs/tcga_brca/summary.json", "TCGA-BRCA"),
        _ispy_median_from_folds(ROOT / "outputs/ispy1/summary.json"),
    ]
    canonical = _canonical_metabric_row()
    npi_row = _npi_metabric_audit()
    summary = {"calibration": cal_rows, "npi_sensitivity": {"canonical": canonical, "npi": npi_row}}
    out = ROOT / "outputs" / "jamia_extra"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    PAPER.mkdir(parents=True, exist_ok=True)
    (PAPER / "calibration_slope.tex").write_text(_tex_calibration(cal_rows))
    (PAPER / "npi_ref_sens.tex").write_text(_tex_npi(canonical, npi_row))
    print(json.dumps(summary, indent=2))
    print("Wrote", PAPER / "calibration_slope.tex", PAPER / "npi_ref_sens.tex")


if __name__ == "__main__":
    main()
