#!/usr/bin/env python3
"""Review sensitivity bundle: event counts, gamma* flip margins, TCGA fixed-GBM ref.

Writes:
  outputs/review_sens/summary.json
  paper/tables/event_counts.tex
  paper/tables/gamma_star.tex
  paper/tables/tcga_gbm_ref.tex
"""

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

from run_pipeline import run_once  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split, patient_stratified_kfold  # noqa: E402


def _split_event_counts(frame, splits: dict) -> dict:
    out = {}
    for role in ("train", "cal", "cert", "test"):
        idx = splits[role]
        y = frame.loc[idx, "y"].to_numpy(dtype=float)
        n = int(len(y))
        n_ev = int(np.sum(y >= 0.5))
        out[role] = {"n": n, "n_event": n_ev, "event_rate": float(n_ev / n) if n else float("nan")}
    return out


from srr.canonical_io import SUMMARY_PATHS, cert_scalars, load_patient_level  # noqa: E402
def _gamma_star(u_boot: float) -> dict:
    """Largest gamma with U_boot < -gamma (pass)."""
    if not np.isfinite(u_boot):
        return {"gamma_star": float("nan"), "pass_gamma0": False, "pass_gamma001": False}
    pass_g0 = bool(u_boot < 0.0)
    pass_g001 = bool(u_boot < -0.01)
    gamma_star = float(max(0.0, -u_boot)) if u_boot < 0.0 else 0.0
    return {
        "U_boot": float(u_boot),
        "gamma_star": gamma_star,
        "pass_gamma0": pass_g0,
        "pass_gamma001": pass_g001,
    }


def _run_holdout(cfg: dict, tag: str) -> dict:
    cohort = load_cohort_from_config(cfg, ROOT)
    ratios = cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])
    splits = patient_level_split(cohort.frame, seed=int(cfg["seed"]), ratios=ratios)
    assert_patient_level(cohort.frame, splits)
    pl = run_once(splits, cohort, cfg, tag=tag)
    ev = _split_event_counts(cohort.frame, splits)
    g = _gamma_star(pl["U_boot"])
    return {
        "tag": tag,
        "source": cfg.get("source"),
        "ref_name": pl["ref_name"],
        "ref_rule": pl.get("ref_rule"),
        "events": ev,
        "n_patients": int(len(cohort.frame)),
        "n_events_total": int(cohort.frame["y"].sum()),
        "horizon": cfg.get("survival", {}),
        "U_boot": g["U_boot"],
        "gamma_star": g["gamma_star"],
        "pass_gamma0": g["pass_gamma0"],
        "pass_gamma001": g["pass_gamma001"],
        "nll_ref": pl["metrics"]["ref"]["nll"],
        "nll_crr": pl["metrics"]["crr"]["nll"],
        "nll_srr": pl["metrics"]["srr"]["nll"],
        "crr_certified": pl["crr_certified"],
        "crr_deployed": pl["crr_deployed"],
        "n_cert": pl["n_cert"],
    }


def _run_ispy1(cfg: dict) -> dict:
    cohort = load_cohort_from_config(cfg, ROOT)
    n_splits = int(cfg.get("n_splits", 5))
    n_repeats = int(cfg.get("n_repeats", 1))
    fold_events = []
    fold_u = []
    fold_runs = []
    for r in range(n_repeats):
        folds = patient_stratified_kfold(
            cohort.frame, n_splits=n_splits, seed=int(cfg["seed"]) + 100 * r
        )
        for i, splits in enumerate(folds):
            assert_patient_level(cohort.frame, splits)
            fold_runs.append(run_once(splits, cohort, cfg, tag=f"ispy1_r{r}_f{i}"))
            fold_events.append(_split_event_counts(cohort.frame, splits))
            fold_u.append(fold_runs[-1]["U_boot"])

    def _med_role(role: str, key: str) -> float:
        vals = [fe[role][key] for fe in fold_events]
        return float(np.median(vals))

    events_med = {
        role: {
            "n": int(round(_med_role(role, "n"))),
            "n_event": int(round(_med_role(role, "n_event"))),
            "event_rate": _med_role(role, "event_rate"),
        }
        for role in ("train", "cal", "cert", "test")
    }
    u_med = float(np.median(fold_u))
    g = _gamma_star(u_med)
    mean_rows = {}
    for key in fold_runs[0]["metrics"]:
        mean_rows[key] = {
            m: float(np.mean([fr["metrics"][key][m] for fr in fold_runs if m in fr["metrics"][key]]))
            for m in ("nll", "brier")
        }
    return {
        "tag": "ispy1",
        "source": "ispy1",
        "ref_name": cfg.get("ref_name", "gbm"),
        "ref_rule": "config_fixed",
        "events": events_med,
        "events_note": "median n / n_event per split across 5x2 CV folds",
        "n_patients": int(len(cohort.frame)),
        "n_events_total": int(cohort.frame["y"].sum()),
        "horizon": cfg.get("survival", {}),
        "U_boot": g["U_boot"],
        "U_boot_note": "median fold-level U_Boot",
        "gamma_star": g["gamma_star"],
        "pass_gamma0": g["pass_gamma0"],
        "pass_gamma001": g["pass_gamma001"],
        "nll_ref": mean_rows["ref"]["nll"],
        "nll_crr": mean_rows["crr"]["nll"],
        "nll_srr": mean_rows["srr"]["nll"],
        "crr_certified": bool(np.mean([fr["crr_certified"] for fr in fold_runs]) > 0.5),
        "crr_deployed": "ref",
        "n_cert": int(round(np.median([fr["n_cert"] for fr in fold_runs]))),
        "n_folds_pass_boot": int(sum(1 for u in fold_u if u < -0.01)),
    }


def _events_only(cfg: dict, display: str, proto: str) -> dict:
    """Event counts without re-running the full CRR pipeline."""
    cohort = load_cohort_from_config(cfg, ROOT)
    if proto == "kfold":
        n_splits = int(cfg.get("n_splits", 5))
        n_repeats = int(cfg.get("n_repeats", 1))
        fold_events = []
        for r in range(n_repeats):
            folds = patient_stratified_kfold(
                cohort.frame, n_splits=n_splits, seed=int(cfg["seed"]) + 100 * r
            )
            for splits in folds:
                assert_patient_level(cohort.frame, splits)
                fold_events.append(_split_event_counts(cohort.frame, splits))

        def _med_role(role: str, key: str) -> float:
            vals = [fe[role][key] for fe in fold_events]
            return float(np.median(vals))

        events = {
            role: {
                "n": int(round(_med_role(role, "n"))),
                "n_event": int(round(_med_role(role, "n_event"))),
                "event_rate": _med_role(role, "event_rate"),
            }
            for role in ("train", "cal", "cert", "test")
        }
    else:
        splits = patient_level_split(
            cohort.frame, seed=int(cfg["seed"]), ratios=cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])
        )
        assert_patient_level(cohort.frame, splits)
        events = _split_event_counts(cohort.frame, splits)
    return {
        "display_name": display,
        "n_patients": int(len(cohort.frame)),
        "n_events_total": int(cohort.frame["y"].sum()),
        "events": events,
    }


def _canonical_gamma_rows() -> list[dict]:
    rows = []
    for name in ("METABRIC", "TCGA-BRCA", "I-SPY1"):
        if name not in SUMMARY_PATHS:
            continue
        scal = cert_scalars(load_patient_level(name))
        g = _gamma_star(scal["U_boot"])
        ref = scal["ref_name"]
        ref_label = {"lr": "LR", "gbm": "GBM"}.get(ref, ref.upper())
        rows.append(
            {
                "display_name": name,
                "U_boot": g["U_boot"],
                "gamma_star": g["gamma_star"],
                "pass_gamma0": g["pass_gamma0"],
                "pass_gamma001": g["pass_gamma001"],
                "ref_name": ref_label,
            }
        )
    return rows


def _tex_event_counts(rows: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Horizon-evaluable cohort sizes and recurrence events "
        r"($y{=}1$) per 4-way split. I-SPY1: median per split across $5{\times}2$ CV folds.}",
        r"\label{tab:event_counts}",
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r"Cohort & $N$ & $n_{\mathrm{event}}$ & "
        r"$n_{\mathrm{tr}}$ & $e_{\mathrm{tr}}$ & $n_{\mathrm{cal}}$ & $e_{\mathrm{cal}}$ & "
        r"$n_{\mathrm{cert}}$ & $e_{\mathrm{cert}}$ & $n_{\mathrm{te}}$ & $e_{\mathrm{te}}$ \\",
        r"\midrule",
    ]
    for r in rows:
        ev = r["events"]
        lines.append(
            f"{r['display_name']} & {r['n_patients']} & {r['n_events_total']} & "
            f"{ev['train']['n']} & {ev['train']['n_event']} & "
            f"{ev['cal']['n']} & {ev['cal']['n_event']} & "
            f"{ev['cert']['n']} & {ev['cert']['n_event']} & "
            f"{ev['test']['n']} & {ev['test']['n_event']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_gamma_star(rows: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{CRR-Boot margin sensitivity (synchronized with "
        r"Table~\ref{tab:clinical_cert}). Pass iff $U_{\mathrm{Boot}}{<}{-}\gamma$. "
        r"$\gamma^\ast{=}\max(0,-U_{\mathrm{Boot}})$ is the largest margin that still passes "
        r"(when $U_{\mathrm{Boot}}{<}0$). I-SPY1 uses median fold-level $U_{\mathrm{Boot}}$.}",
        r"\label{tab:gamma_star}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Cohort & $U_{\mathrm{Boot}}$ & $\gamma^\ast$ & Pass $\gamma{=}0$ & Pass $\gamma{=}0.01$ & Ref \\",
        r"\midrule",
    ]
    for r in rows:
        if r.get("skip_gamma"):
            continue
        p0 = "yes" if r["pass_gamma0"] else "no"
        p1 = "yes" if r["pass_gamma001"] else "no"
        gs = f"{r['gamma_star']:.4f}" if r["gamma_star"] > 0 else "---"
        lines.append(
            f"{r['display_name']} & {r['U_boot']:.4f} & {gs} & {p0} & {p1} & {r['ref_name']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_tcga_gbm(baseline: dict, gbm: dict) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{TCGA-BRCA reference sensitivity. Primary audit uses the "
        r"config-fixed LR incumbent (\texttt{ref\_name=lr}); fixed-GBM matches "
        r"the symmetric weak-reference stress on synthetic. Cal-argmin on this "
        r"split selects MLP (Test NLL $0.973$; Table~\ref{tab:clinical_main}), "
        r"not the deployed incumbent.}",
        r"\label{tab:tcga_gbm_ref}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Ref rule & Ref & $U_{\mathrm{Boot}}$ & Pass $\gamma{=}0.01$ & "
        r"NLL ref & NLL CRR & NLL SRR \\",
        r"\midrule",
        f"Fixed LR incumbent & {baseline['ref_name']} & {baseline['U_boot']:.4f} & "
        f"{'yes' if baseline['pass_gamma001'] else 'no'} & "
        f"{baseline['nll_ref']:.3f} & {baseline['nll_crr']:.3f} & {baseline['nll_srr']:.3f} \\\\",
        f"Fixed GBM & {gbm['ref_name']} & {gbm['U_boot']:.4f} & "
        f"{'yes' if gbm['pass_gamma001'] else 'no'} & "
        f"{gbm['nll_ref']:.3f} & {gbm['nll_crr']:.3f} & {gbm['nll_srr']:.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _load_tcga_gbm_row() -> dict:
    tcga_gbm_path = ROOT / "outputs" / "tcga_gbm_ref" / "summary.json"
    if not tcga_gbm_path.exists():
        raise FileNotFoundError(
            f"Missing {tcga_gbm_path}; run experiments/run_canonical.py first."
        )
    pl_gbm = json.loads(tcga_gbm_path.read_text())["patient_level"]
    scal_gbm = cert_scalars(pl_gbm)
    g_gbm = _gamma_star(scal_gbm["U_boot"])
    return {
        "ref_name": pl_gbm.get("ref_name", "gbm"),
        "U_boot": scal_gbm["U_boot"],
        "pass_gamma001": g_gbm["pass_gamma001"],
        "nll_ref": pl_gbm["metrics"]["ref"]["nll"],
        "nll_crr": pl_gbm["metrics"]["crr"]["nll"],
        "nll_srr": pl_gbm["metrics"]["srr"]["nll"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "review_sens")
    ap.add_argument(
        "--events-only",
        action="store_true",
        help="Only compute event-count table (skip full pipeline / TCGA GBM rerun)",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper_tab = ROOT / "paper" / "tables"
    paper_tab.mkdir(parents=True, exist_ok=True)

    specs = [
        ("METABRIC", "configs/metabric.yaml", "holdout"),
        ("TCGA-BRCA", "configs/tcga.yaml", "holdout"),
        ("I-SPY1", "configs/ispy1.yaml", "kfold"),
    ]

    event_rows = []
    for display, cfg_path, proto in specs:
        cfg = yaml.safe_load((ROOT / cfg_path).read_text())
        print(f"=== {display} (events) ===")
        event_rows.append(_events_only(cfg, display, proto))

    tcga_gbm = _load_tcga_gbm_row()

    gamma_rows = _canonical_gamma_rows()
    tcga_pl = load_patient_level("TCGA-BRCA")
    tcga_m = tcga_pl["metrics"]
    u_lr = cert_scalars(tcga_pl)["U_boot"]
    g_lr = _gamma_star(u_lr)
    tcga_baseline = {
        "ref_name": tcga_pl.get("ref_name", "lr"),
        "U_boot": u_lr,
        "pass_gamma001": g_lr["pass_gamma001"],
        "nll_ref": tcga_m["ref"]["nll"],
        "nll_crr": tcga_m["crr"]["nll"],
        "nll_srr": tcga_m["srr"]["nll"],
    }

    summary = {
        "event_counts": event_rows,
        "gamma_star": gamma_rows,
        "tcga_gbm_sensitivity": {"cal_argmin": tcga_baseline, "fixed_gbm": tcga_gbm},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    (paper_tab / "event_counts.tex").write_text(_tex_event_counts(event_rows))
    (paper_tab / "gamma_star.tex").write_text(_tex_gamma_star(gamma_rows))
    (paper_tab / "tcga_gbm_ref.tex").write_text(_tex_tcga_gbm(tcga_baseline, tcga_gbm))

    for name in ("event_counts", "gamma_star", "tcga_gbm_ref"):
        (args.out_dir / f"{name}.tex").write_text((paper_tab / f"{name}.tex").read_text())

    print("Wrote", paper_tab / "event_counts.tex", paper_tab / "gamma_star.tex", paper_tab / "tcga_gbm_ref.tex")


if __name__ == "__main__":
    main()
