#!/usr/bin/env python3
"""O3 null calibration: max-of-K selection artifact with zero true diversity.

Trains K independent fits of the *same* baseline architecture (different seeds),
calibrates each on Cal, and computes label-peeking min-loss over the K copies.
Compare to observed O3 over the heterogeneous {LR, GBM, MLP} pool.

Outputs JSON + LaTeX table for paper/tables/o3_null.tex.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import PRIMARY, _slice  # noqa: E402
from srr.baselines import _make_models, calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.metrics import nll as metric_nll  # noqa: E402
from srr.oracle import o3_complementarity_permutation_null, o3_hindsight_from_probs  # noqa: E402


def _fit_calibrated_copy(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    model_name: str,
    seed: int,
    method: str,
) -> object:
    model = _make_models(seed)[model_name]
    model.fit(X_tr, y_tr)
    cal = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    cal.fit(X_cal, y_cal)
    return cal


def _predict(cal_model: object, X: np.ndarray) -> np.ndarray:
    return cal_model.predict_proba(X)[:, 1]


def _bootstrap_refit_null(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    model_name: str,
    method: str,
    k: int,
    n_boot: int,
    base_seed: int,
) -> float:
    """Bootstrap refit null: resample Train/Cal, refit K seed copies, min-loss O3."""
    rng = np.random.default_rng(base_seed)
    n_tr, n_cal = len(y_tr), len(y_cal)
    losses = []
    for b in range(n_boot):
        idx_tr = rng.integers(0, n_tr, size=n_tr)
        idx_cal = rng.integers(0, n_cal, size=n_cal)
        probs_b: dict[str, np.ndarray] = {}
        for j in range(k):
            seed_j = base_seed + (b + 1) * 10_000 + (j + 1) * 100
            cal_j = _fit_calibrated_copy(
                X_tr[idx_tr],
                y_tr[idx_tr],
                X_cal[idx_cal],
                y_cal[idx_cal],
                model_name,
                seed_j,
                method,
            )
            probs_b[f"{model_name}_b{b}_s{j}"] = _predict(cal_j, X_te)
        o3_b = o3_hindsight_from_probs(y_te, probs_b)
        losses.append(o3_b["loss"])
    return float(np.median(losses))


def run_o3_null(
    cfg: dict,
    *,
    k: int = 3,
    seed_step: int = 1000,
    n_boot_refit: int = 40,
    n_perm: int = 500,
) -> dict:
    cohort = load_cohort_from_config(cfg, ROOT)
    frame = cohort.frame
    feats = cohort.feature_cols
    ratios = cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])
    splits = patient_level_split(frame, seed=cfg["seed"], ratios=ratios)
    assert_patient_level(frame, splits)

    X_tr, y_tr = _slice(frame, splits["train"], feats)
    X_cal, y_cal = _slice(frame, splits["cal"], feats)
    X_te, y_te = _slice(frame, splits["test"], feats)

    pca_dim = cfg.get("pca_dim")
    if pca_dim:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        n_comp = min(int(pca_dim), X_tr_s.shape[0] - 1, X_tr_s.shape[1])
        pca = PCA(n_components=n_comp, random_state=cfg["seed"])
        X_tr = pca.fit_transform(X_tr_s)
        X_cal = pca.transform(scaler.transform(X_cal))
        X_te = pca.transform(scaler.transform(X_te))

    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method=cfg["calibration"])
    probs_te = {k: predict_proba_bundle(bundle, X_te, calibrated=True)[k] for k in PRIMARY}
    ref_name = cfg.get("ref_name") or bundle.ref_name
    l_ref = metric_nll(y_te, probs_te[ref_name])

    obs = o3_hindsight_from_probs(y_te, probs_te, names=list(PRIMARY))
    delta_hind_obs = l_ref - obs["loss"]

    null_model = ref_name if ref_name in PRIMARY else "gbm"
    null_probs: dict[str, np.ndarray] = {}
    base_seed = int(cfg["seed"])
    for j in range(k):
        seed_j = base_seed + (j + 1) * seed_step
        cal_j = _fit_calibrated_copy(
            X_tr, y_tr, X_cal, y_cal, null_model, seed_j, cfg["calibration"]
        )
        null_probs[f"{null_model}_s{j}"] = _predict(cal_j, X_te)

    null = o3_hindsight_from_probs(y_te, null_probs)
    delta_hind_null = l_ref - null["loss"]
    l_boot_null = float("nan")
    if n_boot_refit > 0:
        l_boot_null = _bootstrap_refit_null(
            X_tr,
            y_tr,
            X_cal,
            y_cal,
            X_te,
            y_te,
            model_name=null_model,
            method=cfg["calibration"],
            k=k,
            n_boot=n_boot_refit,
            base_seed=base_seed,
        )
    delta_hind_boot_null = l_ref - l_boot_null if l_boot_null == l_boot_null else float("nan")
    l_perm_null = float("nan")
    if n_perm > 0:
        perm = o3_complementarity_permutation_null(
            y_te,
            probs_te,
            names=list(PRIMARY),
            n_perm=n_perm,
            seed=base_seed + 77,
        )
        l_perm_null = perm["loss_null_median"]
    delta_hind_perm_null = l_ref - l_perm_null if l_perm_null == l_perm_null else float("nan")
    delta_residual = delta_hind_obs - delta_hind_null
    delta_residual_perm = delta_hind_obs - delta_hind_perm_null
    frac_null = (
        float(delta_hind_null / delta_hind_obs)
        if abs(delta_hind_obs) > 1e-12
        else float("nan")
    )
    frac_boot = (
        float(delta_hind_boot_null / delta_hind_obs)
        if abs(delta_hind_obs) > 1e-12
        else float("nan")
    )
    frac_perm = (
        float(delta_hind_perm_null / delta_hind_obs)
        if abs(delta_hind_obs) > 1e-12
        else float("nan")
    )
    lr_degenerate = bool(null_model == "lr" and ref_name == "lr")

    return {
        "cohort": cfg.get("source", "unknown"),
        "ref_name": ref_name,
        "null_model": null_model,
        "lr_degenerate": lr_degenerate,
        "k": k,
        "n_boot_refit": n_boot_refit,
        "n_test": int(len(y_te)),
        "l_ref": l_ref,
        "l_o3_obs": obs["loss"],
        "l_o3_null": null["loss"],
        "l_o3_boot_null": l_boot_null,
        "delta_hind_obs": delta_hind_obs,
        "delta_hind_null": delta_hind_null,
        "delta_hind_boot_null": delta_hind_boot_null,
        "delta_hind_perm_null": delta_hind_perm_null,
        "delta_hind_residual": delta_residual,
        "delta_hind_residual_perm": delta_residual_perm,
        "frac_explained_by_null": frac_null,
        "frac_explained_by_boot_null": frac_boot,
        "frac_explained_by_perm_null": frac_perm,
        "l_o3_perm_null": l_perm_null,
        "n_perm": n_perm,
        "o3_obs_pick_freq": obs["pick_freq"],
        "o3_null_pick_freq": null["pick_freq"],
    }


def _tex_row(r: dict) -> str:
    frac = r["frac_explained_by_null"]
    frac_b = r.get("frac_explained_by_boot_null", float("nan"))
    frac_p = r.get("frac_explained_by_perm_null", float("nan"))
    frac_s = f"{frac:.4f}" if frac == frac else "---"
    frac_bs = f"{frac_b:.4f}" if frac_b == frac_b else "---"
    frac_ps = f"{frac_p:.4f}" if frac_p == frac_p else "---"
    deg = r"$^{\dagger}$" if r.get("lr_degenerate") else ""
    cohort = str(r["cohort"]).replace("_", r"\_")
    return (
        f"{cohort}{deg} & {r['ref_name']} & {r['k']} & "
        f"{r['delta_hind_obs']:.6f} & {r['delta_hind_null']:.6f} & "
        f"{r.get('delta_hind_boot_null', float('nan')):.6f} & "
        f"{r.get('delta_hind_perm_null', float('nan')):.6f} & "
        f"{r['delta_hind_residual']:.6f} & {frac_s} & {frac_bs} & {frac_ps} \\\\"
    )


def write_tex(rows: list[dict], path: Path) -> None:
    has_lr = any(r.get("lr_degenerate") for r in rows)
    foot = (
        r"\multicolumn{11}{l}{\scriptsize $^\dagger$Ref$=$LR cohorts: null copies use LR only---"
        r"a degenerate zero-diversity baseline; interpret residuals vs.\ "
        r"heterogeneous $\{\mathrm{LR,GBM,MLP}\}$ obs gaps accordingly.} \\"
        if has_lr
        else ""
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{O3 null calibration: observed hindsight gap "
        r"$\Delta_{\mathrm{hind}}^{\mathrm{obs}}=L_{\mathrm{ref}}-L_{\mathrm{O3}}(\mathrm{LR,GBM,MLP})$ "
        r"vs.\ nulls on the same Train/Cal/Test split. "
        r"Seed null: $K$ seed-perturbed refits of one architecture. "
        r"Boot null: median min-loss over bootstrap refits "
        r"(resample Train/Cal, refit $K$ copies). "
        r"Perm.\ null: independently permute each model's per-case loss vector "
        r"across patients ($500$ draws; median), preserving marginal loss "
        r"histograms while breaking case-level complementarity. "
        r"Fraction columns $=\Delta_{\mathrm{hind}}^{\mathrm{null}}/\Delta_{\mathrm{hind}}^{\mathrm{obs}}$.}",
        r"\label{tab:o3_null}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Cohort & Ref & $K$ & $\Delta_{\mathrm{hind}}^{\mathrm{obs}}$ & "
        r"$\Delta_{\mathrm{hind}}^{\mathrm{seed}}$ & $\Delta_{\mathrm{hind}}^{\mathrm{boot}}$ & "
        r"$\Delta_{\mathrm{hind}}^{\mathrm{perm}}$ & "
        r"Residual & Frac.\ seed & Frac.\ boot & Frac.\ perm \\",
        r"\midrule",
    ]
    lines.extend(_tex_row(r) for r in rows)
    lines.extend(
        [
            r"\bottomrule",
            foot,
            r"\end{tabular}}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="O3 null calibration (seed-perturbed copies)")
    ap.add_argument(
        "--configs",
        nargs="+",
        default=[
            "configs/default.yaml",
            "configs/metabric.yaml",
            "configs/tcga.yaml",
        ],
    )
    ap.add_argument("--k", type=int, default=3, help="number of seed-perturbed copies")
    ap.add_argument("--seed-step", type=int, default=1000)
    ap.add_argument("--n-boot-refit", type=int, default=40, help="bootstrap refit replicates")
    ap.add_argument("--n-perm", type=int, default=500, help="loss-vector permutation draws")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "o3_null",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper_tab = ROOT / "paper" / "tables"

    rows = []
    for cfg_path in args.configs:
        cfg = yaml.safe_load(Path(cfg_path).read_text())
        row = run_o3_null(
            cfg, k=args.k, seed_step=args.seed_step, n_boot_refit=args.n_boot_refit, n_perm=args.n_perm
        )
        rows.append(row)
        tag = row["cohort"]
        out_json = args.out_dir / f"{tag}.json"
        out_json.write_text(json.dumps(row, indent=2))
        print(json.dumps(row, indent=2))
        print("Wrote", out_json)

    summary = args.out_dir / "summary.json"
    summary.write_text(json.dumps(rows, indent=2))
    write_tex(rows, args.out_dir / "o3_null.tex")
    write_tex(rows, paper_tab / "o3_null.tex")
    print("Wrote", summary, paper_tab / "o3_null.tex")


if __name__ == "__main__":
    main()
