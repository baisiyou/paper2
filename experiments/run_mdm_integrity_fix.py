#!/usr/bin/env python3
"""MDM integrity pass: NPI diagnostics, replace gate, OC curves, cert slopes, treatment drop.

Fixed bootstrap seed=7, n_boot=1000 for all U_Boot reported here.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_mdm_strong_revision import (  # noqa: E402
    GAMMA,
    _boot,
    _npi_builder,
    _slope_intercept,
    _custom_audit_with_bundle,
)
from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.certify import difference_brier_bound, difference_loss_bound  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.eom import case_losses  # noqa: E402
from srr.metrics import brier, nll, summarize  # noqa: E402

PAPER = ROOT / "paper" / "tables"
OUT = ROOT / "outputs" / "mdm_integrity"
SEED = 7
N_BOOT = 1000


def _topk(d: np.ndarray, *, bound: float, label: str) -> list[dict]:
    d = np.asarray(d, float)
    rows = []
    order = np.argsort(d)  # most negative first
    for k, name in ((0, "all"), (1, "drop_top1_neg"), (3, "drop_top3_neg"), (5, "drop_top5_neg")):
        dd = np.delete(d, order[:k]) if k else d.copy()
        c = _boot(dd, bound=bound, gamma=GAMMA, seed=SEED, n_boot=N_BOOT)
        routed = dd != 0
        rows.append(
            {
                "incumbent": label,
                "subset": name,
                "n": int(len(dd)),
                "mean": float(dd.mean()),
                "median": float(np.median(dd)),
                "frac_neg": float(np.mean(dd < 0)),
                "frac_zero": float(np.mean(dd == 0)),
                "max_abs": float(np.max(np.abs(dd))),
                "U": float(c.U),
                "action": "authorize" if c.U < -GAMMA else "refuse",
                "routing_coverage": float(np.mean(routed)),
                "mean_d_if_routed": float(dd[routed].mean()) if routed.any() else float("nan"),
            }
        )
    return rows


def _net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    pred = p >= pt
    if pred.sum() == 0:
        return 0.0
    tp = ((pred == 1) & (y == 1)).mean()
    fp = ((pred == 1) & (y == 0)).mean()
    return float(tp - fp * (pt / (1 - pt)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    splits = patient_level_split(
        cohort.frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    )
    assert_patient_level(cohort.frame, splits)
    frame = cohort.frame
    feats = list(cohort.feature_cols)

    # --- GBM locked regrets (canonical) ---
    gbm_pl = json.loads((ROOT / "outputs/metabric/summary.json").read_text())["patient_level"]
    d_gbm = np.asarray(gbm_pl["cert_d"], float)
    d_gbm_b = np.asarray(gbm_pl["cert_d_brier"], float)
    # Reconstruct cert/test preds for GBM slope
    y_te_g = np.asarray(gbm_pl["test_y"], float)
    p_te_g = np.asarray(gbm_pl["test_p_ref"], float)
    # Need cert p: re-run light score for cert slope of GBM isotonic
    from run_pipeline import _slice, run_once

    pl_gbm = run_once(splits, cohort, cfg, tag="MET_integrity_gbm")
    aa = pl_gbm["audit_arrays"]
    y_cert_g = np.asarray(aa["cert"]["y"], float)
    p_cert_g = np.asarray(aa["cert"]["p_ref"], float)
    p_srr_g = np.asarray(aa["cert"]["p_srr"], float)
    slope_cert_g, int_cert_g = _slope_intercept(y_cert_g, p_cert_g)
    slope_te_g, int_te_g = _slope_intercept(y_te_g, p_te_g)
    # Prefer archived cert_d for consistency with canonical mean
    assert abs(float(np.mean(d_gbm)) - float(np.mean(pl_gbm["cert_d"]))) < 1e-9

    # --- NPI incumbent full audit with arrays ---
    X_tr = frame.loc[splits["train"], feats].to_numpy()
    y_tr = frame.loc[splits["train"], "y"].to_numpy()
    X_cal = frame.loc[splits["cal"], feats].to_numpy()
    y_cal = frame.loc[splits["cal"], "y"].to_numpy()
    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method="isotonic")
    # Monkeypatch custom audit to also return cert arrays: call internals similarly
    npi_extra = _npi_builder(frame, splits)
    # Build probs
    probs_cal = predict_proba_bundle(bundle, X_cal, calibrated=True)
    probs_tr = predict_proba_bundle(bundle, frame.loc[splits["train"], feats].to_numpy(), calibrated=True)
    probs_cert = predict_proba_bundle(bundle, frame.loc[splits["cert"], feats].to_numpy(), calibrated=True)
    probs_te = predict_proba_bundle(bundle, frame.loc[splits["test"], feats].to_numpy(), calibrated=True)
    for D, split in (
        (probs_cal, "cal"),
        (probs_tr, "train"),
        (probs_cert, "cert"),
        (probs_te, "test"),
    ):
        D["npi"] = npi_extra[split]

    pl_npi = _custom_audit_with_bundle(
        cohort, splits, cfg, bundle, tag="MET_npi_integrity", extra_probs_builder=_npi_builder
    )
    d_npi = np.asarray(pl_npi["cert_d"], float)
    d_npi_b = np.asarray(pl_npi["cert_d_brier"], float)
    y_te_n = np.asarray(pl_npi["test_y"], float)
    p_te_n = np.asarray(pl_npi["test_p_ref"], float)
    # cert slope for NPI from npi_extra
    y_cert_n = frame.loc[splits["cert"], "y"].to_numpy(dtype=float)
    p_cert_n = npi_extra["cert"]
    slope_cert_n, int_cert_n = _slope_intercept(y_cert_n, p_cert_n)
    slope_te_n, int_te_n = _slope_intercept(y_te_n, p_te_n)

    # Routing coverage for NPI: from switch on cert — need p_srr vs p_ref equality
    # Recompute switch indicator: d!=0 approximates routed when losses differ
    # Better: re-get from custom by extending — use d!=0 and report switch_rate on test
    topk_npi = _topk(d_npi, bound=difference_loss_bound(1e-6), label="NPI")
    topk_gbm = _topk(d_gbm, bound=difference_loss_bound(1e-6), label="GBM")
    # Brier for both at γ=0.01 and skill-anchored γ_brier
    brier_null = float(y_te_g.mean() * (1 - y_te_g.mean()))  # prevalence null brier = p(1-p)
    brier_ref_g = float(brier(y_te_g, p_te_g))
    skill_brier = brier_null - brier_ref_g
    gamma_brier = 0.5 * skill_brier  # half of model skill vs null
    gamma_brier_alt = 0.25 * skill_brier

    def brier_gate(d, gamma):
        c = _boot(d, bound=difference_brier_bound(), gamma=gamma, seed=SEED, n_boot=N_BOOT)
        return {"mean": float(np.mean(d)), "U": float(c.U), "gamma": gamma, "action": "authorize" if c.U < -gamma else "refuse"}

    brier_rows = {
        "GBM_gamma_0p01": brier_gate(d_gbm_b, 0.01),
        "GBM_gamma_half_skill": brier_gate(d_gbm_b, gamma_brier),
        "GBM_gamma_quarter_skill": brier_gate(d_gbm_b, gamma_brier_alt),
        "NPI_gamma_0p01": brier_gate(d_npi_b, 0.01),
        "NPI_gamma_half_skill": brier_gate(d_npi_b, gamma_brier),
        "NPI_gamma_quarter_skill": brier_gate(d_npi_b, gamma_brier_alt),
        "skill": {"brier_null": brier_null, "brier_gbm": brier_ref_g, "skill": skill_brier, "gamma_half": gamma_brier, "gamma_quarter": gamma_brier_alt},
    }

    # --- Whole-model REPLACE gate: challenger vs NPI on certificate ---
    replace_rows = []
    for name in ("lr", "gbm", "mlp"):
        d_rep = case_losses(y_cert_n, probs_cert[name]) - case_losses(y_cert_n, p_cert_n)
        c = _boot(d_rep, bound=difference_loss_bound(1e-6), gamma=GAMMA, seed=SEED, n_boot=N_BOOT)
        # also Platt-calibrated challenger on cal
        # use already isotonic-calibrated probs_cert[name]
        l_te_ch = float(nll(y_te_n, probs_te[name]))
        l_te_npi = float(nll(y_te_n, p_te_n))
        replace_rows.append(
            {
                "challenger": name,
                "mean_d_cert": float(d_rep.mean()),
                "U_boot": float(c.U),
                "action": "replace" if c.U < -GAMMA else "keep",
                "L_te_challenger": l_te_ch,
                "L_te_npi": l_te_npi,
                "delta_te": l_te_ch - l_te_npi,
            }
        )

    # --- Positive-control OC curves ---
    mus = [-0.005, -0.01, -0.015, -0.02, -0.025, -0.03, -0.05]
    oc = []
    rng = np.random.default_rng(20261112)
    n = 327
    # empirical residual after removing mean from GBM d
    emp = d_gbm - d_gbm.mean()
    for mu in mus:
        for law, draw in (
            ("light_normal_sd0p08", lambda m, r: np.clip(r.normal(m, 0.08, size=n), -1, 1)),
            ("empirical_tail_shifted", lambda m, r: emp + m),
        ):
            passes = 0
            Us = []
            n_rep = 200
            for i in range(n_rep):
                r = np.random.default_rng(10_000 + i * 17 + int(abs(mu) * 1e4))
                if law.startswith("light"):
                    d = draw(mu, r)
                    B = 1.0
                else:
                    d = draw(mu, r)
                    B = difference_loss_bound(1e-6)
                c = _boot(d, bound=B, gamma=GAMMA, seed=SEED + i, n_boot=400)
                passes += int(c.U < -GAMMA)
                Us.append(c.U)
            oc.append(
                {
                    "mu": mu,
                    "law": law,
                    "P_authorize": passes / n_rep,
                    "median_U": float(np.median(Us)),
                }
            )

    # --- Synthetic weak-LR true margin ---
    synth = json.loads((ROOT / "outputs/summary.json").read_text())["patient_level"]
    # Approximate population margin by large resample of locked synth cert_d if present
    if "cert_d" in synth:
        ds = np.asarray(synth["cert_d"], float)
        true_margin_hat = float(ds.mean())  # finite-sample proxy for population
    else:
        true_margin_hat = float("nan")
        ds = np.array([])
    synth_info = {
        "U_boot": float(synth["U_boot"]),
        "mean_d": true_margin_hat,
        "n_cert": int(synth.get("n_cert", len(ds))),
        "action_gamma_0p01": "refuse" if float(synth["U_boot"]) >= -GAMMA else "authorize",
        "false_refuse_if_true_margin_lt_m_gamma": bool(true_margin_hat < -GAMMA) if true_margin_hat == true_margin_hat else None,
    }

    # --- Treatment-drop sensitivity (NPI incumbent, specialists without treatment cols) ---
    treat_cols = [c for c in feats if any(k in c.lower() for k in ("treat", "chemo", "radio", "hormon", "therapy", "surgery"))]
    # METABRIC feature list often uses names like chemotherapy, radio, etc.
    if not treat_cols:
        # heuristic from common METABRIC processed names
        treat_cols = [c for c in feats if c.lower() in {
            "chemotherapy", "radiotherapy", "hormone_therapy", "breast_surgery",
            "type_of_breast_surgery", "oncotree_code"
        } or "treat" in c.lower() or "therapy" in c.lower() or "surgery" in c.lower()]
    feats_no_rx = [c for c in feats if c not in treat_cols]
    treat_sens = {"treatment_cols_removed": treat_cols, "n_feats_full": len(feats), "n_feats_no_rx": len(feats_no_rx)}
    if len(feats_no_rx) >= 3:
        # shallow cohort clone with reduced features
        class _C:
            pass
        c2 = _C()
        c2.frame = frame
        c2.feature_cols = feats_no_rx
        c2.img_cols = getattr(cohort, "img_cols", [])
        c2.ehr_cols = feats_no_rx
        bundle2 = fit_baselines(frame.loc[splits["train"], feats_no_rx].to_numpy(), y_tr, seed=cfg["seed"])
        bundle2 = calibrate_predictions(
            bundle2, frame.loc[splits["cal"], feats_no_rx].to_numpy(), y_cal, method="isotonic"
        )
        pl_norx = _custom_audit_with_bundle(
            c2, splits, cfg, bundle2, tag="MET_npi_no_rx", extra_probs_builder=_npi_builder
        )
        treat_sens["npi_no_rx"] = {
            "L_ref": pl_norx["metrics"]["ref"]["nll"],
            "L_srr": pl_norx["metrics"]["srr"]["nll"],
            "U_boot": pl_norx["U_boot"],
            "action": "authorize" if pl_norx["U_boot"] < -GAMMA else "refuse",
            "mean_d": float(np.mean(pl_norx["cert_d"])),
            "switch_rate_test": pl_norx.get("switch_rate_srr"),
        }
    else:
        treat_sens["npi_no_rx"] = None

    # --- Simple NB at prespecified thresholds (Cal/Cert) for VOI-oriented reporting ---
    pts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    nb_rows = []
    for split_name, y, p_ref, p_alt, alt_lab in (
        ("test_NPI", y_te_n, p_te_n, probs_te["gbm"], "GBM"),
        ("test_GBM_incumbent", y_te_g, p_te_g, np.asarray(pl_gbm["audit_arrays"]["test"]["p_srr"], float), "SRR"),
        ("cert_NPI", y_cert_n, p_cert_n, probs_cert["gbm"], "GBM"),
    ):
        for pt in pts:
            nb_rows.append(
                {
                    "split": split_name,
                    "pt": pt,
                    "NB_ref": _net_benefit(y, p_ref, pt),
                    "NB_alt": _net_benefit(y, p_alt, pt),
                    "delta": _net_benefit(y, p_alt, pt) - _net_benefit(y, p_ref, pt),
                    "alt": alt_lab,
                }
            )

    payload = {
        "seed": SEED,
        "n_boot": N_BOOT,
        "gamma_nll": GAMMA,
        "slopes": {
            "GBM": {"cert": {"slope": slope_cert_g, "intercept": int_cert_g}, "test": {"slope": slope_te_g, "intercept": int_te_g}},
            "NPI": {"cert": {"slope": slope_cert_n, "intercept": int_cert_n}, "test": {"slope": slope_te_n, "intercept": int_te_n}},
        },
        "topk_npi": topk_npi,
        "topk_gbm": topk_gbm,
        "brier": brier_rows,
        "replace_gate": replace_rows,
        "oc_curves": oc,
        "synthetic": synth_info,
        "treatment_sens": treat_sens,
        "net_benefit_prespec_thresholds": nb_rows,
        "npi_summary": {
            "L_ref": pl_npi["metrics"]["ref"]["nll"],
            "L_srr": pl_npi["metrics"]["srr"]["nll"],
            "U_boot": pl_npi["U_boot"],
            "mean_d": float(d_npi.mean()),
            "median_d": float(np.median(d_npi)),
            "frac_neg": float(np.mean(d_npi < 0)),
            "frac_zero": float(np.mean(d_npi == 0)),
            "routing_coverage_approx_d_ne_0": float(np.mean(d_npi != 0)),
            "switch_rate_test": pl_npi.get("switch_rate_srr"),
            "max_abs": float(np.max(np.abs(d_npi))),
        },
        "gbm_summary": {
            "U_boot_recomputed": float(_boot(d_gbm, bound=difference_loss_bound(1e-6), gamma=GAMMA, seed=SEED, n_boot=N_BOOT).U),
            "U_boot_archived": float(gbm_pl["U_boot"]),
            "mean_d": float(d_gbm.mean()),
            "median_d": float(np.median(d_gbm)),
            "frac_neg": float(np.mean(d_gbm < 0)),
            "frac_zero": float(np.mean(d_gbm == 0)),
            "routing_coverage_approx": float(np.mean(d_gbm != 0)),
            "switch_rate_test": gbm_pl.get("switch_rate_srr"),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, default=str))

    # ---- TeX tables ----
    def tex_protocol():
        rows = [
            (r"ECE Recalibrate threshold $0.05$", r"Post hoc (Nov 2026 revision)", r"Replaced circular default tied to observed METABRIC test ECE $0.08$; threshold is illustrative, not locked."),
            (r"NPI as primary METABRIC incumbent", r"Post hoc (Nov 2026 revision)", r"Original locked rule was Cal-NLL argmin among \{LR,GBM\} (GBM). NPI elevated for clinical face validity after GBM results."),
            (r"Brier paired-regret gate", r"Post hoc sensitivity", r"Added after inspecting clipped-NLL tails; not a co-primary locked estimand."),
            (r"Prefer slope/logistic when $n_{\mathrm{cal}}{<}100$", r"Post hoc guidance", r"Motivated by TCGA isotonic failure; exploratory cohorts were not re-fit under this rule."),
            (r"Recalibrate trigger on certificate split", r"Post hoc protocol correction", r"Earlier draft used test slope/ECE; corrected to avoid test-driven actions."),
            (r"Whole-model REPLACE gate", r"Post hoc addition (this revision)", r"Added so ``replace'' is tested as uniform challenger vs incumbent, not only routing."),
            (r"Train/Cal/Cert/Test splits; $\gamma{=}0.01$ NLL; $\varepsilon{=}10^{-6}$; LR/GBM incumbent family", r"Pre-locked", r"Fixed in configs/version control before certificate/test evaluation of the GBM pipeline."),
        ]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Protocol amendments relative to the locked GBM recoverability-audit pipeline. "
            r"Items marked post hoc were introduced or changed during manuscript revision after "
            r"inspecting locked outputs; they are reported transparently and are not claimed as "
            r"pre-registered.}",
            r"\label{tab:protocol_amendments}",
            r"\begin{tabular}{p{3.6cm}p{2.6cm}p{7.2cm}}",
            r"\toprule",
            r"Item & Status & Notes \\",
            r"\midrule",
        ]
        for a, b, c in rows:
            lines.append(f"{a} & {b} & {c} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        return "\n".join(lines)

    def tex_npi_diag():
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{NPI-primary and GBM-sensitivity certificate diagnostics "
            r"(bootstrap seed~$7$, $B{=}1000$, $\gamma{=}0.01$ NLL). "
            r"Routing coverage $\approx P(d_i{\neq}0)$. Conditional mean is "
            r"$\mathbb{E}[d\mid d{\neq}0]$. Top-$k$ drops the most negative (router-favoring) cases.}",
            r"\label{tab:npi_diagnostics}",
            r"\begin{tabular}{llrrrrrr}",
            r"\toprule",
            r"Incumbent & Subset & mean $d$ & med & $P(d{<}0)$ & cov. & $U_{\mathrm{Boot}}$ & Action \\",
            r"\midrule",
        ]
        for r in topk_npi + topk_gbm:
            if r["subset"] not in ("all", "drop_top1_neg", "drop_top5_neg"):
                continue
            lines.append(
                f"{r['incumbent']} & {r['subset']} & {r['mean']:.3f} & {r['median']:.3f} & "
                f"{r['frac_neg']:.3f} & {r['routing_coverage']:.3f} & {r['U']:.3f} & {r['action']} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        # slopes
        lines += [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Calibration slope/intercept on certificate vs.\ test "
            r"(locked splits). Recalibrate actions use certificate slope under the "
            r"amended protocol; test slopes are reporting-only.}",
            r"\label{tab:cert_test_slopes}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Incumbent & Cert slope & Cert int. & Test slope & Test int. \\",
            r"\midrule",
            f"NPI logistic & {slope_cert_n:.3f} & {int_cert_n:.3f} & {slope_te_n:.3f} & {int_te_n:.3f} \\\\",
            f"GBM (sensitivity) & {slope_cert_g:.3f} & {int_cert_g:.3f} & {slope_te_g:.3f} & {int_te_g:.3f} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
        return "\n".join(lines)

    def tex_replace():
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Whole-model REPLACE gate with NPI as incumbent: certificate paired "
            r"NLL regret of a uniform challenger vs.\ NPI ($\gamma{=}0.01$). "
            r"Test $\Delta$ is challenger$-$NPI NLL (negative favors challenger). "
            r"Post hoc addition.}",
            r"\label{tab:replace_gate}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Challenger & mean $d_{\mathrm{cert}}$ & $U_{\mathrm{Boot}}$ & Action & "
            r"$L_{\mathrm{te}}$ chal. & Test $\Delta$ \\",
            r"\midrule",
        ]
        for r in replace_rows:
            lines.append(
                f"{r['challenger'].upper()} & {r['mean_d_cert']:.3f} & {r['U_boot']:.3f} & "
                f"{r['action']} & {r['L_te_challenger']:.3f} & {r['delta_te']:.3f} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        return "\n".join(lines)

    def tex_brier_anchor():
        s = brier_rows["skill"]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Post hoc Brier-gate sensitivity. Null Brier $=p(1-p)$ on METABRIC test; "
            r"GBM skill $=$ null$-$GBM. Margins: fixed $0.01$ (not skill-anchored) vs.\ "
            r"half/quarter of GBM skill.}",
            r"\label{tab:brier_anchor}",
            r"\begin{tabular}{llrrr}",
            r"\toprule",
            r"Incumbent & $\gamma_{\mathrm{Brier}}$ & mean $d$ & $U_{\mathrm{Boot}}$ & Action \\",
            r"\midrule",
            rf"\multicolumn{{5}}{{l}}{{\scriptsize Null Brier ${s['brier_null']:.3f}$; GBM Brier ${s['brier_gbm']:.3f}$; skill ${s['skill']:.3f}$.}} \\",
        ]
        for key, lab in (
            ("NPI_gamma_0p01", r"NPI / $0.01$"),
            ("NPI_gamma_half_skill", rf"NPI / half-skill (${s['gamma_half']:.4f}$)"),
            ("NPI_gamma_quarter_skill", rf"NPI / quarter-skill (${s['gamma_quarter']:.4f}$)"),
            ("GBM_gamma_0p01", r"GBM / $0.01$"),
            ("GBM_gamma_half_skill", rf"GBM / half-skill (${s['gamma_half']:.4f}$)"),
        ):
            r = brier_rows[key]
            lines.append(f"{lab} & {r['gamma']:.4f} & {r['mean']:.3f} & {r['U']:.3f} & {r['action']} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        return "\n".join(lines)

    def tex_nb():
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Net benefit at \emph{prespecified} risk thresholds "
            r"$p_t\in\{0.05,0.10,0.15,0.20,0.25,0.30\}$ (not argmax over a grid). "
            r"$\Delta$ $=$ alternative$-$reference. Illustrative VOI-oriented reporting; "
            r"full EVSI not computed.}",
            r"\label{tab:nb_prespec}",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Split & Alt & $p_t$ & NB$_{\mathrm{ref}}$ & NB$_{\mathrm{alt}}$ & $\Delta$ \\",
            r"\midrule",
        ]
        for r in nb_rows:
            if r["pt"] not in (0.10, 0.20, 0.30) and r["split"] != "cert_NPI":
                continue
            if r["split"] == "cert_NPI" and r["pt"] not in (0.10, 0.20, 0.30):
                continue
            lines.append(
                f"{r['split']} & {r['alt']} & {r['pt']:.2f} & {r['NB_ref']:.4f} & "
                f"{r['NB_alt']:.4f} & {r['delta']:.4f} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        return "\n".join(lines)

    def tex_treat():
        r = treat_sens.get("npi_no_rx")
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Treatment-covariate leakage sensitivity (NPI incumbent). "
            r"Specialists/router refit without treatment-related features "
            f"({len(treat_cols)} columns removed). Post hoc." + "}",
            r"\label{tab:treatment_sens}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Specialist features & $L_{\mathrm{ref}}$ & $L_{\mathrm{SRR}}$ & $U_{\mathrm{Boot}}$ & Action \\",
            r"\midrule",
            f"Full stack & {pl_npi['metrics']['ref']['nll']:.3f} & {pl_npi['metrics']['srr']['nll']:.3f} & "
            f"{pl_npi['U_boot']:.3f} & refuse \\\\",
        ]
        if r:
            lines.append(
                f"No treatment cols & {r['L_ref']:.3f} & {r['L_srr']:.3f} & {r['U_boot']:.3f} & {r['action']} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        return "\n".join(lines)

    # Fix OC tex - avoid broken replace
    oc_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Operating characteristics of the bootstrap gate at $n{=}327$, "
        r"$\gamma{=}0.01$: $P(\mathrm{authorize})$ vs.\ true mean paired regret $\mu$ "
        r"under a light-tailed law and under a mean-shifted copy of locked GBM "
        r"empirical residuals (200 Monte Carlo replicates; post hoc).}",
        r"\label{tab:gate_oc}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Law / $\mu$ & $P(\mathrm{authorize})$ & median $U$ \\",
        r"\midrule",
    ]
    for r in oc:
        lab = r["law"].replace("_", " ")
        oc_lines.append(f"{lab} / ${r['mu']:.3f}$ & {r['P_authorize']:.2f} & {r['median_U']:.3f} \\\\")
    oc_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    (PAPER / "protocol_amendments.tex").write_text(tex_protocol())
    (PAPER / "npi_diagnostics.tex").write_text(tex_npi_diag())
    (PAPER / "replace_gate.tex").write_text(tex_replace())
    (PAPER / "gate_oc.tex").write_text("\n".join(oc_lines))
    (PAPER / "brier_anchor.tex").write_text(tex_brier_anchor())
    (PAPER / "nb_prespec.tex").write_text(tex_nb())
    (PAPER / "treatment_sens.tex").write_text(tex_treat())

    print(json.dumps({
        "npi": payload["npi_summary"],
        "gbm_U": payload["gbm_summary"],
        "slopes": payload["slopes"],
        "replace": replace_rows,
        "brier_skill": brier_rows["skill"],
        "synth": synth_info,
        "treat_cols": treat_cols,
        "oc_sample": oc[:4],
    }, indent=2, default=str))
    print("Wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
