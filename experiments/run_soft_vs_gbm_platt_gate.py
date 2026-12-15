#!/usr/bin/env python3
"""Post-hoc soft-ensemble gates vs GBM-Platt on the locked no-COHORT split.

Uses locked soft / router / isotonic-GBM predictions from
outputs/metabric/summary.json (audit_arrays) and only re-fits GBM-Platt from
raw GBM scores on Cal (same Platt recipe as recal_vs_replace_same). Writes:

  outputs/soft_vs_gbm_platt/summary.json
  outputs/soft_vs_gbm_platt/predictions.npz
  paper/tables/soft_gate_pass.tex
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.baselines import fit_baselines, predict_proba_bundle  # noqa: E402
from srr.certify import certify_from_differences  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import patient_level_split  # noqa: E402

OUT = ROOT / "outputs" / "soft_vs_gbm_platt"
PAPER = ROOT / "paper" / "tables"
SEED = 7
GAMMA = 0.01
EPS = 1e-6
N_BOOT = 1000


def _case_nll(y, p, eps=EPS):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _fmt_signed(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}f}"


def _gate_label(pass_cert: bool, pass_test: bool, *, primary_refuse: bool = False) -> str:
    if primary_refuse:
        return "refuse"
    if pass_cert and pass_test:
        return "pass cert / pass test"
    if pass_cert:
        return "pass cert / fail test"
    return "fail cert / fail test"


def main() -> None:
    locked = json.loads((ROOT / "outputs" / "metabric" / "summary.json").read_text())
    pl = locked["patient_level"]
    aa = pl["audit_arrays"]
    y_cert = np.asarray(aa["cert"]["y"], float)
    y_te = np.asarray(aa["test"]["y"], float)
    p_iso_cert = np.asarray(aa["cert"]["p_ref"], float)
    p_iso_te = np.asarray(aa["test"]["p_ref"], float)
    p_srr_cert = np.asarray(aa["cert"]["p_srr"], float)
    p_srr_te = np.asarray(aa["test"]["p_srr"], float)

    soft_names = ("stacking", "weighted_ensemble", "moe_gate")
    soft_labels = {
        "stacking": "Stacking",
        "weighted_ensemble": "Weighted ensemble",
        "moe_gate": "MoE gate",
    }
    soft_cert = {n: np.asarray(aa["cert"][f"p_{n}"], float) for n in soft_names}
    soft_te = {n: np.asarray(aa["test"][f"p_{n}"], float) for n in soft_names}

    cfg = yaml.safe_load((ROOT / "configs" / "metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    feats = [c for c in cohort.feature_cols if c != "cat_COHORT"]
    assert "cat_COHORT" not in feats
    frame = cohort.frame
    splits = patient_level_split(
        frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    )
    tr, cal, cert, te = splits["train"], splits["cal"], splits["cert"], splits["test"]
    assert np.allclose(frame.loc[te, "y"].to_numpy(float), y_te)
    assert np.allclose(frame.loc[cert, "y"].to_numpy(float), y_cert)

    Xtr = frame.loc[tr, feats].to_numpy(float)
    ytr = frame.loc[tr, "y"].to_numpy(float)
    Xcal = frame.loc[cal, feats].to_numpy(float)
    ycal = frame.loc[cal, "y"].to_numpy(float)
    Xcert = frame.loc[cert, feats].to_numpy(float)
    Xte = frame.loc[te, feats].to_numpy(float)

    base = fit_baselines(Xtr, ytr, seed=SEED)
    raw_cal = predict_proba_bundle(base, Xcal, calibrated=False)["gbm"]
    raw_cert = predict_proba_bundle(base, Xcert, calibrated=False)["gbm"]
    raw_te = predict_proba_bundle(base, Xte, calibrated=False)["gbm"]
    z = np.log(np.clip(raw_cal, EPS, 1 - EPS) / (1 - np.clip(raw_cal, EPS, 1 - EPS))).reshape(-1, 1)
    platt = LogisticRegression(max_iter=2000, random_state=SEED).fit(z, ycal)

    def apply_platt(raw: np.ndarray) -> np.ndarray:
        r = np.clip(raw, EPS, 1 - EPS)
        zz = np.log(r / (1 - r)).reshape(-1, 1)
        return platt.predict_proba(zz)[:, 1]

    p_platt_cert = apply_platt(raw_cert)
    p_platt_te = apply_platt(raw_te)

    # Sanity: locked iso GBM on test should match audit p_ref
    from srr.baselines import calibrate_predictions

    bundle_iso = calibrate_predictions(base, Xcal, ycal, method="isotonic")
    iso_te_check = predict_proba_bundle(bundle_iso, Xte, calibrated=True)["gbm"]
    if not np.allclose(iso_te_check, p_iso_te, atol=1e-8):
        raise SystemExit("Locked isotonic GBM predictions do not match re-fit; abort.")

    def gate(d: np.ndarray) -> dict:
        res = certify_from_differences(
            d, alpha=0.05, n_boot=N_BOOT, seed=SEED, method="bootstrap", margin_gamma=GAMMA
        )
        return {
            "mean_d": float(res.mean_D),
            "U": float(res.U),
            "pass": bool(res.U < -GAMMA),
            "ci95": list(res.ci_twosided) if res.ci_twosided else None,
        }

    rows = []
    # Router vs iso: certificate U/mean from locked pipeline; test recomputed
    d_r_c = np.asarray(pl["cert_d"], float)
    d_r_t = _case_nll(y_te, p_srr_te) - _case_nll(y_te, p_iso_te)
    g_r_c = {
        "mean_d": float(np.mean(d_r_c)),
        "U": float(pl["U_boot"]),
        "pass": float(pl["U_boot"]) < -GAMMA,
        "ci95": None,
        "source": "locked_summary.json",
    }
    g_r_t = gate(d_r_t)
    rows.append(
        {
            "incumbent": "iso-GBM",
            "challenger": "Selective router",
            "challenger_key": "srr",
            "cert": g_r_c,
            "test": g_r_t,
            "test_nll": float(_case_nll(y_te, p_srr_te).mean()),
            "primary_refuse": True,
        }
    )

    soft_vs_iso = {}
    soft_vs_platt = {}
    for name in soft_names:
        d_c = _case_nll(y_cert, soft_cert[name]) - _case_nll(y_cert, p_iso_cert)
        d_t = _case_nll(y_te, soft_te[name]) - _case_nll(y_te, p_iso_te)
        g_c, g_t = gate(d_c), gate(d_t)
        soft_vs_iso[name] = {"cert": g_c, "test": g_t}
        rows.append(
            {
                "incumbent": "iso-GBM",
                "challenger": soft_labels[name],
                "challenger_key": name,
                "cert": g_c,
                "test": g_t,
                "test_nll": float(_case_nll(y_te, soft_te[name]).mean()),
                "primary_refuse": False,
            }
        )

        d_pc = _case_nll(y_cert, soft_cert[name]) - _case_nll(y_cert, p_platt_cert)
        d_pt = _case_nll(y_te, soft_te[name]) - _case_nll(y_te, p_platt_te)
        gp_c, gp_t = gate(d_pc), gate(d_pt)
        soft_vs_platt[name] = {"cert": gp_c, "test": gp_t}
        rows.append(
            {
                "incumbent": "GBM-Platt",
                "challenger": soft_labels[name],
                "challenger_key": name,
                "cert": gp_c,
                "test": gp_t,
                "test_nll": float(_case_nll(y_te, soft_te[name]).mean()),
                "primary_refuse": False,
                "post_hoc": True,
            }
        )

    iso_test_nll = float(_case_nll(y_te, p_iso_te).mean())
    platt_test_nll = float(_case_nll(y_te, p_platt_te).mean())
    near_cert = int(((p_iso_cert <= EPS) | (p_iso_cert >= 1 - EPS)).sum())
    near_te = int(((p_iso_te <= EPS) | (p_iso_te >= 1 - EPS)).sum())
    wrong_cert = int(
        (((p_iso_cert >= 0.5) != (y_cert >= 0.5)) & ((p_iso_cert <= EPS) | (p_iso_cert >= 1 - EPS))).sum()
    )
    wrong_te = int(
        (((p_iso_te >= 0.5) != (y_te >= 0.5)) & ((p_iso_te <= EPS) | (p_iso_te >= 1 - EPS))).sum()
    )

    summary = {
        "note": "Post-hoc soft vs GBM-Platt gate; soft preds from locked summary.json audit_arrays.",
        "gamma": GAMMA,
        "seed": SEED,
        "n_boot": N_BOOT,
        "iso_gbm_test_nll": iso_test_nll,
        "gbm_platt_test_nll": platt_test_nll,
        "isotonic_extremes": {
            "cert_near_0_1": near_cert,
            "cert_wrong": wrong_cert,
            "test_near_0_1": near_te,
            "test_wrong": wrong_te,
        },
        "soft_vs_iso": soft_vs_iso,
        "soft_vs_platt": soft_vs_platt,
        "router_vs_iso": {"cert": g_r_c, "test": g_r_t, "test_nll": rows[0]["test_nll"]},
        "locked_certification_soft_U": {
            k: {"U": v["U"], "mean_D": v["mean_D"]} for k, v in pl["certification_soft"].items()
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        OUT / "predictions.npz",
        y_cert=y_cert,
        y_test=y_te,
        p_iso_cert=p_iso_cert,
        p_iso_test=p_iso_te,
        p_platt_cert=p_platt_cert,
        p_platt_test=p_platt_te,
        p_srr_cert=p_srr_cert,
        p_srr_test=p_srr_te,
        **{f"p_{n}_cert": soft_cert[n] for n in soft_names},
        **{f"p_{n}_test": soft_te[n] for n in soft_names},
    )

    # Prefer locked soft cert U/mean for iso block (matches primary pipeline gate)
    locked_soft = pl["certification_soft"]

    def tex_row(inc, chal, cert_U, cert_m, test_U, test_m, test_nll, label):
        return (
            f"{inc} & {chal} & ${_fmt_signed(cert_U)}$ / ${_fmt_signed(cert_m)}$ & "
            f"${_fmt_signed(test_U)}$ / ${_fmt_signed(test_m)}$ & "
            f"${test_nll:.3f}$ & {label} \\\\"
        )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Pre-fixed report-only soft challengers on the locked no-\texttt{COHORT}",
        r"METABRIC certificate ($\gamma{=}0.01$).",
        r"Primary rows compare each soft model to the isotonic-GBM incumbent used in the",
        r"locked pipeline. Post hoc rows replace that incumbent with GBM-Platt on the",
        r"same split (soft probabilities taken from the locked audit arrays; GBM-Platt",
        r"re-fit from raw GBM on Cal). $U$ is the one-sided 95\% bootstrap upper bound on",
        r"$d_i=\ell_{\mathrm{chal}}-\ell_{\mathrm{inc}}$; pass requires $U{<}{-}\gamma$.",
        r"Report-only audits do \emph{not} authorize deployment.}",
        r"\label{tab:soft_gate_pass}",
        r"\begin{tabular}{llrrrl}",
        r"\toprule",
        r"Incumbent & Challenger & Cert $U$ / $\bar d$ & Test $U$ / $\bar d$ & Test NLL & Gate \\",
        r"\midrule",
        rf"\multicolumn{{6}}{{l}}{{\emph{{Locked incumbent $=$ isotonic GBM (test NLL ${iso_test_nll:.3f}$)}}}} \\",
        tex_row(
            "iso-GBM",
            "Selective router",
            g_r_c["U"],
            g_r_c["mean_d"],
            g_r_t["U"],
            g_r_t["mean_d"],
            rows[0]["test_nll"],
            "refuse",
        ),
    ]
    for name in soft_names:
        g_c = {
            "U": float(locked_soft[name]["U"]),
            "mean_d": float(locked_soft[name]["mean_D"]),
            "pass": float(locked_soft[name]["U"]) < -GAMMA,
        }
        g_t = soft_vs_iso[name]["test"]
        lines.append(
            tex_row(
                "iso-GBM",
                soft_labels[name],
                g_c["U"],
                g_c["mean_d"],
                g_t["U"],
                g_t["mean_d"],
                float(_case_nll(y_te, soft_te[name]).mean()),
                _gate_label(g_c["pass"], g_t["pass"]),
            )
        )
    lines += [
        r"\midrule",
        rf"\multicolumn{{6}}{{l}}{{\emph{{Post hoc incumbent $=$ GBM-Platt (test NLL ${platt_test_nll:.3f}$)}}}} \\",
    ]
    for name in soft_names:
        g_c = soft_vs_platt[name]["cert"]
        g_t = soft_vs_platt[name]["test"]
        lines.append(
            tex_row(
                "GBM-Platt",
                soft_labels[name],
                g_c["U"],
                g_c["mean_d"],
                g_t["U"],
                g_t["mean_d"],
                float(_case_nll(y_te, soft_te[name]).mean()),
                _gate_label(g_c["pass"], g_t["pass"]),
            )
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"",
        r"\vspace{0.3em}",
        r"{\footnotesize Soft certificate passes vs isotonic GBM remain at",
        r"$\varepsilon{\in}\{0.01,0.02\}$ clipping, but much of the NLL gap reflects",
        rf"smoothing of isotonic extremes (${near_cert}$ cert / ${near_te}$ test probabilities near $0$/$1$).",
        r"Gains vs GBM-Platt on test are only ${\approx}0.001$--$0.005{<}\gamma$.",
        r"Bonferroni $K{=}4$ sensitivity: stacking/weighted still pass the iso-GBM",
        r"certificate gate; MoE does not.}",
        r"\end{table}",
        r"",
    ]
    (PAPER / "soft_gate_pass.tex").write_text("\n".join(lines))
    print(json.dumps(summary["soft_vs_platt"], indent=2))
    print("wrote", OUT / "summary.json")
    print("wrote", PAPER / "soft_gate_pass.tex")


if __name__ == "__main__":
    main()
