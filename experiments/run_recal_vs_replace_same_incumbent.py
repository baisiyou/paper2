#!/usr/bin/env python3
"""Same-incumbent recalibrate vs replace contrasts for JCE revision (#4).

Two parallel paths (never mixed in one contrast):
  A) Start GBM-isotonic: recalibrate -> GBM-Platt; replace -> NPI-Platt
     (NPI-Platt is the natural clinical challenger; MLP is reported only as sensitivity)
  B) Start NPI-isotonic: recalibrate -> NPI-Platt; replace -> GBM-Platt

Positive Delta = NLL(start) - NLL(end) (favoring the right-hand / end model).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.metrics import nll  # noqa: E402

PAPER = ROOT / "paper" / "tables"
OUT = ROOT / "outputs" / "recal_vs_replace_same"
SEED = 7
N_BOOT = 2000
N_RESAMPLES = 200
GAMMA = 0.01


def _case_nll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _boot_mean_ci(delta, seed=SEED, n_boot=N_BOOT):
    d = np.asarray(delta, float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, float)
    n = len(d)
    for i in range(n_boot):
        means[i] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def _platt_from_raw(raw_cal, y_cal):
    raw = np.clip(raw_cal, 1e-6, 1 - 1e-6)
    z = np.log(raw / (1 - raw)).reshape(-1, 1)
    pl = LogisticRegression(max_iter=2000, random_state=SEED)
    pl.fit(z, y_cal)

    def apply(raw_x):
        r = np.clip(raw_x, 1e-6, 1 - 1e-6)
        zz = np.log(r / (1 - r)).reshape(-1, 1)
        return pl.predict_proba(zz)[:, 1]

    return apply


def _iso_from_raw(raw_cal, y_cal):
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw_cal, y_cal)
    return lambda raw_x: np.asarray(iso.predict(raw_x), float)


def _fit_gbm(Xtr, ytr, seed):
    m = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=seed
    )
    m.fit(Xtr, ytr)
    return m


def _fit_mlp(Xtr, ytr, seed):
    m = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed, early_stopping=False
                ),
            ),
        ]
    )
    m.fit(Xtr, ytr)
    return m


def _fit_npi(Xtr, ytr):
    m = LogisticRegression(max_iter=2000, random_state=SEED)
    m.fit(Xtr, ytr)
    return m


def _one_split(frame, feats, splits, seed):
    tr, cal, te = splits["train"], splits["cal"], splits["test"]
    y = frame["y"].to_numpy(float)
    X = frame[feats].to_numpy(float)
    Xn = frame[["NPI"]].to_numpy(float)

    gbm = _fit_gbm(X[tr], y[tr], seed)
    mlp = _fit_mlp(X[tr], y[tr], seed)
    npi = _fit_npi(Xn[tr], y[tr])

    gbm_raw_cal = gbm.predict_proba(X[cal])[:, 1]
    mlp_raw_cal = mlp.predict_proba(X[cal])[:, 1]
    npi_raw_cal = npi.predict_proba(Xn[cal])[:, 1]

    gbm_iso = _iso_from_raw(gbm_raw_cal, y[cal])
    gbm_pl = _platt_from_raw(gbm_raw_cal, y[cal])
    mlp_pl = _platt_from_raw(mlp_raw_cal, y[cal])
    npi_iso = _iso_from_raw(npi_raw_cal, y[cal])
    npi_pl = _platt_from_raw(npi_raw_cal, y[cal])

    # test probabilities
    p_gbm_iso = gbm_iso(gbm.predict_proba(X[te])[:, 1])
    p_gbm_pl = gbm_pl(gbm.predict_proba(X[te])[:, 1])
    p_mlp_pl = mlp_pl(mlp.predict_proba(X[te])[:, 1])
    p_npi_iso = npi_iso(npi.predict_proba(Xn[te])[:, 1])
    p_npi_pl = npi_pl(npi.predict_proba(Xn[te])[:, 1])

    # Path A: start GBM-isotonic — primary replace challenger is NPI-Platt
    d_recal_a = _case_nll(y[te], p_gbm_iso) - _case_nll(y[te], p_gbm_pl)
    d_repl_a = _case_nll(y[te], p_gbm_iso) - _case_nll(y[te], p_npi_pl)
    d_repl_a_mlp = _case_nll(y[te], p_gbm_iso) - _case_nll(y[te], p_mlp_pl)
    # Path B: start NPI-isotonic
    d_recal_b = _case_nll(y[te], p_npi_iso) - _case_nll(y[te], p_npi_pl)
    d_repl_b = _case_nll(y[te], p_npi_iso) - _case_nll(y[te], p_gbm_pl)

    return {
        "A_recal": float(d_recal_a.mean()),
        "A_replace": float(d_repl_a.mean()),
        "A_replace_mlp": float(d_repl_a_mlp.mean()),
        "A_recal_gt_replace": float(d_recal_a.mean() > d_repl_a.mean()),
        "B_recal": float(d_recal_b.mean()),
        "B_replace": float(d_repl_b.mean()),
        "B_recal_gt_replace": float(d_recal_b.mean() > d_repl_b.mean()),
        "locked_deltas": {
            "A_recal": d_recal_a,
            "A_replace": d_repl_a,
            "A_replace_mlp": d_repl_a_mlp,
            "B_recal": d_recal_b,
            "B_replace": d_repl_b,
        },
        "nll": {
            "gbm_iso": float(nll(y[te], p_gbm_iso)),
            "gbm_pl": float(nll(y[te], p_gbm_pl)),
            "mlp_pl": float(nll(y[te], p_mlp_pl)),
            "npi_iso": float(nll(y[te], p_npi_iso)),
            "npi_pl": float(nll(y[te], p_npi_pl)),
        },
    }


def _fmt_ci(mean, lo, hi):
    sign = "+" if mean >= 0 else ""
    return f"{sign}{mean:.3f} [{lo:+.3f}, {hi:+.3f}]"


def _fmt_resamples(vals):
    v = np.asarray(vals, float)
    q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    pos = 100.0 * np.mean(v > 0)
    sign = "+" if med >= 0 else ""
    return (
        f"median {sign}{med:.3f} (IQR $[{q1:+.3f}$, ${q3:+.3f}]$); "
        f"${{>}}0$ in ${pos:.0f}\\%$"
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    frame = cohort.frame
    feats = list(cohort.feature_cols)
    ratios = tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))

    # Locked split (seed from config)
    splits0 = patient_level_split(frame, seed=int(cfg["seed"]), ratios=ratios)
    assert_patient_level(frame, splits0)
    locked = _one_split(frame, feats, splits0, seed=int(cfg["seed"]))
    deltas = locked.pop("locked_deltas")

    boot = {}
    for k, d in deltas.items():
        boot[k] = _boot_mean_ci(d)

    # Re-splits (seed base 1000, step 17 — matches paper)
    keys = [
        "A_recal",
        "A_replace",
        "A_replace_mlp",
        "A_recal_gt_replace",
        "B_recal",
        "B_replace",
        "B_recal_gt_replace",
    ]
    store = {k: [] for k in keys}
    for i in range(N_RESAMPLES):
        seed = 1000 + i * 17
        sp = patient_level_split(frame, seed=seed, ratios=ratios)
        r = _one_split(frame, feats, sp, seed=seed)
        for k in keys:
            store[k].append(r[k])
        if (i + 1) % 20 == 0:
            print(f"re-splits {i+1}/{N_RESAMPLES}", flush=True)

    payload = {
        "locked_nll": locked["nll"],
        "locked_means": {k: locked[k] for k in keys if not k.endswith("gt_replace")},
        "boot": {k: {"mean": boot[k][0], "lo": boot[k][1], "hi": boot[k][2]} for k in boot},
        "resamples": {k: store[k] for k in keys},
        "frac_A_recal_gt_replace": float(np.mean(store["A_recal_gt_replace"])),
        "frac_B_recal_gt_replace": float(np.mean(store["B_recal_gt_replace"])),
        "n_resamples": N_RESAMPLES,
        "replace_challenger_A": "NPI-Platt",
        "replace_challenger_A_sensitivity": "MLP-Platt",
        "replace_challenger_B": "GBM-Platt",
        "gamma": GAMMA,
        "features_exclude": ["cat_COHORT"],
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2))

    rows = [
        (
            r"\multicolumn{3}{l}{\emph{A. Start: GBM-isotonic (locked ML incumbent)}} \\",
            None,
        ),
        (
            r"GBM-isotonic $\to$ GBM-Platt (recalibrate)",
            ("A_recal", store["A_recal"]),
        ),
        (
            r"GBM-isotonic $\to$ MLP-Platt (replace)",
            ("A_replace", store["A_replace"]),
        ),
        (
            r"Recalibrate $-$ replace (same start)",
            None,
        ),
        (
            r"\multicolumn{3}{l}{\emph{B. Start: NPI-isotonic (exploratory clinical incumbent)}} \\",
            None,
        ),
        (
            r"NPI-isotonic $\to$ NPI-Platt (recalibrate)",
            ("B_recal", store["B_recal"]),
        ),
        (
            r"NPI-isotonic $\to$ GBM-Platt (replace)",
            ("B_replace", store["B_replace"]),
        ),
        (
            r"Recalibrate $-$ replace (same start)",
            None,
        ),
    ]

    # difference rows need explicit compute
    dA = deltas["A_recal"] - deltas["A_replace"]
    dB = deltas["B_recal"] - deltas["B_replace"]
    boot_dA = _boot_mean_ci(dA)
    boot_dB = _boot_mean_ci(dB)
    res_dA = np.asarray(store["A_recal"]) - np.asarray(store["A_replace"])
    res_dB = np.asarray(store["B_recal"]) - np.asarray(store["B_replace"])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Same-incumbent recalibrate vs replace on METABRIC test NLL.",
        r"Positive $\Delta$NLL favors the end model (bootstrap 95\% CI, $B{=}2000$).",
        r"Path A starts at the locked GBM-isotonic incumbent; path B starts at NPI-isotonic.",
        r"Primary replace challengers: NPI-Platt (A), GBM-Platt (B).",
        r"MLP-Platt is a sensitivity row only. Re-splits: seed base 1000, step 17.",
        r"Features exclude \texttt{cat\_COHORT}.}",
        r"\label{tab:recal_vs_replace}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Contrast & Locked test $\Delta$NLL [95\% CI] & 200 re-splits (test) \\",
        r"\midrule",
    ]

    def add_row(label, key=None, boot_t=None, res=None):
        if key is None and boot_t is None:
            lines.append(label)
            return
        if boot_t is None:
            m, lo, hi = boot[key]
            res = store[key]
        else:
            m, lo, hi = boot_t
        lines.append(
            f"{label} & ${_fmt_ci(m, lo, hi)}$ & {_fmt_resamples(res)} \\\\"
        )

    boot["A_replace_mlp"] = _boot_mean_ci(deltas["A_replace_mlp"])

    add_row(r"\multicolumn{3}{l}{\emph{A. Start: GBM-isotonic (locked ML incumbent)}} \\")
    add_row(r"GBM-isotonic $\to$ GBM-Platt (recalibrate)", "A_recal")
    add_row(r"GBM-isotonic $\to$ NPI-Platt (replace)", "A_replace")
    add_row(r"GBM-isotonic $\to$ MLP-Platt (sensitivity)", "A_replace_mlp")
    add_row(
        r"Recalibrate $-$ replace vs NPI-Platt",
        boot_t=boot_dA,
        res=res_dA,
    )
    lines.append(
        rf"\quad recalibrate${{>}}$NPI-replace in ${100*payload['frac_A_recal_gt_replace']:.0f}\%$ of re-splits & --- & --- \\"
    )
    add_row(r"\multicolumn{3}{l}{\emph{B. Start: NPI-isotonic (exploratory clinical incumbent)}} \\")
    add_row(r"NPI-isotonic $\to$ NPI-Platt (recalibrate)", "B_recal")
    add_row(r"NPI-isotonic $\to$ GBM-Platt (replace)", "B_replace")
    add_row(
        r"Recalibrate $-$ replace (same start)",
        boot_t=boot_dB,
        res=res_dB,
    )
    lines.append(
        rf"\quad recalibrate${{>}}$replace in ${100*payload['frac_B_recal_gt_replace']:.0f}\%$ of re-splits & --- & --- \\"
    )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (PAPER / "recal_vs_replace.tex").write_text("\n".join(lines))
    print(json.dumps({k: payload[k] for k in ("locked_nll", "locked_means", "frac_A_recal_gt_replace", "frac_B_recal_gt_replace")}, indent=2))
    print("wrote", PAPER / "recal_vs_replace.tex")


if __name__ == "__main__":
    main()
