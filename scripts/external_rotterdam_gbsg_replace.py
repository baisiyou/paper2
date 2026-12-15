#!/usr/bin/env python3
"""Rotterdam -> GBSG transport with IPCW-NLL as primary REPLACE analysis.

Primary: keep all GBSG patients; split cert/test on the full cohort; evaluate
with IPCW weights (censored-before-horizon get w=0 in the mean but enter KM).
Sensitivity: complete-case binary NLL on evaluable patients only.

Also reports KM 60-month event probability vs complete-case prevalence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "gbsg_external_replace.json"
PAPER = ROOT / "paper" / "tables"
HORIZON_DAYS = 1826.0  # ~60 months
GAMMA = 0.01
SEED = 7
N_BOOT = 2000


def km_censoring_survival(time: np.ndarray, event: np.ndarray):
    t = np.asarray(time, float)
    e = np.asarray(event, float)
    c = (1.0 - e).astype(float)
    order = np.argsort(t)
    t_s, c_s = t[order], c[order]
    surv = 1.0
    times = [0.0]
    values = [1.0]
    n = len(t_s)
    i = 0
    while i < n:
        ti = t_s[i]
        at_risk = n - i
        d = 0
        while i < n and t_s[i] == ti:
            d += int(c_s[i] == 1)
            i += 1
        if at_risk > 0 and d > 0:
            surv *= 1.0 - d / at_risk
        times.append(float(ti))
        values.append(float(max(surv, 1e-6)))
    times = np.asarray(times)
    values = np.asarray(values)

    def G(query):
        q = np.atleast_1d(np.asarray(query, float))
        idx = np.searchsorted(times, q, side="right") - 1
        idx = np.clip(idx, 0, len(values) - 1)
        return values[idx]

    return G


def km_event_cuminc(time: np.ndarray, event: np.ndarray, horizon: float) -> float:
    """1 - KM survival at horizon (no competing risks)."""
    t = np.asarray(time, float)
    e = np.asarray(event, float)
    order = np.argsort(t)
    t_s, e_s = t[order], e[order]
    surv = 1.0
    n = len(t_s)
    i = 0
    while i < n:
        ti = t_s[i]
        if ti > horizon:
            break
        at_risk = n - i
        d = 0
        c = 0
        while i < n and t_s[i] == ti:
            if e_s[i] == 1:
                d += 1
            else:
                c += 1
            i += 1
        if at_risk > 0 and d > 0:
            surv *= 1.0 - d / at_risk
    return float(1.0 - surv)


def prep_full(path: Path, time_col: str, event_col: str, size_is_cat: bool):
    df = pd.read_csv(path)
    if size_is_cat and df["size"].dtype == object:
        mid = {"<=20": 15.0, "20-50": 35.0, ">50": 60.0}
        df["size_mm"] = df["size"].map(mid).astype(float)
    else:
        df["size_mm"] = df["size"].astype(float)
    for c in ["age", "grade", "nodes", "pgr", "er", "hormon", "meno"]:
        df[c] = df[c].astype(float)
    nodes = df["nodes"].values
    node_c = np.where(nodes == 0, 1, np.where(nodes <= 3, 2, 3))
    df["npi"] = 0.2 * (df["size_mm"] / 10.0) + df["grade"] + node_c
    t = df[time_col].astype(float).values
    e = df[event_col].astype(int).values
    y = np.full(len(df), np.nan)
    y[t > HORIZON_DAYS] = 0.0
    y[(e == 1) & (t <= HORIZON_DAYS)] = 1.0
    evaluable = np.isfinite(y)
    return df.reset_index(drop=True), t, e, y, evaluable


def fit_platt(model, Xtr, ytr, Xcal, ycal):
    model.fit(Xtr, ytr)

    def _logit_p(X):
        p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    pl = LogisticRegression(max_iter=2000)
    pl.fit(_logit_p(Xcal), ycal)

    def pred(X):
        return pl.predict_proba(_logit_p(X))[:, 1]

    return pred


def case_nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ipcw_weights(time, event, evaluable, fit_mask):
    """Fit G on fit_mask patients; return raw and mean-normalized weights on all."""
    G = km_censoring_survival(time[fit_mask], event[fit_mask])
    t_star = np.minimum(time, HORIZON_DAYS)
    g = np.clip(G(t_star), 1e-3, 1.0)
    w_raw = np.zeros(len(time), float)
    w_raw[evaluable] = 1.0 / g[evaluable]
    w_norm = w_raw.copy()
    if evaluable.any():
        w_norm[evaluable] = w_raw[evaluable] / w_raw[evaluable].mean()
    return w_raw, w_norm


def weighted_mean_delta(d, w, mask):
    ww = w[mask]
    if ww.sum() <= 0:
        return float("nan")
    return float(np.sum(ww * d[mask]) / np.sum(ww))


def boot_U_weighted(d, w, mask, gamma=GAMMA, seed=SEED, n_boot=N_BOOT):
    """Bootstrap upper (1-alpha) quantile of weighted mean of d on mask."""
    idx = np.where(mask)[0]
    d_m = d[idx]
    w_m = w[idx]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, float)
    n = len(idx)
    for i in range(n_boot):
        draw = rng.integers(0, n, n)
        ww = w_m[draw]
        means[i] = np.sum(ww * d_m[draw]) / np.sum(ww)
    U = float(np.quantile(means, 0.95))
    return U, weighted_mean_delta(d, w, mask)


def boot_ci_weighted(d, w, mask, seed=SEED, n_boot=N_BOOT):
    idx = np.where(mask)[0]
    d_m, w_m = d[idx], w[idx]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, float)
    n = len(idx)
    for i in range(n_boot):
        draw = rng.integers(0, n, n)
        ww = w_m[draw]
        means[i] = np.sum(ww * d_m[draw]) / np.sum(ww)
    lo, hi = np.quantile(means, [0.025, 0.975])
    m = weighted_mean_delta(d, w, mask)
    return m, float(lo), float(hi)


def main():
    rot_df, t_r, e_r, y_r, ev_r = prep_full(
        ROOT / "data/imaging/rotterdam.csv", "rtime", "recur", True
    )
    gbs_df, t_g, e_g, y_g, ev_g = prep_full(
        ROOT / "data/imaging/gbsg.csv", "rfstime", "status", False
    )
    feat = ["age", "size_mm", "grade", "nodes", "pgr", "er", "hormon", "meno"]

    # Rotterdam training: complete-case (evaluable) as development set
    rot = rot_df.loc[ev_r].reset_index(drop=True)
    y_rot = y_r[ev_r]
    tr, cal = train_test_split(
        np.arange(len(rot)), test_size=0.25, random_state=SEED, stratify=y_rot
    )

    # GBSG: split FULL cohort (including censored-pre)
    # Stratify on evaluable*y when possible: use 3-level label
    strat = np.full(len(gbs_df), 2, int)  # 2 = censored-pre
    strat[ev_g & (y_g == 0)] = 0
    strat[ev_g & (y_g == 1)] = 1
    cert, test = train_test_split(
        np.arange(len(gbs_df)), test_size=0.5, random_state=SEED, stratify=strat
    )

    pred_g = fit_platt(
        GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=SEED
        ),
        rot.loc[tr, feat].values,
        y_rot[tr],
        rot.loc[cal, feat].values,
        y_rot[cal],
    )
    pred_n = fit_platt(
        LogisticRegression(max_iter=2000),
        rot.loc[tr, ["npi"]].values,
        y_rot[tr],
        rot.loc[cal, ["npi"]].values,
        y_rot[cal],
    )

    # IPCW weights: fit G on GBSG non-test (cert + anyone not in test)
    fit_G_mask = np.ones(len(gbs_df), bool)
    fit_G_mask[test] = False
    w_raw, w_norm = ipcw_weights(t_g, e_g, ev_g, fit_G_mask)

    def scored(idx):
        pn = pred_n(gbs_df.loc[idx, ["npi"]].values)
        pg = pred_g(gbs_df.loc[idx, feat].values)
        return pn, pg

    pn_c, pg_c = scored(cert)
    pn_t, pg_t = scored(test)

    # Paired case losses only defined on evaluable; zeros elsewhere
    d_cert = np.zeros(len(cert), float)
    d_test = np.zeros(len(test), float)
    mask_c = ev_g[cert]
    mask_t = ev_g[test]
    d_cert[mask_c] = case_nll(pg_c[mask_c], y_g[cert][mask_c]) - case_nll(
        pn_c[mask_c], y_g[cert][mask_c]
    )
    d_test[mask_t] = case_nll(pg_t[mask_t], y_g[test][mask_t]) - case_nll(
        pn_t[mask_t], y_g[test][mask_t]
    )
    # Note: d = ell_GBM - ell_NPI; REPLACE uses challenger=GBM vs incumbent=NPI
    # Authorize if U on mean(ell_chal - ell_inc) < -gamma, i.e. GBM better

    w_c = w_norm[cert]
    w_t = w_norm[test]

    U_ipcw, mean_d_ipcw = boot_U_weighted(d_cert, w_c, mask_c)
    # pooled delta NPI - GBM = -(ell_gbm - ell_npi) on cert+test evaluable
    d_pool = np.concatenate([d_cert[mask_c], d_test[mask_t]])
    w_pool = np.concatenate([w_c[mask_c], w_t[mask_t]])
    # For pooled report use Delta = NPI - GBM = -d
    delta_pool = -d_pool
    m_pool, lo_pool, hi_pool = boot_ci_weighted(
        -np.concatenate([d_cert, d_test]),
        np.concatenate([w_c, w_t]),
        np.concatenate([mask_c, mask_t]),
    )
    m_cert = -mean_d_ipcw
    m_test = -weighted_mean_delta(d_test, w_t, mask_t)

    # IPCW NLL levels on test
    def wnll(p, idx):
        m = ev_g[idx]
        return float(
            np.sum(w_norm[idx][m] * case_nll(p[m], y_g[idx][m])) / np.sum(w_norm[idx][m])
        )

    nll_npi_ipcw = wnll(pn_t, test)
    nll_gbm_ipcw = wnll(pg_t, test)
    # prevalence constant under IPCW
    prev_w = float(np.sum(w_norm[test][mask_t] * y_g[test][mask_t]) / np.sum(w_norm[test][mask_t]))
    p_const = np.full(mask_t.sum(), prev_w)
    nll_const_ipcw = float(
        np.sum(w_norm[test][mask_t] * case_nll(p_const, y_g[test][mask_t]))
        / np.sum(w_norm[test][mask_t])
    )

    # Complete-case sensitivity on same split, evaluable only
    d_cc = d_cert[mask_c]
    rng = np.random.default_rng(SEED)
    U_cc = float(np.quantile([d_cc[rng.integers(0, len(d_cc), len(d_cc))].mean() for _ in range(N_BOOT)], 0.95))
    mean_d_cc = float(d_cc.mean())
    # test complete-case NLLs
    nll_npi_cc = float(case_nll(pn_t[mask_t], y_g[test][mask_t]).mean())
    nll_gbm_cc = float(case_nll(pg_t[mask_t], y_g[test][mask_t]).mean())
    delta_cc = nll_npi_cc - nll_gbm_cc
    prev_cc = float(y_g[test][mask_t].mean())
    nll_const_cc = float(case_nll(np.full(mask_t.sum(), prev_cc), y_g[test][mask_t]).mean())

    # AUROC on evaluable test
    auroc_npi = float(roc_auc_score(y_g[test][mask_t], pn_t[mask_t]))
    auroc_gbm = float(roc_auc_score(y_g[test][mask_t], pg_t[mask_t]))

    km_rate = km_event_cuminc(t_g, e_g, HORIZON_DAYS)
    cc_rate = float(y_g[ev_g].mean())
    sigma_ipcw = float(np.sqrt(np.average((d_cert[mask_c] - mean_d_ipcw) ** 2, weights=w_c[mask_c])))

    # Certificate-fit intercept recalibration (protocol departure) on evaluable cert.
    # Fit intercept with the SAME IPCW weights used at evaluation (avoids fitting at
    # complete-case prevalence ~0.70 then scoring under IPCW prevalence ~0.51).
    def intercept_recal_weighted(p_c, y_c, w_c, p_t):
        p_c = np.clip(np.asarray(p_c, float), 1e-6, 1 - 1e-6)
        y_c = np.asarray(y_c, float)
        w_c = np.asarray(w_c, float)
        logit = np.log(p_c / (1 - p_c))

        def nll_a(a):
            q = 1 / (1 + np.exp(-(a + logit)))
            q = np.clip(q, 1e-6, 1 - 1e-6)
            loss = -(y_c * np.log(q) + (1 - y_c) * np.log(1 - q))
            return float(np.sum(w_c * loss) / np.sum(w_c))

        grid = np.linspace(-2, 2, 81)
        a_hat = float(grid[int(np.argmin([nll_a(a) for a in grid]))])
        for _ in range(25):
            q = 1 / (1 + np.exp(-(a_hat + logit)))
            g = np.sum(w_c * (q - y_c)) / np.sum(w_c)
            h = np.sum(w_c * q * (1 - q)) / np.sum(w_c) + 1e-8
            a_hat -= g / h
        logit_t = np.log(np.clip(p_t, 1e-6, 1 - 1e-6) / (1 - np.clip(p_t, 1e-6, 1 - 1e-6)))
        p_t2 = 1 / (1 + np.exp(-(a_hat + logit_t)))
        return float(a_hat), p_t2

    a_n, pn_t2 = intercept_recal_weighted(
        pn_c[mask_c], y_g[cert][mask_c], w_c[mask_c], pn_t[mask_t]
    )
    a_g, pg_t2 = intercept_recal_weighted(
        pg_c[mask_c], y_g[cert][mask_c], w_c[mask_c], pg_t[mask_t]
    )
    nll_n_rec = float(
        np.sum(w_t[mask_t] * case_nll(pn_t2, y_g[test][mask_t])) / np.sum(w_t[mask_t])
    )
    nll_g_rec = float(
        np.sum(w_t[mask_t] * case_nll(pg_t2, y_g[test][mask_t])) / np.sum(w_t[mask_t])
    )

    out = {
        "n_rotterdam_source": int(len(rot_df)),
        "n_rotterdam_evaluable": int(ev_r.sum()),
        "n_gbsg_source": int(len(gbs_df)),
        "n_gbsg_evaluable": int(ev_g.sum()),
        "n_gbsg_censored_pre": int((~ev_g).sum()),
        "n_train": int(len(tr)),
        "n_cal": int(len(cal)),
        "n_cert": int(len(cert)),
        "n_test": int(len(test)),
        "n_cert_evaluable": int(mask_c.sum()),
        "n_test_evaluable": int(mask_t.sum()),
        "km_event_60mo": km_rate,
        "complete_case_event_rate": cc_rate,
        "primary": "ipcw_nll",
        "ipcw": {
            "U": U_ipcw,
            "mean_d_gbm_minus_npi": mean_d_ipcw,
            "replace": bool(U_ipcw < -GAMMA),
            "delta_npi_minus_gbm_cert": m_cert,
            "delta_npi_minus_gbm_test": m_test,
            "delta_npi_minus_gbm_pooled": m_pool,
            "delta_pooled_ci": [lo_pool, hi_pool],
            "test_nll_npi": nll_npi_ipcw,
            "test_nll_gbm": nll_gbm_ipcw,
            "test_nll_constant": nll_const_ipcw,
            "prev_weighted_test": prev_w,
            "sigma": sigma_ipcw,
            "after_intercept": {
                "a_npi": a_n,
                "a_gbm": a_g,
                "test_nll_npi": nll_n_rec,
                "test_nll_gbm": nll_g_rec,
                "delta": nll_n_rec - nll_g_rec,
            },
        },
        "complete_case_sensitivity": {
            "U": U_cc,
            "mean_d_gbm_minus_npi": mean_d_cc,
            "replace": bool(U_cc < -GAMMA),
            "test_nll_npi": nll_npi_cc,
            "test_nll_gbm": nll_gbm_cc,
            "test_nll_constant": nll_const_cc,
            "delta": delta_cc,
            "prev_test": prev_cc,
        },
        "auroc_npi": auroc_npi,
        "auroc_gbm": auroc_gbm,
        "prev_rotterdam": float(y_rot.mean()),
        "authorize_needs_mean_d": float(-GAMMA - 1.64485 * sigma_ipcw / np.sqrt(max(1, mask_c.sum()))),
        "gamma": GAMMA,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    # Write main + supplement tables (avoid backslashes inside f-expressions)
    ip = out["ipcw"]
    cc = out["complete_case_sensitivity"]
    need = out["authorize_needs_mean_d"]
    act_ip = "Refuse" if not ip["replace"] else "Authorize"
    act_cc = "Refuse" if not cc["replace"] else "Authorize"
    pct_cens = 100.0 * out["n_gbsg_censored_pre"] / out["n_gbsg_source"]
    ci0, ci1 = ip["delta_pooled_ci"]
    ai = ip["after_intercept"]

    def W(path, lines):
        path.write_text("\n".join(lines) + "\n")

    W(
        PAPER / "external_gbsg.tex",
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Rotterdam$\to$GBSG transport (Platt-NPI vs Platt-GBM; 60-month RFS).",
            r"\textbf{Primary:} IPCW-weighted NLL on the full GBSG split (certificate/test",
            rf"$n{{=}}{out['n_cert']}/{out['n_test']}$; evaluable ${out['n_cert_evaluable']}/{out['n_test_evaluable']}$).",
            rf"KM 60-month event probability ${out['km_event_60mo']:.2f}$ vs complete-case rate",
            rf"${out['complete_case_event_rate']:.2f}$. Complete-case rows are sensitivity only.",
            r"Intercept recalibration on the certificate half departs from the main Cal-then-Cert",
            r"protocol. Detail: Supplement.}",
            r"\label{tab:external_gbsg}",
            r"\begin{tabular}{lc}",
            r"\toprule",
            r"Quantity & Estimate \\",
            r"\midrule",
            rf"Rotterdam train$+$cal / GBSG cert / test $n$ & {out['n_train']}+{out['n_cal']} / {out['n_cert']} / {out['n_test']} \\",
            rf"KM 60-mo event / complete-case event rate & {out['km_event_60mo']:.2f} / {out['complete_case_event_rate']:.2f} \\",
            (
                "Authorize needs mean $d{\\lesssim}$ (IPCW $\\sigma{=}"
                + f"{ip['sigma']:.3f}$) & ${need:.3f}$ \\\\"
            ),
            r"\midrule",
            r"\multicolumn{2}{l}{\emph{Primary IPCW REPLACE (pre-recalibration)}} \\",
            (
                "Certificate mean $d$ (GBM$-$NPI) / $U_{0.95}$ / REPLACE & $"
                + f"{ip['mean_d_gbm_minus_npi']:+.3f}$ / ${ip['U']:.3f}$ / {act_ip} \\\\"
            ),
            (
                "$\\Delta$NLL NPI$-$GBM: cert / test / pooled [95\\% CI] & $"
                + f"{ip['delta_npi_minus_gbm_cert']:+.3f}$ / ${ip['delta_npi_minus_gbm_test']:+.3f}$ / "
                + f"${ip['delta_npi_minus_gbm_pooled']:+.3f}$ [${ci0:+.3f}$, ${ci1:+.3f}$] \\\\"
            ),
            (
                "IPCW test NLL NPI / GBM / constant (prev ${\\approx}"
                + f"{ip['prev_weighted_test']:.2f}$) & ${ip['test_nll_npi']:.3f}$ / "
                + f"${ip['test_nll_gbm']:.3f}$ / ${ip['test_nll_constant']:.3f}$ \\\\"
            ),
            (
                "After cert-fit intercept (protocol departure): test NLL / $\\Delta$ & $"
                + f"{ai['test_nll_npi']:.3f}$ / ${ai['test_nll_gbm']:.3f}$ (${ai['delta']:+.3f}$) \\\\"
            ),
            r"\midrule",
            r"\multicolumn{2}{l}{\emph{Complete-case sensitivity (evaluable only)}} \\",
            (
                "CC mean $d$ / $U_{0.95}$ / REPLACE & $"
                + f"{cc['mean_d_gbm_minus_npi']:+.3f}$ / ${cc['U']:.3f}$ / {act_cc} \\\\"
            ),
            (
                "CC test NLL NPI / GBM / $\\Delta$ & $"
                + f"{cc['test_nll_npi']:.3f}$ / ${cc['test_nll_gbm']:.3f}$ / ${cc['delta']:+.3f}$ \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ],
    )

    W(
        PAPER / "external_gbsg_supp.tex",
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Rotterdam$\to$GBSG external transport (supplement). Models trained on",
            r"Rotterdam complete-case train/cal; GBSG split 50/50 on the \emph{full} cohort",
            r"(seed~7), including patients censored before 60 months. Primary gate uses",
            r"IPCW-weighted paired NLL; complete-case is sensitivity.",
            r"Intercept recalibration estimates $a$ on the certificate evaluable half and",
            r"scores the test evaluable half (protocol departure).}",
            r"\label{tab:external_gbsg_supp}",
            r"\begin{tabular}{lc}",
            r"\toprule",
            r"Quantity & Estimate \\",
            r"\midrule",
            r"\multicolumn{2}{l}{\emph{Participant flow}} \\",
            rf"Rotterdam source $\to$ 60-mo evaluable & {out['n_rotterdam_source']} $\to$ {out['n_rotterdam_evaluable']} \\",
            rf"GBSG source / evaluable / censored before 60\,mo & {out['n_gbsg_source']} / {out['n_gbsg_evaluable']} / {out['n_gbsg_censored_pre']} ({pct_cens:.0f}\%) \\",
            rf"KM 60-mo event probability / complete-case event rate & {out['km_event_60mo']:.3f} / {out['complete_case_event_rate']:.3f} \\",
            rf"Rotterdam train / cal $n$ & {out['n_train']} / {out['n_cal']} \\",
            rf"GBSG certificate / test $n$ (evaluable) & {out['n_cert']} / {out['n_test']} ({out['n_cert_evaluable']} / {out['n_test_evaluable']}) \\",
            r"\midrule",
            r"\multicolumn{2}{l}{\emph{Primary IPCW certificate REPLACE}} \\",
            (
                "Mean $d$ (GBM$-$NPI) / $U_{0.95}$ / action & $"
                + f"{ip['mean_d_gbm_minus_npi']:+.3f}$ / ${ip['U']:.3f}$ / {act_ip} \\\\"
            ),
            rf"AUROC NPI / GBM (evaluable test) & {out['auroc_npi']:.3f} / {out['auroc_gbm']:.3f} \\",
            r"\midrule",
            r"\multicolumn{2}{l}{\emph{Certificate-fit intercept (protocol departure), IPCW test}} \\",
            (
                "Intercept $a$ (NPI / GBM) & $"
                + f"{ai['a_npi']:.3f}$ / ${ai['a_gbm']:.3f}$ \\\\"
            ),
            (
                "Test NLL NPI / GBM after recal ($\\Delta$) & $"
                + f"{ai['test_nll_npi']:.3f}$ / ${ai['test_nll_gbm']:.3f}$ (${ai['delta']:+.3f}$) \\\\"
            ),
            r"\midrule",
            r"\multicolumn{2}{l}{\emph{Complete-case sensitivity}} \\",
            (
                "CC $U_{0.95}$ / test $\\Delta$NLL (NPI$-$GBM) & $"
                + f"{cc['U']:.3f}$ / ${cc['delta']:+.3f}$ \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ],
    )
    print("wrote", PAPER / "external_gbsg.tex")
    print("wrote", PAPER / "external_gbsg_supp.tex")


if __name__ == "__main__":
    main()
