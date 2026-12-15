#!/usr/bin/env python3
"""Recompute METABRIC NB/EVSI (Table nb_evsi_compact) + closed testing without COHORT."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_jce_revision_bundle import authorize, run_closed_testing  # noqa: E402
from run_mdm_evsi import _evsi_bootstrap_two_models  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402

PAPER = ROOT / "paper" / "tables"
OUT = ROOT / "outputs" / "nb_evsi_closed_no_cohort"
SEED = 7
GAMMA = 0.01
B_NB = 2000
PTS_COMPACT = (0.15, 0.20)
PTS_CERT = (0.10, 0.15, 0.20, 0.30)
PER_10K = 10_000


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _platt(raw_cal, y_cal, raw_all):
    z = _logit(raw_cal).reshape(-1, 1)
    pl = LogisticRegression(max_iter=2000, random_state=SEED).fit(z, y_cal)
    return pl.predict_proba(_logit(raw_all).reshape(-1, 1))[:, 1]


def _nb(y, p, pt):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    pred = p >= pt
    tp = ((pred == 1) & (y == 1)).mean()
    fp = ((pred == 1) & (y == 0)).mean()
    return float(tp - fp * (pt / max(1e-12, 1 - pt)))


def _nb_all(y, pt):
    y = np.asarray(y, float)
    return float(y.mean() - (1 - y.mean()) * (pt / max(1e-12, 1 - pt)))


def _boot_delta(y, p_gbm, p_npi, pt, n_boot=B_NB, seed=SEED):
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        ii = idx[b]
        deltas[b] = _nb(y[ii], p_gbm[ii], pt) - _nb(y[ii], p_npi[ii], pt)
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    point = _nb(y, p_gbm, pt) - _nb(y, p_npi, pt)
    return float(point), float(lo), float(hi)


def _fmt_delta(d, lo=None, hi=None):
    s = f"${d:+.3f}$"
    if lo is None:
        return s
    return f"{s} $[{lo:+.3f}$, ${hi:+.3f}$]"


def _evsi_batched(y, p_npi, p_gbm, pt, n_future, include_all=True, batches=6, m_batch=400, seed=SEED):
    """Bayesian-bootstrap EVSI with MC SE across batches (matches evsi.tex C/D note)."""
    rng = np.random.default_rng(seed + int(1000 * pt) + (0 if include_all else 17))
    evsis, evpis, bests = [], [], []
    for b in range(batches):
        sub = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        if include_all:
            r = _evsi_bootstrap_two_models(y, p_npi, p_gbm, pt, n_future, sub, m=m_batch)
        else:
            r = _evsi_bootstrap_three(y, p_npi, p_gbm, pt, n_future, sub, m=m_batch)
        evsis.append(r["EVSI"])
        evpis.append(r["EVPI"])
        bests.append(r["best_current"])
    evsis = np.asarray(evsis, float)
    evpis = np.asarray(evpis, float)
    # majority best
    from collections import Counter

    best = Counter(bests).most_common(1)[0][0]
    return {
        "pt": pt,
        "n_future": n_future,
        "include_all": include_all,
        "EVSI_mean": float(evsis.mean()),
        "EVSI_se": float(evsis.std(ddof=1) / np.sqrt(batches)),
        "EVPI_mean": float(evpis.mean()),
        "EVPI_se": float(evpis.std(ddof=1) / np.sqrt(batches)),
        "EVSI_per_10k": float(evsis.mean() * PER_10K),
        "best_current": best,
        "batches": batches,
        "m_batch": m_batch,
    }


def _evsi_bootstrap_three(y, p_npi, p_gbm, pt, n_future, rng, m=500):
    """Same as four-way but strategies {none, NPI, GBM} only (Panel D)."""
    n = len(y)
    odds = pt / (1.0 - pt)
    c_all = y - (1.0 - y) * odds
    c_npi = (p_npi >= pt) * c_all
    c_gbm = (p_gbm >= pt) * c_all
    w = rng.exponential(1.0, size=(m, n))
    w /= w.sum(axis=1, keepdims=True)
    nb_none = np.zeros(m)
    nb_npi = (w * c_npi).sum(axis=1)
    nb_gbm = (w * c_gbm).sum(axis=1)
    nb_stack = np.stack([nb_none, nb_npi, nb_gbm], axis=0)
    nb_truth = nb_stack.max(axis=0)
    enb_current = float(nb_stack.mean(axis=1).max())
    enb_truth = float(nb_truth.mean())
    evpi = enb_truth - enb_current
    nb_sample = np.empty(m)
    for j in range(m):
        idx = rng.choice(n, size=n_future, replace=True, p=w[j])
        y_p = np.concatenate([y, y[idx]])
        pn_p = np.concatenate([p_npi, p_npi[idx]])
        pg_p = np.concatenate([p_gbm, p_gbm[idx]])
        c_all_p = y_p - (1.0 - y_p) * odds
        nbs = np.array(
            [
                0.0,
                float(np.mean((pn_p >= pt) * c_all_p)),
                float(np.mean((pg_p >= pt) * c_all_p)),
            ]
        )
        nb_sample[j] = nb_stack[int(nbs.argmax()), j]
    evsi = float(nb_sample.mean()) - enb_current
    names = ["none", "npi", "gbm"]
    return {
        "EVPI": max(0.0, evpi),
        "EVSI": max(0.0, evsi),
        "best_current": names[int(nb_stack.mean(axis=1).argmax())],
    }


def fit_platt_models(frame, feats, splits):
    tr, cal = splits["train"], splits["cal"]
    y = frame["y"].to_numpy(float)
    X = frame[feats].to_numpy(float)
    Xn = frame[["NPI"]].to_numpy(float)
    npi = LogisticRegression(max_iter=2000, random_state=SEED).fit(Xn[tr], y[tr])
    gbm = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=SEED
    ).fit(X[tr], y[tr])
    p_npi = _platt(npi.predict_proba(Xn[cal])[:, 1], y[cal], npi.predict_proba(Xn)[:, 1])
    p_gbm = _platt(gbm.predict_proba(X[cal])[:, 1], y[cal], gbm.predict_proba(X)[:, 1])
    return y, p_npi, p_gbm


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    frame = cohort.frame
    feats = list(cohort.feature_cols)
    assert "cat_COHORT" not in feats, feats
    print(f"features ({len(feats)}): {feats}", flush=True)

    splits = patient_level_split(
        frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    )
    assert_patient_level(frame, splits)
    cert, te = splits["cert"], splits["test"]
    pooled = np.concatenate([cert, te])

    print("=== fit Platt NPI/GBM ===", flush=True)
    y, p_npi, p_gbm = fit_platt_models(frame, feats, splits)

    # NB rows
    nb_rows = []
    for split_name, idx in (("Certificate", cert), ("Test", te), ("Pooled", pooled)):
        yy, pn, pg = y[idx], p_npi[idx], p_gbm[idx]
        for pt in PTS_CERT:
            d, lo, hi = _boot_delta(yy, pg, pn, pt)
            nb_rows.append(
                {
                    "split": split_name,
                    "pt": pt,
                    "NB_all": _nb_all(yy, pt),
                    "NB_npi": _nb(yy, pn, pt),
                    "NB_gbm": _nb(yy, pg, pt),
                    "delta": d,
                    "lo": lo,
                    "hi": hi,
                    "n": int(len(yy)),
                    "prev": float(yy.mean()),
                }
            )
            print(f"NB {split_name} pt={pt}: Δ={d:+.3f} [{lo:+.3f},{hi:+.3f}]", flush=True)

    # EVSI pooled current, N=4000, panels C/D at 0.15 and 0.20
    print("=== EVSI pooled cert+test ===", flush=True)
    y_p, pn_p, pg_p = y[pooled], p_npi[pooled], p_gbm[pooled]
    evsi_rows = []
    for pt in PTS_COMPACT:
        for include_all, panel in ((True, "C"), (False, "D")):
            r = _evsi_batched(y_p, pn_p, pg_p, pt, n_future=4000, include_all=include_all)
            r["panel"] = panel
            evsi_rows.append(r)
            print(
                f"EVSI panel {panel} pt={pt}: {r['EVSI_per_10k']:.1f}/10k "
                f"(SE {r['EVSI_se']*PER_10K:.1f}) best={r['best_current']}",
                flush=True,
            )

    print("=== closed testing ===", flush=True)
    closed = run_closed_testing(frame, feats, splits)
    print(
        "closed",
        closed["npi_closed"]["action"],
        closed["gbm_closed"]["action"],
        closed["gate_npi_to_gbm"],
        flush=True,
    )

    # --- Write closed_vs_gate.tex ---
    cn, cg, g = closed["npi_closed"], closed["gbm_closed"], closed["gate_npi_to_gbm"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Same METABRIC locked split (no-\texttt{COHORT} features):",
        r"Vergouwe-style closed testing within model class vs certificate",
        r"REPLACE of NPI-Platt by GBM-Platt. Closed testing uses cal$+$test for",
        r"LR updates; the gate uses the certificate only.}",
        r"\label{tab:closed_vs_gate}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Procedure & Action & Test NLL keep/recal/revise & Detail \\",
        r"\midrule",
        f"Closed testing (NPI) & {cn['action']} & {cn['nll_test_orig']:.3f}/{cn['nll_test_recal']:.3f}/{cn['nll_test_revise']:.3f} & "
        + f"$p_{{01}}={cn['p_orig_vs_intercept']:.3f}$ \\\\",
        f"Closed testing (GBM) & {cg['action']} & {cg['nll_test_orig']:.3f}/{cg['nll_test_recal']:.3f}/{cg['nll_test_revise']:.3f} & "
        + f"$p_{{01}}={cg['p_orig_vs_intercept']:.3f}$ \\\\",
        f"Certificate REPLACE (NPI$\\to$GBM) & {g['action']} & --- & $U={g['U']:.3f}$ \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (PAPER / "closed_vs_gate.tex").write_text("\n".join(lines))

    # --- nb_cert.tex ---
    # Match prior layout: CIs for most rows; skip CI for cert 0.30 and high pts if desired
    def row_tex(r, with_ci=True):
        if with_ci:
            return (
                f"{r['split']} & {r['pt']:.2f} & {r['NB_all']:.3f} & {r['NB_npi']:.3f} & "
                f"{r['NB_gbm']:.3f} & {_fmt_delta(r['delta'], r['lo'], r['hi'])} \\\\"
            )
        return (
            f"{r['split']} & {r['pt']:.2f} & {r['NB_all']:.3f} & {r['NB_npi']:.3f} & "
            f"{r['NB_gbm']:.3f} & {_fmt_delta(r['delta'])} \\\\"
        )

    by = {(r["split"], r["pt"]): r for r in nb_rows}
    n_c, n_t, n_p = by[("Certificate", 0.15)]["n"], by[("Test", 0.15)]["n"], by[("Pooled", 0.15)]["n"]
    prev_c, prev_t, prev_p = by[("Certificate", 0.15)]["prev"], by[("Test", 0.15)]["prev"], by[("Pooled", 0.15)]["prev"]
    nbl = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{Same-statistic net benefit on locked METABRIC \emph{certificate} "
            f"($n{{=}}{n_c}$; prevalence ${prev_c*100:.1f}\\%$), "
            r"\emph{test} "
            f"($n{{=}}{n_t}$; ${prev_t*100:.1f}\\%$), "
            r"and pooled cert$+$test "
            f"($n{{=}}{n_p}$; ${prev_p*100:.1f}\\%$), "
            r"no-\texttt{COHORT} features. "
            r"$\Delta_{\mathrm{GBM-NPI}}$ with percentile bootstrap 95\% CIs "
            f"($B{{=}}{B_NB}$) where shown." + "}"
        ),
        r"\label{tab:nb_cert}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Split & $p_t$ & NB$_{\mathrm{all}}$ & NB$_{\mathrm{NPI}}$ & NB$_{\mathrm{GBM}}$ & $\Delta_{\mathrm{GBM-NPI}}$ [95\% CI] \\",
        r"\midrule",
    ]
    order = [
        ("Certificate", 0.10, True),
        ("Certificate", 0.15, True),
        ("Certificate", 0.20, True),
        ("Certificate", 0.30, False),
        ("Test", 0.10, True),
        ("Test", 0.15, True),
        ("Test", 0.20, True),
        ("Test", 0.30, True),
        ("Pooled", 0.15, True),
        ("Pooled", 0.20, True),
    ]
    for split, pt, ci in order:
        nbl.append(row_tex(by[(split, pt)], with_ci=ci))
    nbl += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (PAPER / "nb_cert.tex").write_text("\n".join(nbl))

    # --- nb_evsi_compact.tex ---
    def get_nb(split, pt):
        return by[(split, pt)]

    def evsi_range(pt):
        c = next(r for r in evsi_rows if r["pt"] == pt and r["panel"] == "C")
        d = next(r for r in evsi_rows if r["pt"] == pt and r["panel"] == "D")
        vals = sorted([c["EVSI_per_10k"], d["EVSI_per_10k"]])
        return vals[0], vals[1], c, d

    compact = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Locked METABRIC $\Delta\mathrm{NB}{=}\mathrm{NB}_{\mathrm{GBM}}-\mathrm{NB}_{\mathrm{NPI}}$",
        r"(Platt fits; no-\texttt{COHORT}) and EVSI for $N{=}4{,}000$ new labels under pooled",
        r"current information (Supplement Panels~C/D). Bootstrap 95\% CIs use",
        f"$B{{=}}{B_NB}$ pooled patient-level draws." + "}",
        r"\label{tab:nb_evsi_compact}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"$p_t$ & Cert $\Delta$NB & Test $\Delta$NB & Pooled $\Delta$NB [95\% CI] & EVSI$/10^{4}$ ($N{=}4$k) \\",
        r"\midrule",
    ]
    footnotes = []
    for pt in PTS_COMPACT:
        cnb, tnb, pnb = get_nb("Certificate", pt), get_nb("Test", pt), get_nb("Pooled", pt)
        lo, hi, c_ev, d_ev = evsi_range(pt)
        if pt == 0.15:
            # Panel D often near 0; report as range with dagger if C inflated
            cell = f"$\\approx{lo:.1f}$--${hi:.1f}^\\dagger$"
            footnotes.append(
                f"$^\\dagger$Panel~D (no treat-all) $\\approx{d_ev['EVSI_per_10k']:.1f}$; "
                f"Panel~C $\\approx{c_ev['EVSI_per_10k']:.1f}$."
            )
        else:
            cell = f"${lo:.0f}$--${hi:.0f}$"
        compact.append(
            f"{pt:.2f} & {_fmt_delta(cnb['delta'])} & {_fmt_delta(tnb['delta'])} & "
            f"{_fmt_delta(pnb['delta'], pnb['lo'], pnb['hi'])} & {cell} \\\\"
        )
    compact += [r"\bottomrule", r"\end{tabular}"]
    if footnotes:
        compact += ["", r"\vspace{0.3em}", r"{\footnotesize " + " ".join(footnotes) + "}"]
    compact += [r"\end{table}", ""]
    (PAPER / "nb_evsi_compact.tex").write_text("\n".join(compact))

    # Refresh key C/D rows in evsi.tex caption numbers via sidecar JSON; rewrite full C/D block
    # Keep A/B as previous (test-current) unless we also recompute — recompute A/B quickly at N=4000 only for honesty
    print("=== EVSI test-current A/B refresh at N=4000 ===", flush=True)
    y_t, pn_t, pg_t = y[te], p_npi[te], p_gbm[te]
    ab_rows = []
    for pt in (0.10, 0.15, 0.20):
        for N in (1000, 4000):
            r4 = _evsi_bootstrap_two_models(y_t, pn_t, pg_t, pt, N, np.random.default_rng(SEED + int(pt * 100) + N), m=4000)
            ab_rows.append({"panel": "B", **r4, "EVSI_per_10k": r4["EVSI"] * PER_10K})
            print(f"B pt={pt} N={N}: EVSI/10k={r4['EVSI']*PER_10K:.1f} best={r4['best_current']}", flush=True)

    payload = {
        "features": feats,
        "n_features": len(feats),
        "nb_rows": nb_rows,
        "evsi_pooled": evsi_rows,
        "evsi_test_B": ab_rows,
        "closed": closed,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, default=float))
    print("wrote", OUT / "summary.json")
    print("wrote", PAPER / "nb_evsi_compact.tex")
    print("wrote", PAPER / "nb_cert.tex")
    print("wrote", PAPER / "closed_vs_gate.tex")


if __name__ == "__main__":
    main()
