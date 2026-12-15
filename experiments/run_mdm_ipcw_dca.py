#!/usr/bin/env python3
"""Restore pre-horizon-censored METABRIC patients into splits and compute IPCW DCA.

Complete-case analysis drops 195 patients censored before the 60-month horizon
*before* splitting (N=2185). This script:

1. Keeps locked evaluable train/cal/cert/test membership unchanged.
2. Assigns the 195 censored-before-horizon patients to the four splits with the
   same seed/ratios (seed=7, 0.55/0.15/0.15/0.15).
3. Fits the censoring survival Ĝ on raw non-Test patients (including early-
   censored non-Test) and computes Vickers-style IPCW decision curves on the
   expanded Test (and Cert) sets: censored-pre contribute weight 0 but inflate n.
4. Regenerates absolute complete-case NB (fixes the cert pt=0.30 floor/shift bug)
   and writes Supplement IPCW NB tables.

Models for probabilities are the locked NPI/GBM fits on evaluable train+cal;
censored-pre patients never enter the IPCW TP/FP sums (w=0), so their predicted
risks are unused for NB but the assignment still determines n and Ĝ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_mdm_npi_recal import _apply_iso, _apply_platt, _npi_raw_fit, _nb  # noqa: E402
from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import patient_level_split  # noqa: E402
from srr.survival import binary_at_horizon, km_censoring_survival, parse_status  # noqa: E402

PAPER = ROOT / "paper" / "tables"
OUT = ROOT / "outputs" / "mdm_ipcw_dca"
HORIZON = 60.0
SEED = 7
RATIOS = (0.55, 0.15, 0.15, 0.15)
# Fine grid for figures; tabular summaries still subsample to 0.05 steps
PTS = [round(0.05 + 0.01 * i, 2) for i in range(36)]  # 0.05..0.40
PTS_TAB = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def _load_raw() -> pd.DataFrame:
    raw = pd.read_csv(
        ROOT / "data/imaging/metabric/raw/data_clinical_patient.txt",
        sep="\t",
        comment="#",
    )
    out = pd.DataFrame(
        {
            "patient_id": raw["PATIENT_ID"].astype(str),
            "time": pd.to_numeric(raw["RFS_MONTHS"], errors="coerce"),
            "event": parse_status(raw["RFS_STATUS"]),
            "NPI": pd.to_numeric(raw["NPI"], errors="coerce"),
        }
    )
    return out.loc[out["time"].notna() & out["event"].notna()].copy()


def _assign_censored(cens_pids: np.ndarray, seed: int = SEED, ratios=RATIOS) -> dict[str, list[str]]:
    """Assign censored-pre patients to splits with the locked seed/ratios."""
    rng = np.random.default_rng(seed)
    p = np.asarray(cens_pids, dtype=object).copy()
    rng.shuffle(p)
    n = len(p)
    n_train = int(ratios[0] * n)
    n_cal = int(ratios[1] * n)
    n_cert = int(ratios[2] * n)
    # remainder → test (matches patient_level_split remainder logic)
    i0, i1, i2 = n_train, n_train + n_cal, n_train + n_cal + n_cert
    return {
        "train": [str(x) for x in p[:i0].tolist()],
        "cal": [str(x) for x in p[i0:i1].tolist()],
        "cert": [str(x) for x in p[i1:i2].tolist()],
        "test": [str(x) for x in p[i2:].tolist()],
    }


def _ipcw_nb(y: np.ndarray, p: np.ndarray, w: np.ndarray, pt: float, n_total: int) -> dict:
    """Vickers-style IPCW net benefit; denominator is n_total (incl. w=0)."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    w = np.asarray(w, float)
    assert len(y) == len(p) == len(w)
    assert n_total >= len(y)
    pred = p >= pt
    # Only evaluable rows are passed in; censored-pre are accounted via n_total.
    tp = float(np.sum(w * pred * y))
    fp = float(np.sum(w * pred * (1.0 - y)))
    prev_num = float(np.sum(w * y))
    none_num = float(np.sum(w * (1.0 - y)))
    scale = 1.0 / float(n_total)
    odds = pt / max(1e-12, 1.0 - pt)
    return {
        "NB_none": 0.0,
        "NB_all": scale * (prev_num - odds * none_num),
        "NB_model": scale * (tp - odds * fp),
        "ipcw_prev": float(prev_num / max(w.sum(), 1e-12)),
    }


def _weights_for_pids(raw: pd.DataFrame, pids: list[str], exclude_for_G: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return (y_eval, w_eval, evaluable_mask_on_pids, meta) aligned to pids list.

    Ĝ is fit on raw patients not in exclude_for_G. Weights use un-normalized
    1/G (no mean-1 renormalization) so (1/n)Σ w· is consistent for IPCW means.
    """
    fit = raw.loc[~raw["patient_id"].isin(exclude_for_G)]
    G = km_censoring_survival(fit["time"].to_numpy(), fit["event"].to_numpy())
    te = raw.set_index("patient_id").reindex(pids)
    time = te["time"].to_numpy(dtype=float)
    event = te["event"].to_numpy(dtype=float)
    pack = binary_at_horizon(time, event, HORIZON)
    ev = pack["evaluable"]
    t_star = np.minimum(time, HORIZON)
    g = np.clip(G(t_star), 1e-3, 1.0)
    w = np.zeros(len(pids), dtype=float)
    w[ev] = 1.0 / g[ev]
    meta = {
        "n_pids": len(pids),
        "n_evaluable": int(ev.sum()),
        "n_censored_pre": int((~ev).sum()),
        "n_fit_G": int(len(fit)),
        "w_mean_evaluable": float(w[ev].mean()) if ev.any() else float("nan"),
        "w_max": float(w[ev].max()) if ev.any() else float("nan"),
        "G_at_tstar_mean": float(g[ev].mean()) if ev.any() else float("nan"),
    }
    return pack["y"], w, ev, meta


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    frame = cohort.frame
    feats = list(cohort.feature_cols)
    splits = patient_level_split(frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", list(RATIOS))))

    raw = _load_raw()
    pack_all = binary_at_horizon(raw["time"].to_numpy(), raw["event"].to_numpy(), HORIZON)
    cens_pids = raw.loc[~pack_all["evaluable"], "patient_id"].astype(str).to_numpy()
    assert len(cens_pids) == 195, len(cens_pids)
    cens_assign = _assign_censored(cens_pids, seed=SEED, ratios=RATIOS)

    # Locked models on evaluable splits
    lr_npi, Xn, yn = _npi_raw_fit(frame, splits)
    pred_iso = _apply_iso(lr_npi, Xn, yn, splits["cal"])
    pred_platt = _apply_platt(lr_npi, Xn, yn, splits["cal"])
    X_tr = frame.loc[splits["train"], feats].to_numpy()
    y_tr = frame.loc[splits["train"], "y"].to_numpy()
    X_cal = frame.loc[splits["cal"], feats].to_numpy()
    y_cal = frame.loc[splits["cal"], "y"].to_numpy()
    bundle_pl = calibrate_predictions(fit_baselines(X_tr, y_tr, seed=7), X_cal, y_cal, method="sigmoid")

    # --- Complete-case absolute NB (locked) ---
    nb_cc = []
    for split_name, idx in (("test", splits["test"]), ("cert", splits["cert"])):
        y = frame.loc[idx, "y"].to_numpy(dtype=float)
        prev = float(y.mean())
        p_npi = pred_platt(idx)
        p_gbm = predict_proba_bundle(bundle_pl, frame.loc[idx, feats].to_numpy(), calibrated=True)["gbm"]
        p_iso = pred_iso(idx)
        for pt in (0.10, 0.20, 0.30):
            nb_all = float(prev - (1 - prev) * (pt / (1 - pt)))
            for tag, pref in (("npi_platt", p_npi), ("npi_isotonic", p_iso)):
                nb_inc = _nb(y, pref, pt)
                nb_g = _nb(y, p_gbm, pt)
                nb_cc.append(
                    {
                        "split": split_name,
                        "pt": pt,
                        "incumbent": tag,
                        "prev": prev,
                        "NB_none": 0.0,
                        "NB_all": nb_all,
                        "NB_inc": nb_inc,
                        "NB_gbm_platt": nb_g,
                        "delta_gbm_vs_inc": nb_g - nb_inc,
                        "delta_inc_vs_all": nb_inc - nb_all,
                    }
                )

    # --- IPCW NB on expanded test/cert ---
    pid_by_split = {
        "train": frame.loc[splits["train"], "patient_id"].astype(str).tolist(),
        "cal": frame.loc[splits["cal"], "patient_id"].astype(str).tolist(),
        "cert": frame.loc[splits["cert"], "patient_id"].astype(str).tolist(),
        "test": frame.loc[splits["test"], "patient_id"].astype(str).tolist(),
    }
    for k, extra in cens_assign.items():
        pid_by_split[k] = pid_by_split[k] + extra

    nb_ipcw = []
    ipcw_meta = {}
    for split_name in ("test", "cert"):
        pids = pid_by_split[split_name]
        exclude_G = set(pid_by_split["test"])  # always fit G off Test
        y_all, w_all, ev, meta = _weights_for_pids(raw, pids, exclude_G)
        ipcw_meta[split_name] = {
            **meta,
            "n_censored_grafted": len(cens_assign[split_name]),
            "n_locked_evaluable": int(len(splits[split_name])),
            "n_expanded": len(pids),
        }
        # Map evaluable locked rows to predictions (order = pids)
        frame_by_pid = frame.set_index("patient_id")
        # Build y,p,w only on evaluable subset (censored already w=0 / not in sums)
        eval_pids = [pid for pid, e in zip(pids, ev) if e]
        # All evaluable in expanded split should be locked cohort members
        y_ev = frame_by_pid.loc[eval_pids, "y"].to_numpy(dtype=float)
        idx_ev = frame.index[frame["patient_id"].isin(eval_pids)].to_numpy()
        # preserve eval_pids order
        idx_map = {pid: i for i, pid in enumerate(frame["patient_id"].astype(str))}
        idx_ev_ordered = np.array([idx_map[pid] for pid in eval_pids], dtype=int)
        p_npi = pred_platt(idx_ev_ordered)
        p_iso = pred_iso(idx_ev_ordered)
        p_gbm = predict_proba_bundle(
            bundle_pl, frame.loc[idx_ev_ordered, feats].to_numpy(), calibrated=True
        )["gbm"]
        w_ev = np.array([w_all[i] for i, e in enumerate(ev) if e], dtype=float)
        n_total = len(pids)
        # sanity: y from raw pack vs frame
        y_from_pack = np.array([y_all[i] for i, e in enumerate(ev) if e], dtype=float)
        if not np.allclose(y_ev, y_from_pack):
            raise RuntimeError("evaluable label mismatch between cohort.csv and raw pack")

        for pt in PTS:
            for tag, pref in (("npi_platt", p_npi), ("npi_isotonic", p_iso), ("gbm_platt", p_gbm)):
                row = _ipcw_nb(y_ev, pref, w_ev, pt, n_total=n_total)
                # treat-all same for all models
                nb_ipcw.append(
                    {
                        "split": split_name,
                        "pt": pt,
                        "model": tag,
                        "n_total": n_total,
                        "n_evaluable": int(ev.sum()),
                        "n_censored_pre": int((~ev).sum()),
                        **row,
                        "delta_vs_all": row["NB_model"] - row["NB_all"],
                    }
                )

    # Complete-case NB on locked test for same pts (unweighted) for side-by-side
    y_te = frame.loc[splits["test"], "y"].to_numpy(dtype=float)
    p_te_npi = pred_platt(splits["test"])
    p_te_gbm = predict_proba_bundle(bundle_pl, frame.loc[splits["test"], feats].to_numpy(), calibrated=True)["gbm"]
    cc_side = []
    for pt in PTS:
        prev = float(y_te.mean())
        nb_all = float(prev - (1 - prev) * (pt / max(1e-12, 1 - pt)))
        for tag, pref in (("npi_platt", p_te_npi), ("gbm_platt", p_te_gbm)):
            nb_m = _nb(y_te, pref, pt)
            cc_side.append(
                {
                    "split": "test",
                    "pt": pt,
                    "model": tag,
                    "NB_all": nb_all,
                    "NB_model": nb_m,
                    "delta_vs_all": nb_m - nb_all,
                    "prev": prev,
                }
            )

    payload = {
        "n_raw": int(len(raw)),
        "n_evaluable_locked": int(len(frame)),
        "n_censored_pre": 195,
        "cens_assign_counts": {k: len(v) for k, v in cens_assign.items()},
        "ipcw_meta": ipcw_meta,
        "nb_complete_case": nb_cc,
        "nb_ipcw": nb_ipcw,
        "nb_cc_side_by_side": cc_side,
        "note": (
            "Early-censored patients were excluded before the locked 2185-patient split. "
            "Here they are grafted into splits with seed=7; IPCW DCA uses denominator "
            "n_expanded and weights 1/G fit off Test (Vickers 2008)."
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2))

    # --- Write nb_prespec.tex (absolute NB; no floor at 0) ---
    nbl = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Net benefit at $p_t\in\{0.10,0.20,0.30\}$ with treat-all/none "
        r"(absolute NB; treat-all may be negative when prevalence $<p_t$). "
        r"Complete-case locked splits exclude 195 pre-horizon-censored patients "
        r"\emph{before} splitting, which elevates prevalence (test $30.6\%$; cert $26.9\%$). "
        r"IPCW decision curves after grafting those 195 patients back into splits "
        r"(seed~$7$) appear in the Supplement. At certificate $p_t{=}0.30$, "
        r"treat-all NB is negative because prevalence $<p_t$; treat-none is then "
        r"preferred as the default.}",
        r"\label{tab:nb_prespec}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Split & Incumbent & $p_t$ & NB$_\mathrm{none}$ & NB$_\mathrm{all}$ & "
        r"NB$_\mathrm{inc}$ & NB$_\mathrm{GBM}$ & $\Delta$ \\",
        r"\midrule",
    ]
    for r in nb_cc:
        if r["incumbent"] != "npi_platt":
            continue
        nbl.append(
            f"{r['split']} & NPI-Platt & {r['pt']:.2f} & {r['NB_none']:.3f} & {r['NB_all']:.3f} & "
            f"{r['NB_inc']:.3f} & {r['NB_gbm_platt']:.3f} & {r['delta_gbm_vs_inc']:.3f} \\\\"
        )
    for r in nb_cc:
        if r["incumbent"] == "npi_isotonic" and r["split"] == "test":
            nbl.append(
                f"{r['split']} & NPI-iso & {r['pt']:.2f} & {r['NB_none']:.3f} & {r['NB_all']:.3f} & "
                f"{r['NB_inc']:.3f} & {r['NB_gbm_platt']:.3f} & {r['delta_gbm_vs_inc']:.3f} \\\\"
            )
    nbl += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (PAPER / "nb_prespec.tex").write_text("\n".join(nbl))

    # --- IPCW table (test focus) ---
    def _pick(split, pt, model):
        for r in nb_ipcw:
            if r["split"] == split and abs(r["pt"] - pt) < 1e-9 and r["model"] == model:
                return r
        raise KeyError((split, pt, model))

    def _pick_cc(pt, model):
        for r in cc_side:
            if abs(r["pt"] - pt) < 1e-9 and r["model"] == model:
                return r
        raise KeyError((pt, model))

    meta_te = ipcw_meta["test"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{IPCW decision curve on METABRIC after restoring "
            rf"{payload['n_censored_pre']} pre-horizon-censored patients into splits "
            rf"(seed~$7$; grafted counts train/cal/cert/test $=$ "
            rf"{payload['cens_assign_counts']['train']}/"
            rf"{payload['cens_assign_counts']['cal']}/"
            rf"{payload['cens_assign_counts']['cert']}/"
            rf"{payload['cens_assign_counts']['test']}). "
            rf"Expanded test $n={meta_te['n_expanded']}$ "
            rf"({meta_te['n_evaluable']} evaluable $+$ {meta_te['n_censored_pre']} censored-pre). "
            r"Weights $w=1/\widehat G(\min(T,\tau))$ with $\widehat G$ fit on raw non-Test "
            r"patients; censored-pre contribute $w{=}0$ but enter the denominator "
            r"(Vickers et~al.\ 2008). Complete-case columns use the locked evaluable test only.}"
        ),
        r"\label{tab:nb_ipcw_dca}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"$p_t$ & NB$^{\mathrm{CC}}_{\mathrm{all}}$ & NB$^{\mathrm{CC}}_{\mathrm{NPI}}$ & "
        r"$\Delta^{\mathrm{CC}}$ & NB$^{\mathrm{IPCW}}_{\mathrm{all}}$ & "
        r"NB$^{\mathrm{IPCW}}_{\mathrm{NPI}}$ & $\Delta^{\mathrm{IPCW}}$ \\",
        r"\midrule",
    ]
    for pt in (0.10, 0.20, 0.30):
        cc = _pick_cc(pt, "npi_platt")
        ip = _pick("test", pt, "npi_platt")
        lines.append(
            f"{pt:.2f} & {cc['NB_all']:.3f} & {cc['NB_model']:.3f} & {cc['delta_vs_all']:.3f} & "
            f"{ip['NB_all']:.3f} & {ip['NB_model']:.3f} & {ip['delta_vs_all']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (PAPER / "nb_ipcw_dca.tex").write_text("\n".join(lines))

    # Extended IPCW grid
    ext = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Extended IPCW decision-curve grid on expanded METABRIC test "
        r"(Platt-NPI vs.\ Platt-GBM) after grafting pre-horizon-censored patients.}",
        r"\label{tab:nb_ipcw_ext}",
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"$p_t$ & NB$_\mathrm{all}$ & NB$_\mathrm{NPI}$ & NB$_\mathrm{GBM}$ & "
        r"$\Delta_{\mathrm{NPI-all}}$ \\",
        r"\midrule",
    ]
    for pt in PTS_TAB:
        a = _pick("test", pt, "npi_platt")
        g = _pick("test", pt, "gbm_platt")
        ext.append(
            f"{pt:.2f} & {a['NB_all']:.3f} & {a['NB_model']:.3f} & {g['NB_model']:.3f} & "
            f"{a['delta_vs_all']:.3f} \\\\"
        )
    ext += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "nb_ipcw_ext.tex").write_text("\n".join(ext))

    # Replace old note
    note = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Censoring and decision curves. The locked complete-case cohort "
        r"($N{=}2185$) drops 195 patients censored before 60~months \emph{before} "
        r"splitting; elevated prevalence is a consequence of that exclusion, not "
        r"evidence that Test has no censoring. Table~\ref{tab:nb_ipcw_dca} restores "
        r"those patients into splits (seed~$7$) and reports IPCW net benefit.}",
        r"\label{tab:nb_ipcw_note}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Quantity & Value \\",
        r"\midrule",
        rf"Raw with RFS time/event & {payload['n_raw']} \\",
        rf"Evaluable (locked) & {payload['n_evaluable_locked']} \\",
        rf"Censored before horizon & {payload['n_censored_pre']} \\",
        rf"Grafted into Test & {payload['cens_assign_counts']['test']} \\",
        rf"Expanded Test $n$ & {meta_te['n_expanded']} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (PAPER / "nb_ipcw_note.tex").write_text("\n".join(note))

    # Coarse complete-case grid for Supplement Table (figure uses fine PTS)
    cc_ext = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Extended decision-curve grid on METABRIC test (complete-case) for "
        r"Platt-NPI vs.\ Platt-GBM, with treat-all/none. Figure curves use a $0.01$ grid.}",
        r"\label{tab:nb_curve_ext}",
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"$p_t$ & NB$_\mathrm{none}$ & NB$_\mathrm{all}$ & NB$_\mathrm{NPI}$ & NB$_\mathrm{GBM}$ \\",
        r"\midrule",
    ]
    for pt in PTS_TAB:
        a = _pick_cc(pt, "npi_platt")
        g = _pick_cc(pt, "gbm_platt")
        cc_ext.append(
            f"{pt:.2f} & 0.000 & {a['NB_all']:.3f} & {a['NB_model']:.3f} & {g['NB_model']:.3f} \\\\"
        )
    cc_ext += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "nb_curve_ext.tex").write_text("\n".join(cc_ext))

    # Highlight key deltas for prose
    key = {
        "cc_pt10_delta": _pick_cc(0.10, "npi_platt")["delta_vs_all"],
        "ipcw_pt10_delta": _pick("test", 0.10, "npi_platt")["delta_vs_all"],
        "cc_pt20_delta": _pick_cc(0.20, "npi_platt")["delta_vs_all"],
        "ipcw_pt20_delta": _pick("test", 0.20, "npi_platt")["delta_vs_all"],
        "cert_pt30_cc": [r for r in nb_cc if r["split"] == "cert" and r["pt"] == 0.3 and r["incumbent"] == "npi_platt"][0],
    }
    print(json.dumps({"key": key, "cens_assign": payload["cens_assign_counts"], "meta": ipcw_meta}, indent=2))
    print("Wrote", OUT / "summary.json", PAPER / "nb_prespec.tex", PAPER / "nb_ipcw_dca.tex")


if __name__ == "__main__":
    main()
