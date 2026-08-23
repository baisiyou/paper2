#!/usr/bin/env python3
"""Finite-sample Cert-layer action recovery on matched phase simulator.

Reports (i) population-regime recovery ($\varepsilon_{\mathrm{vis}}$ labels) and
(ii) operational-action recovery ($\gamma$-aligned population margins), with
per-class recall / precision and balanced accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_hard_soft_phase import phase_grid, simulate_patient_losses  # noqa: E402
from srr.certify import certify_from_differences  # noqa: E402


PRIMARY_GAMMA = 0.01
CLASSES = ("ROUTE", "COMBINE", "REFUSE")


def _boot_u(d: np.ndarray, *, n_boot: int, seed: int) -> float:
    res = certify_from_differences(
        np.asarray(d, dtype=float),
        patient_ids=np.arange(len(d)),
        alpha=0.05,
        n_boot=n_boot,
        seed=seed,
        method="bootstrap",
        margin_gamma=PRIMARY_GAMMA,
    )
    return float(res.U)


def _infer_action(u_hard: float, u_soft: float, gamma: float = PRIMARY_GAMMA) -> str:
    if u_hard < -gamma:
        return "ROUTE"
    if u_soft < -gamma:
        return "COMBINE"
    return "REFUSE"


def _population_truth(region: str) -> str:
    return "REFUSE" if region == "KEEP" else region


def _operational_truth(pop: dict, gamma: float = PRIMARY_GAMMA) -> str:
    if float(pop["delta_hard"]) > gamma:
        return "ROUTE"
    if float(pop["delta_soft"]) > gamma:
        return "COMBINE"
    return "REFUSE"


def _confusion(rows: list[dict], truth_key: str) -> dict[str, dict[str, int]]:
    conf: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        conf[r[truth_key]][r["pred_action"]] += 1
    return {k: dict(v) for k, v in conf.items()}


def _class_metrics(conf: dict[str, dict[str, int]]) -> dict:
    recalls: dict[str, float] = {}
    precisions: dict[str, float] = {}
    supports: dict[str, int] = {}
    for label in CLASSES:
        row = conf.get(label, {})
        support = int(sum(row.values()))
        supports[label] = support
        tp = int(row.get(label, 0))
        recalls[label] = float(tp / support) if support else float("nan")
        pred_total = int(sum(conf.get(t, {}).get(label, 0) for t in CLASSES))
        precisions[label] = float(tp / pred_total) if pred_total else float("nan")
    valid_recalls = [v for v in recalls.values() if v == v]
    balanced = float(np.mean(valid_recalls)) if valid_recalls else float("nan")
    total = int(sum(supports.values()))
    correct = int(sum(conf.get(c, {}).get(c, 0) for c in CLASSES))
    return {
        "accuracy": float(correct / total) if total else float("nan"),
        "balanced_accuracy": balanced,
        "recall": recalls,
        "precision": precisions,
        "support": supports,
        "confusion": conf,
    }


def run_cell(
    info: float,
    comp: float,
    *,
    n_patients: int,
    n_cert: int,
    n_boot: int,
    seed: int,
) -> dict:
    pack = simulate_patient_losses(
        n_patients, info=info, complementarity=comp, seed=seed
    )
    rng = np.random.default_rng(seed + 17)
    idx = rng.permutation(n_patients)
    cert_idx = idx[:n_cert]
    d_hard = pack["ce_hard"][cert_idx] - pack["ce_ref"][cert_idx]
    d_soft = pack["ce_soft"][cert_idx] - pack["ce_ref"][cert_idx]
    u_hard = _boot_u(d_hard, n_boot=n_boot, seed=seed + 1)
    u_soft = _boot_u(d_soft, n_boot=n_boot, seed=seed + 2)
    pred = _infer_action(u_hard, u_soft)
    pop_truth = _population_truth(pack["region"])
    op_truth = _operational_truth(pack)
    return {
        "info": info,
        "complementarity": comp,
        "true_region": pack["region"],
        "true_pop_action": pop_truth,
        "true_op_action": op_truth,
        "pred_action": pred,
        "correct_pop": pred == pop_truth,
        "correct_op": pred == op_truth,
        "refused": pred == "REFUSE",
        "u_hard": u_hard,
        "u_soft": u_soft,
        "delta_hard": float(pack["delta_hard"]),
        "delta_soft": float(pack["delta_soft"]),
        "n_cert": n_cert,
        "seed": seed,
    }


def _summarize(rows: list[dict], truth_key: str, correct_key: str) -> dict:
    conf = _confusion(rows, truth_key)
    metrics = _class_metrics(conf)
    metrics["refuse_rate"] = float(np.mean([r["refused"] for r in rows]))
    metrics["correct_key"] = correct_key
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-patients", type=int, default=4000)
    ap.add_argument("--n-cert", nargs="+", type=int, default=[40, 100, 327])
    ap.add_argument("--n-repeats", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--grid-seed", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "action_recovery")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper_tab = ROOT / "paper" / "tables"
    paper_fig = ROOT / "paper" / "figures"

    grid = phase_grid(args.n_patients, args.grid_seed)
    infos = sorted({r["info"] for r in grid})
    comps = sorted({r["complementarity"] for r in grid})
    pick_info = infos[::2] if len(infos) > 5 else infos
    pick_comp = comps[::2] if len(comps) > 5 else comps
    cells = [
        r
        for r in grid
        if r["info"] in pick_info and r["complementarity"] in pick_comp
    ]

    summary_by_n: dict[int, dict] = {}
    all_rows = []
    for n_cert in args.n_cert:
        rows = []
        for cell in cells:
            for rep in range(args.n_repeats):
                row = run_cell(
                    cell["info"],
                    cell["complementarity"],
                    n_patients=args.n_patients,
                    n_cert=n_cert,
                    n_boot=args.n_boot,
                    seed=args.grid_seed + rep * 131 + int(cell["info"] * 1000),
                )
                row["n_cert"] = n_cert
                rows.append(row)
        all_rows.extend(rows)
        summary_by_n[n_cert] = {
            "n_cert": n_cert,
            "population": _summarize(rows, "true_pop_action", "correct_pop"),
            "operational": _summarize(rows, "true_op_action", "correct_op"),
        }

    (args.out_dir / "summary.json").write_text(
        json.dumps({"by_n_cert": summary_by_n, "n_rows": len(all_rows)}, indent=2)
    )
    (args.out_dir / "rows.json").write_text(json.dumps(all_rows, indent=2))

    n_main = max(args.n_cert)
    sub = [r for r in all_rows if r["n_cert"] == n_main]
    mat_acc = np.full((len(pick_comp), len(pick_info)), np.nan)
    for i, info in enumerate(pick_info):
        for j, comp in enumerate(pick_comp):
            cell_rows = [
                r
                for r in sub
                if abs(r["info"] - info) < 1e-9 and abs(r["complementarity"] - comp) < 1e-9
            ]
            if cell_rows:
                mat_acc[j, i] = float(np.mean([r["correct_op"] for r in cell_rows]))

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    im = ax.imshow(
        mat_acc,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        extent=[pick_info[0], pick_info[-1], pick_comp[0], pick_comp[-1]],
    )
    fig.colorbar(im, ax=ax, label="P(correct operational action)")
    ax.set_xlabel(r"$\rho_{\mathrm{info}}$")
    ax.set_ylabel(r"$\rho_{\mathrm{comp}}$")
    ax.set_title(f"Operational action recovery ($n_{{\\mathrm{{Cert}}}}{n_main}$)")
    fig.tight_layout()
    fig.savefig(paper_fig / "action_recovery.png", dpi=160)
    plt.close(fig)

    def fmt_r(x: float) -> str:
        return "---" if x != x else f"{x:.2f}"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Cert-layer action recovery on the matched phase simulator "
        r"(oracle hard/soft candidate losses on Cert; Fig.~\ref{fig:action_recovery}). "
        r"\textbf{Pop.}: ground truth from $\varepsilon_{\mathrm{vis}}{=}0.005$ regime labels "
        r"(KEEP$\to$REFUSE). \textbf{Op.}: ground truth from population margins "
        r"$\Delta_{\mathrm{hard}}{>}\gamma\Rightarrow$ROUTE, else "
        r"$\Delta_{\mathrm{soft}}{>}\gamma\Rightarrow$COMBINE, else REFUSE "
        r"($\gamma{=}0.01$). Predicted action uses $U_{\mathrm{Boot}}$ gates on Cert. "
        r"Upper bound on implemented-\SRR\ identification.}",
        r"\label{tab:action_recovery}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"$n_{\mathrm{Cert}}$ & Task & Acc. & Bal.\ acc. & $R_{\mathrm{R}}$ & $R_{\mathrm{C}}$ & $R_{\mathrm{Ref}}$ & Refuse \\",
        r"\midrule",
    ]
    for n_cert in sorted(args.n_cert):
        s = summary_by_n[n_cert]
        for tag, key in (("Pop.", "population"), ("Op.", "operational")):
            m = s[key]
            rec = m["recall"]
            lines.append(
                f"{n_cert if tag == 'Pop.' else ''} & {tag} & "
                f"{m['accuracy']:.3f} & {m['balanced_accuracy']:.3f} & "
                f"{fmt_r(rec['ROUTE'])} & {fmt_r(rec['COMBINE'])} & {fmt_r(rec['REFUSE'])} & "
                f"{m['refuse_rate']:.3f} \\\\"
            )
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    tex = "\n".join(lines)
    (args.out_dir / "action_recovery.tex").write_text(tex)
    (paper_tab / "action_recovery.tex").write_text(tex)
    print(json.dumps(summary_by_n, indent=2))
    print("Wrote", paper_tab / "action_recovery.tex", paper_fig / "action_recovery.png")


if __name__ == "__main__":
    main()
