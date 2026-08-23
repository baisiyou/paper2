#!/usr/bin/env python3
"""Matched hard/soft oracle phase diagram (synthetic, Bayes CE).

Constructs controlled experts p_m and router feature Z with known p*(Y|X),
then computes population ceilings under a finite partition of Z:

  L_hard*  = E[ min_m CE(p*, p_m) | cell(Z) ]   (cell-wise hard argmin)
  L_soft*  = E[ min_w CE(p*, sum w_m p_m) | cell(Z) ]
  L_O3     = E[ min_m CE(p*, p_m) ]                (X-level; same as cell-free hard)
  L_ref    = E[ CE(p*, p_ref) ]

Reports Δ_hard, Δ_comb, Δ_soft, Δ_irrec and a ROUTE / COMBINE / KEEP map.

This identifies Δ_comb under matched oracles — unlike stacking vs CRR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize


def expected_nll(p_true: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    pt = np.clip(p_true, 1e-6, 1.0 - 1e-6)
    return -(pt * np.log(p) + (1.0 - pt) * np.log(1.0 - p))


def _simplex_from_free(w_free: np.ndarray, k: int) -> np.ndarray:
    w = np.zeros(k)
    w[:-1] = w_free
    w[-1] = 1.0 - float(np.sum(w_free))
    w = np.clip(w, 0.0, 1.0)
    s = w.sum()
    return w / s if s > 0 else np.full(k, 1.0 / k)


def soft_weights(P: np.ndarray, p_true: np.ndarray) -> np.ndarray:
    """argmin_{w in simplex} mean CE(p*, P @ w).

    For K=2 the map a |-> mean CE(p*, a p_0+(1-a)p_1) is convex on [0,1]
    under binary NLL, so we use Brent bounded 1-D optimization with
    ``xatol=1e-8``, then compare endpoints.
    """
    from scipy.optimize import minimize_scalar

    _, k = P.shape
    if k == 1:
        return np.array([1.0])
    if k == 2:

        def obj(a: float) -> float:
            mix = np.clip(a * P[:, 0] + (1.0 - a) * P[:, 1], 1e-6, 1 - 1e-6)
            return float(expected_nll(p_true, mix).mean())

        res = minimize_scalar(
            obj, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-8}
        )
        a = float(res.x) if res.success else 0.5
        best_a = min([0.0, a, 1.0], key=obj)
        return np.array([best_a, 1.0 - best_a])

    def obj(w_free: np.ndarray) -> float:
        w = _simplex_from_free(w_free, k)
        mix = np.clip(P @ w, 1e-6, 1 - 1e-6)
        return float(expected_nll(p_true, mix).mean())

    starts = [np.eye(k)[i, :-1] for i in range(k)]
    starts.append(np.full(k - 1, 1.0 / k))
    rng = np.random.default_rng(0)
    for _ in range(6):
        u = rng.dirichlet(np.ones(k))
        starts.append(u[:-1])

    best_val = np.inf
    best_w = np.full(k, 1.0 / k)
    bounds = [(0.0, 1.0)] * (k - 1)
    cons = {"type": "ineq", "fun": lambda x: 1.0 - np.sum(x)}
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)
        if x0.sum() > 1.0:
            x0 = x0 / x0.sum() * 0.999
        res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons)
        if res.success:
            w = _simplex_from_free(res.x, k)
            mix = np.clip(P @ w, 1e-6, 1 - 1e-6)
            val = float(expected_nll(p_true, mix).mean())
            if val < best_val:
                best_val = val
                best_w = w
    for i in range(k):
        w = np.eye(k)[i]
        mix = np.clip(P @ w, 1e-6, 1 - 1e-6)
        val = float(expected_nll(p_true, mix).mean())
        if val < best_val:
            best_val = val
            best_w = w
    return best_w


def simulate_regime(
    n: int,
    *,
    info: float,
    complementarity: float,
    seed: int,
    n_cells: int = 8,
    region_eps: float = 0.005,
) -> dict:
    """Controlled two-expert simulator with independent axes (App. phase).

    Latent router feature z~U(0,1), cell C=floor(J z),
    logit=α+β(z-1/2)+ε, p*=σ(logit).

    Complementarity ρ_comp∈[0,1] sets opposing logit residuals
    e_A=(0.15+1.1 ρ_comp)(1/2-z)+ν_A and symmetrically e_B,
    yielding base experts p_A^base=σ(logit+e_A), p_B^base=σ(logit+e_B).

    Informativeness ρ_info∈[0,1] mixes in Z-specialists:
    p_A^spec≈p* on {z<1/2} and is degraded on {z≥1/2} (symmetrically for B),
    then p_m=(1-ρ_info)p_m^base + ρ_info p_m^spec.
    Thus ρ_info=0 removes specialist information; increasing ρ_comp never
    nullifies the specialist channel.

    Reference = globally best fixed expert. Hard/soft ceilings use the same
    finite partition of z (Bayes CE).
    """
    rng = np.random.default_rng(seed)
    z_cont = rng.uniform(0.0, 1.0, size=n)
    cell = np.minimum((z_cont * n_cells).astype(int), n_cells - 1)
    logit = -0.2 + 1.4 * (z_cont - 0.5) + rng.normal(0.0, 0.25, size=n)
    p_star = expit(logit)

    err_scale = 0.15 + 1.1 * complementarity
    err_a = err_scale * (0.5 - z_cont) + rng.normal(0.0, 0.15, size=n)
    err_b = err_scale * (z_cont - 0.5) + rng.normal(0.0, 0.15, size=n)
    p_a_base = expit(logit + err_a)
    p_b_base = expit(logit + err_b)

    # Specialists: near-p* on home half, degraded on away half
    home_a = z_cont < 0.5
    home_b = ~home_a
    p_a_spec = np.where(
        home_a,
        expit(logit + rng.normal(0.0, 0.08, size=n)),
        expit(logit + err_a + rng.normal(0.0, 0.85, size=n)),
    )
    p_b_spec = np.where(
        home_b,
        expit(logit + rng.normal(0.0, 0.08, size=n)),
        expit(logit + err_b + rng.normal(0.0, 0.85, size=n)),
    )
    p_a = np.clip((1.0 - info) * p_a_base + info * p_a_spec, 1e-4, 1 - 1e-4)
    p_b = np.clip((1.0 - info) * p_b_base + info * p_b_spec, 1e-4, 1 - 1e-4)

    P = np.column_stack([p_a, p_b])
    names = ["a", "b"]
    ce_mat = np.column_stack([expected_nll(p_star, P[:, i]) for i in range(P.shape[1])])

    mean_ce_global = ce_mat.mean(axis=0)
    ref_idx = int(mean_ce_global.argmin())
    p_ref = P[:, ref_idx]

    p_max = P.max(axis=1)
    p_min = P.min(axis=1)
    l_o3 = float(
        (
            p_star * (-np.log(np.clip(p_max, 1e-6, 1 - 1e-6)))
            + (1.0 - p_star) * (-np.log(np.clip(1.0 - p_min, 1e-6, 1 - 1e-6)))
        ).mean()
    )
    l_ref = float(expected_nll(p_star, p_ref).mean())

    hard_ce = np.zeros(n)
    soft_ce = np.zeros(n)
    for c in range(n_cells):
        idx = np.where(cell == c)[0]
        if len(idx) == 0:
            continue
        mean_ce = ce_mat[idx].mean(axis=0)
        m_star = int(mean_ce.argmin())
        hard_ce[idx] = ce_mat[idx, m_star]
        w_star = soft_weights(P[idx], p_star[idx])
        mix = np.clip(w_star[0] * P[idx, 0] + w_star[1] * P[idx, 1], 1e-6, 1 - 1e-6)
        soft_ce[idx] = expected_nll(p_star[idx], mix)

    l_hard = float(hard_ce.mean())
    l_soft = float(soft_ce.mean())
    l_soft = min(l_soft, l_hard + 1e-12)
    d_hard = max(0.0, l_ref - l_hard)
    d_comb = max(0.0, l_hard - l_soft)
    d_soft = max(0.0, l_ref - l_soft)
    d_irrec = max(0.0, l_soft - l_o3)
    d_hind = max(0.0, l_ref - l_o3)

    if d_hard > region_eps:
        region = "ROUTE"
    elif d_comb > region_eps:
        region = "COMBINE"
    else:
        region = "KEEP"

    return {
        "info": info,
        "complementarity": complementarity,
        "n": n,
        "L_ref": l_ref,
        "L_hard": l_hard,
        "L_soft": l_soft,
        "L_O3": l_o3,
        "delta_hard": d_hard,
        "delta_comb": d_comb,
        "delta_soft": d_soft,
        "delta_irrec": d_irrec,
        "delta_hind": d_hind,
        "region": region,
        "region_eps": region_eps,
        "experts": names,
        "ref_idx": ref_idx,
    }


def simulate_patient_losses(
    n: int,
    *,
    info: float,
    complementarity: float,
    seed: int,
    n_cells: int = 8,
) -> dict:
    """Per-patient CE losses for ref / finite-partition hard / soft mixture."""
    rng = np.random.default_rng(seed)
    z_cont = rng.uniform(0.0, 1.0, size=n)
    cell = np.minimum((z_cont * n_cells).astype(int), n_cells - 1)
    logit = -0.2 + 1.4 * (z_cont - 0.5) + rng.normal(0.0, 0.25, size=n)
    p_star = expit(logit)

    err_scale = 0.15 + 1.1 * complementarity
    err_a = err_scale * (0.5 - z_cont) + rng.normal(0.0, 0.15, size=n)
    err_b = err_scale * (z_cont - 0.5) + rng.normal(0.0, 0.15, size=n)
    p_a_base = expit(logit + err_a)
    p_b_base = expit(logit + err_b)

    home_a = z_cont < 0.5
    home_b = ~home_a
    p_a_spec = np.where(
        home_a,
        expit(logit + rng.normal(0.0, 0.08, size=n)),
        expit(logit + err_a + rng.normal(0.0, 0.85, size=n)),
    )
    p_b_spec = np.where(
        home_b,
        expit(logit + rng.normal(0.0, 0.08, size=n)),
        expit(logit + err_b + rng.normal(0.0, 0.85, size=n)),
    )
    p_a = np.clip((1.0 - info) * p_a_base + info * p_a_spec, 1e-4, 1 - 1e-4)
    p_b = np.clip((1.0 - info) * p_b_base + info * p_b_spec, 1e-4, 1 - 1e-4)

    P = np.column_stack([p_a, p_b])
    ce_mat = np.column_stack([expected_nll(p_star, P[:, i]) for i in range(P.shape[1])])
    ref_idx = int(ce_mat.mean(axis=0).argmin())
    ce_ref = ce_mat[:, ref_idx]

    ce_hard = np.zeros(n)
    ce_soft = np.zeros(n)
    for c in range(n_cells):
        idx = np.where(cell == c)[0]
        if len(idx) == 0:
            continue
        mean_ce = ce_mat[idx].mean(axis=0)
        m_star = int(mean_ce.argmin())
        ce_hard[idx] = ce_mat[idx, m_star]
        w_star = soft_weights(P[idx], p_star[idx])
        mix = np.clip(w_star[0] * P[idx, 0] + w_star[1] * P[idx, 1], 1e-6, 1 - 1e-6)
        ce_soft[idx] = expected_nll(p_star[idx], mix)

    pop = simulate_regime(
        n,
        info=info,
        complementarity=complementarity,
        seed=seed,
        n_cells=n_cells,
        region_eps=0.005,
    )
    return {
        **pop,
        "ce_ref": ce_ref,
        "ce_hard": ce_hard,
        "ce_soft": ce_soft,
        "z": z_cont,
        "cell": cell,
    }



def phase_grid(n: int, seed: int, region_eps: float = 0.005) -> list[dict]:
    infos = np.linspace(0.0, 1.0, 9)
    comps = np.linspace(0.0, 1.0, 9)
    rows = []
    # Fixed seed across grid so axes isolate info/comp (not sampling noise).
    for info in infos:
        for comp in comps:
            rows.append(
                simulate_regime(
                    n,
                    info=float(info),
                    complementarity=float(comp),
                    seed=seed,
                    region_eps=region_eps,
                )
            )
    return rows


def relabel_regions(rows: list[dict], region_eps: float) -> list[dict]:
    out = []
    for r in rows:
        rr = dict(r)
        if rr["delta_hard"] > region_eps:
            rr["region"] = "ROUTE"
        elif rr["delta_comb"] > region_eps:
            rr["region"] = "COMBINE"
        else:
            rr["region"] = "KEEP"
        rr["region_eps"] = region_eps
        out.append(rr)
    return out


def write_thresh_figure(base_rows: list[dict], path: Path) -> dict:
    """Region-count sensitivity over visual cutoffs {0.0025, 0.005, 0.01}."""
    eps_list = [0.0025, 0.005, 0.01]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), constrained_layout=True)
    code = {"KEEP": 0, "COMBINE": 1, "ROUTE": 2}
    cmap = plt.colormaps["viridis"].resampled(3)
    infos = sorted({r["info"] for r in base_rows})
    comps = sorted({r["complementarity"] for r in base_rows})
    counts = {}
    for ax, eps in zip(axes, eps_list):
        rows = relabel_regions(base_rows, eps)
        counts[str(eps)] = {
            k: sum(1 for r in rows if r["region"] == k) for k in ("ROUTE", "COMBINE", "KEEP")
        }
        mat = np.full((len(comps), len(infos)), np.nan)
        for r in rows:
            i = infos.index(r["info"])
            j = comps.index(r["complementarity"])
            mat[j, i] = code[r["region"]]
        im = ax.imshow(
            mat,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=-0.5,
            vmax=2.5,
            extent=[infos[0], infos[-1], comps[0], comps[-1]],
        )
        c = counts[str(eps)]
        ax.set_title(rf"$\varepsilon_{{\mathrm{{vis}}}}={eps}$" + f"\nR{c['ROUTE']}/C{c['COMBINE']}/K{c['KEEP']}")
        ax.set_xlabel(r"$\rho_{\mathrm{info}}$")
        ax.set_ylabel(r"$\rho_{\mathrm{comp}}$")
    fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[0, 1, 2], shrink=0.85).ax.set_yticklabels(
        ["KEEP", "COMBINE", "ROUTE"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return counts


def write_figure(rows: list[dict], path: Path) -> None:
    infos = sorted({r["info"] for r in rows})
    comps = sorted({r["complementarity"] for r in rows})
    # encode region: 0 KEEP, 1 COMBINE, 2 ROUTE
    code = {"KEEP": 0, "COMBINE": 1, "ROUTE": 2}
    mat = np.full((len(comps), len(infos)), np.nan)
    for r in rows:
        i = infos.index(r["info"])
        j = comps.index(r["complementarity"])
        mat[j, i] = code[r["region"]]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)

    ax = axes[0]
    cmap = plt.colormaps["viridis"].resampled(3)
    im = ax.imshow(
        mat,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=-0.5,
        vmax=2.5,
        extent=[infos[0], infos[-1], comps[0], comps[-1]],
    )
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["KEEP", "COMBINE", "ROUTE"])
    ax.set_xlabel(r"Informativeness $\rho_{\mathrm{info}}$")
    ax.set_ylabel(r"Complementarity $\rho_{\mathrm{comp}}$")
    ax.set_title("Population regimes (visual cutoff)")

    ax = axes[1]
    # show Δ_comb heatmap
    mat_c = np.full((len(comps), len(infos)), np.nan)
    mat_h = np.full((len(comps), len(infos)), np.nan)
    for r in rows:
        i = infos.index(r["info"])
        j = comps.index(r["complementarity"])
        mat_c[j, i] = r["delta_comb"]
        mat_h[j, i] = r["delta_hard"]
    im2 = ax.imshow(
        mat_c,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[infos[0], infos[-1], comps[0], comps[-1]],
    )
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label=r"$\Delta_{\mathrm{comb}}$")
    # contour where Δ_hard exceeds 0.01
    xs = np.linspace(infos[0], infos[-1], len(infos))
    ys = np.linspace(comps[0], comps[-1], len(comps))
    XX, YY = np.meshgrid(xs, ys)
    ax.contour(
        XX,
        YY,
        mat_h,
        levels=[0.01],
        colors="cyan",
        linewidths=1.4,
    )
    ax.set_xlabel(r"Informativeness $\rho_{\mathrm{info}}$")
    ax.set_ylabel(r"Complementarity $\rho_{\mathrm{comp}}$")
    ax.set_title(r"$\Delta_{\mathrm{comb}}$ (cyan: $\Delta_{\mathrm{hard}}{=}0.01$)")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_table(highlights: list[dict], path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Matched hard/soft oracle audit on a controlled synthetic "
        r"simulator with known $p^\star(Y\mid X)$ (Bayes CE; finite partition of $Z$; "
        r"generative model in Appendix~\ref{app:phase}). "
        r"Unlike stacking vs.\ CRR, these ceilings identify "
        r"$\Delta_{\mathrm{hard}}$, $\Delta_{\mathrm{comb}}$, and "
        r"$\Delta_{\mathrm{irrec}}{=}L_{\mathrm{soft}}^\star-L_{\mathrm{O3}}$. "
        r"ROUTE/COMBINE/KEEP are \emph{population-regime labels} under a visual "
        r"cutoff $\varepsilon_{\mathrm{vis}}{=}0.005$ (not a clinical $\gamma$; "
        r"sensitivity in Fig.~\ref{fig:hard_soft_thresh}).}",
        r"\label{tab:hard_soft_oracle}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"$\rho_{\mathrm{info}}$ & $\rho_{\mathrm{comp}}$ & "
        r"$\Delta_{\mathrm{hard}}$ & $\Delta_{\mathrm{comb}}$ & "
        r"$\Delta_{\mathrm{soft}}$ & $\Delta_{\mathrm{irrec}}$ & "
        r"$L_{\mathrm{ref}}$ & Regime \\",
        r"\midrule",
    ]
    for r in highlights:
        lines.append(
            f"{r['info']:.2f} & {r['complementarity']:.2f} & "
            f"{r['delta_hard']:.3f} & {r['delta_comb']:.3f} & "
            f"{r['delta_soft']:.3f} & {r['delta_irrec']:.3f} & "
            f"{r['L_ref']:.3f} & {r['region']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def pick_highlights(rows: list[dict]) -> list[dict]:
    """Pick representative cells for each region + extremes."""
    by_reg = {"ROUTE": [], "COMBINE": [], "KEEP": []}
    for r in rows:
        by_reg[r["region"]].append(r)

    def score_route(r):
        return r["delta_hard"]

    def score_combine(r):
        return r["delta_comb"] - 0.5 * abs(r["delta_hard"])

    def score_keep(r):
        return -(abs(r["delta_hard"]) + abs(r["delta_comb"]))

    picks = []
    if by_reg["ROUTE"]:
        picks.append(max(by_reg["ROUTE"], key=score_route))
        # also a borderline route
        picks.append(sorted(by_reg["ROUTE"], key=score_route)[len(by_reg["ROUTE"]) // 2])
    if by_reg["COMBINE"]:
        picks.append(max(by_reg["COMBINE"], key=score_combine))
        picks.append(sorted(by_reg["COMBINE"], key=score_combine)[len(by_reg["COMBINE"]) // 2])
    if by_reg["KEEP"]:
        picks.append(max(by_reg["KEEP"], key=score_keep))
    # corners
    for info, comp in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)]:
        cand = [r for r in rows if abs(r["info"] - info) < 1e-9 and abs(r["complementarity"] - comp) < 1e-9]
        if cand and cand[0] not in picks:
            picks.append(cand[0])
    # dedupe preserving order
    out = []
    seen = set()
    for r in picks:
        key = (round(r["info"], 3), round(r["complementarity"], 3))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out[:8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default="outputs/hard_soft_phase")
    args = ap.parse_args()

    out = Path(args.out_dir)
    paper_tab = Path("paper/tables")
    paper_fig = Path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)

    print("Running hard/soft phase grid...")
    rows = phase_grid(args.n, args.seed)
    highlights = pick_highlights(rows)

    summary = {
        "n_per_cell": args.n,
        "grid": len(rows),
        "region_counts": {
            k: sum(1 for r in rows if r["region"] == k) for k in ("ROUTE", "COMBINE", "KEEP")
        },
        "highlights": highlights,
        "mean_delta_hard": float(np.mean([r["delta_hard"] for r in rows])),
        "mean_delta_comb": float(np.mean([r["delta_comb"] for r in rows])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "grid.json").write_text(json.dumps(rows, indent=2))

    write_table(highlights, out / "hard_soft_oracle.tex")
    write_table(highlights, paper_tab / "hard_soft_oracle.tex")
    write_figure(rows, out / "hard_soft_phase.png")
    write_figure(rows, paper_fig / "hard_soft_phase.png")
    thresh_counts = write_thresh_figure(rows, out / "hard_soft_thresh.png")
    write_thresh_figure(rows, paper_fig / "hard_soft_thresh.png")
    summary["thresh_counts"] = thresh_counts
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print("Region counts:", summary["region_counts"])
    print("Thresh sensitivity:", thresh_counts)
    for r in highlights:
        print(
            f"  info={r['info']:.2f} comp={r['complementarity']:.2f} "
            f"dH={r['delta_hard']:.3f} dC={r['delta_comb']:.3f} → {r['region']}"
        )
    print("Wrote", out / "summary.json", paper_tab / "hard_soft_oracle.tex")


if __name__ == "__main__":
    main()
