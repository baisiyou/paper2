#!/usr/bin/env python3
"""Merge redundant appendix simulation tables into compact multi-panel tables."""

from __future__ import annotations

from pathlib import Path

PAPER = Path(__file__).resolve().parent / "tables"


def _extract_tabular(tex: str) -> str:
    i = tex.find(r"\begin{tabular}")
    j = tex.find(r"\end{tabular}")
    if i < 0 or j < 0:
        raise ValueError("tabular block not found")
    return tex[i : j + len(r"\end{tabular}")]


def _write(name: str, body: str) -> None:
    (PAPER / name).write_text(body)


def boot_calibration() -> None:
    t1 = _extract_tabular((PAPER / "boot_n_typeI.tex").read_text())
    t2 = _extract_tabular((PAPER / "boot_n_power.tex").read_text())
    body = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{CRR-Boot calibration vs.\ Cert size and null family "
            r"(Appendix~\ref{app:boot_families}; $400$ seeds, $\alpha{=}0.05$, "
            r"$\sigma{=}0.05$, $\varepsilon{=}10^{-6}$, $n_{\mathrm{boot}}{=}400$). "
            r"\textbf{(a)} Type~I at $\mu{=}{-}\gamma$, $\gamma{=}0$. "
            r"\textbf{(b)} Power at $\mu{=}{-}0.01$, $\gamma{=}0$. "
            r"Clinical Cert sizes (${\sim}30$--$327$) sit left of the large-$n$ regime.}",
            r"\label{tab:boot_calibration}",
            r"\textbf{(a) Type~I.}\par\smallskip",
            t1,
            r"\par\medskip",
            r"\textbf{(b) Power.}\par\smallskip",
            t2,
            r"\end{table}",
            "",
        ]
    )
    _write("boot_calibration.tex", body)


def boot_variants_calibration() -> None:
    t1 = _extract_tabular((PAPER / "boot_variants_typeI.tex").read_text())
    t2 = _extract_tabular((PAPER / "boot_variants_power.tex").read_text())
    body = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Bootstrap UCB variant comparison (200 seeds, $\alpha{=}0.05$, "
            r"$\gamma{=}0$; laws in Appendix~\ref{app:boot_families}). "
            r"\textbf{(a)} Skewed-null Type~I at $\mu{=}0$. "
            r"\textbf{(b)} Gaussian power at $\mu{=}{-}0.01$, $n{=}300$. "
            r"Percentile is the implemented CRR-Boot gate.}",
            r"\label{tab:boot_variants_calibration}",
            r"\textbf{(a) Type~I (skewed null).}\par\smallskip",
            t1,
            r"\par\medskip",
            r"\textbf{(b) Power ($n{=}300$).}\par\smallskip",
            t2,
            r"\end{table}",
            "",
        ]
    )
    _write("boot_variants_calibration.tex", body)


def gamma_calibration() -> None:
    t1 = _extract_tabular((PAPER / "gamma_typeI.tex").read_text())
    t2 = _extract_tabular((PAPER / "gamma_power.tex").read_text())
    t3 = _extract_tabular((PAPER / "gamma_boundary_tail.tex").read_text())
    body = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{CRR-Boot margin-rule calibration ($500$ seeds, $\alpha{=}0.05$). "
            r"\textbf{(a)} Boundary Type~I at $\mu{=}{-}\gamma$ (gaussian). "
            r"\textbf{(b)} Power at fixed $\mu{=}{-}0.02$ while varying $\gamma$. "
            r"\textbf{(c)} Boundary Type~I under skewed/heavy-tail nulls at clinical $n$.}",
            r"\label{tab:gamma_calibration}",
            r"\textbf{(a) Boundary Type~I (gaussian).}\par\smallskip",
            t1,
            r"\par\medskip",
            r"\textbf{(b) Power vs.\ margin.}\par\smallskip",
            t2,
            r"\par\medskip",
            r"\textbf{(c) Boundary Type~I (tail nulls).}\par\smallskip",
            t3,
            r"\end{table}",
            "",
        ]
    )
    _write("gamma_calibration.tex", body)


def brier_cert_combined() -> None:
    t1 = _extract_tabular((PAPER / "brier_cert_clinical.tex").read_text())
    t2 = _extract_tabular((PAPER / "brier_cert_power.tex").read_text())
    body = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Formal/Boot under clipped NLL ($B{\approx}13.8$) vs.\ Brier ($B{=}1$). "
            r"\textbf{(a)} Canonical clinical Cert (Table~\ref{tab:run_manifest}). "
            r"\textbf{(b)} Synthetic grid at $n{=}300$ (400 seeds).}",
            r"\label{tab:brier_cert}",
            r"\textbf{(a) Clinical.}\par\smallskip",
            t1,
            r"\par\medskip",
            r"\textbf{(b) Simulation.}\par\smallskip",
            t2,
            r"\end{table}",
            "",
        ]
    )
    _write("brier_cert.tex", body)


def main() -> None:
    boot_calibration()
    boot_variants_calibration()
    gamma_calibration()
    brier_cert_combined()
    print("Merged appendix tables ->", PAPER)


if __name__ == "__main__":
    main()
