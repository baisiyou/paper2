"""Build canonical registry: single JSON source for all paper tables and prose."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import yaml

from .canonical_io import CONFIG_PATHS, SUMMARY_PATHS, cert_scalars, load_patient_level, load_summary

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "outputs" / "canonical" / "registry.json"


def _fmt(x: float | None, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "---"
    return f"{float(x):.{nd}f}"


def _load_cfg(cohort: str) -> dict:
    return yaml.safe_load(CONFIG_PATHS[cohort].read_text())


def _metric_nll(pl: dict, key: str) -> float | None:
    m = (pl.get("metrics") or {}).get(key) or {}
    v = m.get("nll")
    return float(v) if v is not None else None


def _boot_action(u_boot: float, gamma: float) -> str:
    if not math.isfinite(u_boot):
        return "ref"
    return "pass" if u_boot < -gamma else "refuse"


def _ispy_fold_passes(pl: dict, gamma: float = 0.01) -> tuple[int, int]:
    g = pl.get("certification_global") or {}
    n_fold = int(g.get("n_folds", 10))
    n_ok = int(
        g.get(
            "n_folds_boot_certified",
            sum(1 for x in (pl.get("certification_per_fold") or []) if x.get("boot_certified")),
        )
    )
    # Recompute at gamma if per-fold U available
    pf = pl.get("certification_per_fold") or []
    if pf and all("U" in x for x in pf):
        n_ok = sum(1 for x in pf if float(x["U"]) < -gamma)
    return n_ok, n_fold


def cohort_block(cohort: str) -> dict[str, Any]:
    pl = load_patient_level(cohort)
    cfg = _load_cfg(cohort)
    scal = cert_scalars(pl)
    gamma = float((cfg.get("certify") or {}).get("margin_gamma", 0.01))
    u_boot = float(scal["U_boot"])
    metrics = pl.get("metrics") or {}
    block: dict[str, Any] = {
        "cohort": cohort,
        "summary": str(SUMMARY_PATHS[cohort].relative_to(ROOT)),
        "config": str(CONFIG_PATHS[cohort].relative_to(ROOT)),
        "ref_name": pl.get("ref_name"),
        "ref_rule": pl.get("ref_rule"),
        "margin_gamma": gamma,
        "n_cert": scal["n_cert"],
        "mean_D": scal["mean_D"],
        "U_boot": u_boot,
        "U_formal": scal["U_formal"],
        "B_boot_primary": max(0.0, -u_boot - 0.01),
        "B_boot_config": max(0.0, -u_boot - gamma),
        "boot_pass_primary": _boot_action(u_boot, 0.01),
        "boot_pass_config": _boot_action(u_boot, gamma),
        "boot_pass_gamma0": _boot_action(u_boot, 0.0),
        "nll_ref": _metric_nll(pl, "ref"),
        "nll_crr": _metric_nll(pl, "crr"),
        "nll_srr": _metric_nll(pl, "srr"),
        "nll_stacking": _metric_nll(pl, "stacking"),
        "nll_moe": _metric_nll(pl, "moe_gate"),
        "nll_lr": _metric_nll(pl, "lr"),
        "nll_gbm": _metric_nll(pl, "gbm"),
        "nll_mlp": _metric_nll(pl, "mlp"),
        "nll_val_best": _metric_nll(pl, "val_best"),
        "nll_o3": _metric_nll(pl, "O3_hindsight"),
        "nll_ric": _metric_nll(pl, "O_RIC"),
        "nll_ric_star": _metric_nll(pl, "O_RIC_star"),
        "metrics": {
            k: v for k, v in metrics.items() if isinstance(v, dict) and "nll" in v
        },
    }
    opp = pl.get("opportunity") or pl.get("opportunity_decomposition") or pl.get("decomposition") or {}
    if opp:
        block["opportunity"] = opp
    if cohort == "I-SPY1":
        n_ok, n_fold = _ispy_fold_passes(pl, 0.01)
        n_ok0, _ = _ispy_fold_passes(pl, 0.0)
        block["ispy_folds_pass_primary"] = n_ok
        block["ispy_folds_pass_gamma0"] = n_ok0
        block["ispy_n_folds"] = n_fold
    return block


def auxiliary_block(summary_path: Path, *, label: str, ref_name: str | None = None) -> dict[str, Any]:
    pl = json.loads(summary_path.read_text())["patient_level"]
    scal = cert_scalars(pl)
    u_boot = float(scal["U_boot"])
    return {
        "label": label,
        "summary": str(summary_path.relative_to(ROOT)),
        "ref_name": ref_name or pl.get("ref_name"),
        "U_boot": u_boot,
        "pass_gamma001": bool(u_boot < -0.01),
        "nll_ref": _metric_nll(pl, "ref"),
        "nll_crr": _metric_nll(pl, "crr"),
        "nll_srr": _metric_nll(pl, "srr"),
    }


def _load_metabric_soft_repeats() -> dict[str, Any] | None:
    path = ROOT / "outputs" / "metabric_repeats" / "summary.json"
    if not path.exists():
        return None
    agg = json.loads(path.read_text()).get("aggregate") or {}
    if "P_soft_gate_pass" not in agg:
        return None
    return {
        "summary": str(path.relative_to(ROOT)),
        "P_soft_gate_pass": agg.get("P_soft_gate_pass"),
        "P_mix_improve_given_soft_pass": agg.get("P_mix_improve_given_soft_pass"),
        "P_mix_improve_given_soft_fail": agg.get("P_mix_improve_given_soft_fail"),
        "P_mix_margin_improve_given_soft_pass": agg.get("P_mix_margin_improve_given_soft_pass"),
        "P_mix_margin_improve_given_soft_fail": agg.get("P_mix_margin_improve_given_soft_fail"),
        "corr_soft_meanD_delta_mix": agg.get("corr_soft_meanD_delta_mix"),
        "n_soft_pass": agg.get("n_soft_pass"),
        "wilson_P_mix_improve_given_soft_pass": agg.get("wilson_P_mix_improve_given_soft_pass"),
    }


def _load_o3_k_sens() -> dict[str, Any] | None:
    path = ROOT / "outputs" / "o3_k_sens" / "summary.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    by_cohort: dict[str, list] = {}
    for r in rows:
        by_cohort.setdefault(str(r["cohort"]), []).append(r)
    out: dict[str, Any] = {"summary": str(path.relative_to(ROOT)), "by_cohort": {}}
    for cohort, crs in by_cohort.items():
        out["by_cohort"][cohort] = {
            str(r["k"]): {
                "median": r.get("median"),
                "q25": r.get("q25"),
                "q75": r.get("q75"),
                "n_triplets": r.get("n_triplets"),
            }
            for r in crs
        }
    mb = by_cohort.get("metabric") or by_cohort.get("METABRIC")
    if mb:
        k3 = next((r for r in mb if int(r.get("k", 0)) == 3), None)
        if k3:
            out["metabric_k3_median"] = k3.get("median")
    return out


def _load_action_recovery() -> dict[str, Any] | None:
    path = ROOT / "outputs" / "action_recovery" / "summary.json"
    if not path.exists():
        return None
    by_n = json.loads(path.read_text()).get("by_n_cert") or {}
    out: dict[str, Any] = {"summary": str(path.relative_to(ROOT)), "by_n_cert": {}}
    for k, v in by_n.items():
        op = v.get("operational") or v
        out["by_n_cert"][str(k)] = {
            "accuracy": op.get("accuracy"),
            "refuse_rate": op.get("refuse_rate"),
            "recall": op.get("recall"),
        }
    if "327" in out["by_n_cert"]:
        op = out["by_n_cert"]["327"]
        out["accuracy_n327"] = op.get("accuracy")
        out["refuse_n327"] = op.get("refuse_rate")
        rec = op.get("recall") or {}
        out["recall_route_n327"] = rec.get("ROUTE")
        out["recall_combine_n327"] = rec.get("COMBINE")
        out["recall_refuse_n327"] = rec.get("REFUSE")
    return out


def _load_metabric_repeats() -> dict[str, Any] | None:
    path = ROOT / "outputs" / "metabric_repeats" / "summary.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    agg = payload.get("aggregate") or {}
    return {
        "summary": str(path.relative_to(ROOT)),
        "n_seeds": int(agg.get("n_seeds", 0)),
        "P_gate_pass": agg.get("P_gate_pass"),
        "P_srr_improve": agg.get("P_srr_improve"),
        "P_srr_improve_given_pass": agg.get("P_srr_improve_given_pass"),
        "P_srr_improve_given_fail": agg.get("P_srr_improve_given_fail"),
        "P_srr_harm_given_pass": agg.get("P_srr_harm_given_pass"),
        "corr_cert_meanD_delta_srr": agg.get("corr_cert_meanD_delta_srr"),
        "wilson_pass_ci": agg.get("wilson_P_srr_improve_given_pass"),
        "wilson_fail_ci": agg.get("wilson_P_srr_improve_given_fail"),
        "n_pass": agg.get("n_pass"),
        "n_fail": agg.get("n_fail"),
    }


def _load_strong_ref_synth() -> dict[str, Any] | None:
    path = ROOT / "outputs" / "strong_ref_synth" / "summary.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    modes = {r["ref_mode"]: r for r in data.get("modes", [])}
    return {"summary": str(path.relative_to(ROOT)), "modes": modes}


def build_registry(*, auxiliary: dict[str, dict] | None = None) -> dict[str, Any]:
    from .canonical_io import CANONICAL_RUN

    reg: dict[str, Any] = {
        **CANONICAL_RUN,
        "cohorts": {c: cohort_block(c) for c in SUMMARY_PATHS},
        "auxiliary": auxiliary or {},
        "metabric_repeats": _load_metabric_repeats(),
        "metabric_soft_repeats": _load_metabric_soft_repeats(),
        "o3_k_sens": _load_o3_k_sens(),
        "action_recovery": _load_action_recovery(),
        "strong_ref_synth": _load_strong_ref_synth(),
        "prose": {},
    }
    syn = reg["cohorts"]["Synthetic"]
    opp = syn.get("opportunity") or {}
    ispy = reg["cohorts"]["I-SPY1"]
    mb_rep = reg.get("metabric_repeats") or {}
    mb_soft = reg.get("metabric_soft_repeats") or {}
    o3k = reg.get("o3_k_sens") or {}
    act = reg.get("action_recovery") or {}
    reg["prose"] = {
        "abstract_headline": "primary hard CRR refuses on every clinical cohort",
        "synth_U_boot": syn["U_boot"],
        "synth_U_boot_tex": _fmt(syn["U_boot"], 4),
        "synth_U_formal": syn["U_formal"],
        "synth_U_formal_tex": _fmt(syn["U_formal"], 2),
        "synth_margin_gamma": syn["margin_gamma"],
        "synth_boot_pass_primary": syn["boot_pass_primary"],
        "synth_boot_pass_config": syn["boot_pass_config"],
        "synth_nll_ref": syn["nll_ref"],
        "synth_nll_crr": syn["nll_crr"],
        "synth_nll_stacking": syn["nll_stacking"],
        "synth_nll_o3": syn["nll_o3"],
        "synth_delta_hind": opp.get("delta_hindsight"),
        "synth_delta_pop": opp.get("delta_pop_hat", opp.get("delta_pop")),
        "synth_delta_info": opp.get("delta_info"),
        "synth_delta_fs": opp.get("delta_fs_hat"),
        "synth_B_boot_config": syn["B_boot_config"],
        "metabric_U_boot": reg["cohorts"]["METABRIC"]["U_boot"],
        "tcga_U_boot": reg["cohorts"]["TCGA-BRCA"]["U_boot"],
        "ispy_folds_pass": ispy.get("ispy_folds_pass_primary", 0),
        "ispy_n_folds": ispy.get("ispy_n_folds", 10),
        "ispy_nll_ref": ispy.get("nll_ref"),
        "o3_metabric_frac_seed": None,
        "mb_rep_n_seeds": mb_rep.get("n_seeds"),
        "mb_rep_P_pass": mb_rep.get("P_gate_pass"),
        "mb_rep_corr": mb_rep.get("corr_cert_meanD_delta_srr"),
        "mb_rep_improve_pass": mb_rep.get("P_srr_improve_given_pass"),
        "mb_rep_improve_fail": mb_rep.get("P_srr_improve_given_fail"),
        "mb_rep_wilson_pass": mb_rep.get("wilson_pass_ci"),
        "mb_rep_wilson_fail": mb_rep.get("wilson_fail_ci"),
        "mb_soft_P_pass": mb_soft.get("P_soft_gate_pass"),
        "mb_soft_improve_pass": mb_soft.get("P_mix_improve_given_soft_pass"),
        "mb_soft_improve_fail": mb_soft.get("P_mix_improve_given_soft_fail"),
        "mb_soft_margin_pass": mb_soft.get("P_mix_margin_improve_given_soft_pass"),
        "mb_soft_margin_fail": mb_soft.get("P_mix_margin_improve_given_soft_fail"),
        "mb_soft_corr": mb_soft.get("corr_soft_meanD_delta_mix"),
        "o3k_metabric_k3_median": o3k.get("metabric_k3_median"),
        "action_acc_n327": act.get("accuracy_n327"),
        "action_refuse_n327": act.get("refuse_n327"),
        "action_recall_route_n327": act.get("recall_route_n327"),
        "action_recall_combine_n327": act.get("recall_combine_n327"),
        "action_recall_refuse_n327": act.get("recall_refuse_n327"),
    }
    o3_path = ROOT / "outputs" / "o3_null" / "summary.json"
    if o3_path.exists():
        rows = json.loads(o3_path.read_text())
        for row in rows:
            if row.get("cohort") == "metabric":
                reg["prose"]["o3_metabric_frac_seed"] = row.get("frac_explained_by_null")
    return reg


def write_registry(path: Path | None = None) -> dict[str, Any]:
    aux: dict[str, dict] = {}
    tcga_gbm = ROOT / "outputs" / "tcga_gbm_ref" / "summary.json"
    if tcga_gbm.exists():
        aux["tcga_gbm_ref"] = auxiliary_block(tcga_gbm, label="TCGA fixed GBM", ref_name="gbm")
    reg = build_registry(auxiliary=aux)
    out = path or REGISTRY_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reg, indent=2))
    return reg
