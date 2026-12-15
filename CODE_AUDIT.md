# Code audit notes (JCE revision)

**Local vs GitHub:** As of 2026-12-14, `origin/main` last commit is `c4eca2a` (2026-08-23, JAMIA package) before the MDM/JCE sync push. Locked METABRIC numbers below are from the **no-`cat_COHORT` re-lock** (`experiments/run_metabric_no_cohort_lock_and_resplits.py`).

## Locked U values (all refuse at γ=0.01)

| Artifact | U_Boot | Meaning |
|----------|--------|---------|
| `outputs/summary.json` (older synth/default tag) | −0.005 | Early archived bootstrap U |
| `outputs/metabric/summary_pre_no_cohort_rerun.json` | +0.021 | Prior METABRIC lock (may include COHORT-era features) |
| `outputs/metabric/summary.json` (**current**) | **−0.001** | No-`COHORT` locked GBM incumbent vs selective router |

Authorize requires \(U < -\gamma = -0.01\). Current \(U{=}{-}0.001\) still refuses. Cite the **router-vs-GBM** locked claim, not NPI↔GBM (post hoc).

## Post hoc NPI↔GBM REPLACE (200 re-splits, no COHORT)

- Hard pass: **6/200** (was 13/200 under the prior lock)
- Median test ΔNLL (NPI−GBM): **+0.007** (< γ ⇒ Normal power undefined at the observed effect)
- Artifact: `outputs/metabric_no_cohort_resplits.json`; tables `paper/tables/replace_resplit.tex`, `n_plan.tex`

## Pre-specification honesty

The public repo’s first commit already contained result tables, so γ cannot be cryptographically proven from GitHub alone. The manuscript should state: locked in local version control before certificate inspection for the GBM pipeline; the anonymized/public history may not retain that commit (content-addressed hash reported in Supplement when available).

## Feature policy

- `cat_COHORT` removed from `feature_cols` (site label; not deployable).
- Remaining 15 inputs: age, NPI, positive nodes, cellularity, chemo, ER, HER2, hormone therapy, menopausal state, Claudin subtype, laterality, radiotherapy, histological subtype, breast surgery, INTCLUST — listed in Methods.
- Some Supplement diagnostic tables may still quote the COHORT-era \(U{=}0.021\); they are archival and do not change the locked refuse.

## Prior submissions (not under review)

- JAMIA `amiajnl-2026-020594`: scope desk-reject
- MDM `MDM-26-1069`: Immediate Reject
- Nothing concurrently under review for JCE

`paper/jamia/` and `paper/mdm/` are archival; JCE materials are in `paper/jce/`.
