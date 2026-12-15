# Code audit notes (JCE revision)

**Local vs GitHub:** As of 2026-12-14, `origin/main` last commit is `c4eca2a` (2026-08-23, JAMIA package). All MDM/JCE analyses after that lived only locally (untracked). This push synchronizes them.

## Locked U values (both refuse at γ=0.01)

| Artifact | U_Boot | Meaning |
|----------|--------|---------|
| `outputs/summary.json` (older synth/default tag) | −0.005 | Early archived bootstrap U |
| `outputs/metabric/summary.json` (locked METABRIC GBM incumbent vs **selective router**) | +0.021 | Current locked clinical pipeline |

Both refuse replacement under γ=0.01. The JCE text must cite the **router-vs-GBM** locked claim (U=0.021), not NPI↔GBM (post hoc).

## Pre-specification honesty

The public repo’s first commit already contained result tables, so γ cannot be cryptographically proven from GitHub alone. The manuscript should state: locked in local version control before certificate inspection for the GBM pipeline; the anonymized/public history may not retain that commit (content-addressed hash reported in Supplement when available).

## Feature policy

- `cat_COHORT` removed from `feature_cols` (site label; not deployable).
- Remaining 15 inputs: age, NPI, positive nodes, cellularity, chemo, ER, HER2, hormone therapy, menopausal state, Claudin subtype, laterality, radiotherapy, histological subtype, breast surgery, INTCLUST — listed in Methods.

## Prior submissions (not under review)

- JAMIA `amiajnl-2026-020594`: scope desk-reject
- MDM `MDM-26-1069`: Immediate Reject
- Nothing concurrently under review for JCE

`paper/jamia/` and `paper/mdm/` are archival; JCE materials are in `paper/jce/`.
