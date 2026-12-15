#!/usr/bin/env bash
# Build Journal of Clinical Epidemiology submission PDFs.
set -euo pipefail
cd "$(dirname "$0")"

for f in title_page statements_declarations main supplement; do
  echo "==> tectonic ${f}.tex"
  tectonic "${f}.tex"
done

echo
echo "Upload to https://www.editorialmanager.com/jcepi :"
echo "  Manuscript:              main.pdf  (or main.tex + PDF)"
echo "  Supplementary material:  supplement.pdf"
echo "  Cover letter:            cover_letter.txt"
echo "  Highlights:              highlights.txt  (required separate file)"
echo "  Title page (optional):   title_page.pdf"
echo "  TRIPOD checklist:        tripod_checklist.tex -> PDF (recommended)"
echo "  Figures:                 ../figures/governance_workflow.png"
echo "                           ../figures/evsi_curve.png"
echo
echo "Limits: <=3000 words main text; <=5 tables; <=5 figures; abstract <=350."
echo "Publication route: subscription (no APC)."
echo
echo "Also: Elsevier competing-interest / funding declarations in EM forms."
