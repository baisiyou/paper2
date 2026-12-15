#!/usr/bin/env bash
# Build all Medical Decision Making submission PDFs.
set -euo pipefail
cd "$(dirname "$0")"

for f in title_page statements_declarations anonymized_info authorship_form main supplement; do
  echo "==> tectonic ${f}.tex"
  tectonic "${f}.tex"
done

echo
echo "Upload to https://mc.manuscriptcentral.com/mdm :"
echo "  Title Page:           title_page.pdf"
echo "  Title Page:           statements_declarations.pdf"
echo "  Title Page:           anonymized_info.pdf"
echo "  Title Page / Extra:   authorship_form.pdf  (if ScholarOne asks)"
echo "  Main Document:        main.pdf"
echo "  Supplemental File:    supplement.pdf"
echo "  Cover Letter:         cover_letter.txt"
echo
echo "Also: each author may need ICMJE Disclosure of Interest PDF:"
echo "  https://www.icmje.org/disclosure-of-interest/"
