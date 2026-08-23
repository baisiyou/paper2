#!/usr/bin/env bash
# Export JAMIA submission Word file (double-spaced body is set in main.tex).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
JAMIA="$ROOT/paper/jamia"
cd "$JAMIA"

FLAT="$(python3 flatten_for_docx.py)"
CSL="$JAMIA/vancouver.csl"
if [[ ! -f "$CSL" ]]; then
  curl -fsSL -o "$CSL" "https://www.zotero.org/styles/vancouver"
fi

pandoc "$FLAT" \
  -o jamia_main.docx \
  --from=latex \
  --bibliography="$ROOT/paper/references.bib" \
  --citeproc \
  --csl="$CSL" \
  --resource-path="$ROOT/paper:$ROOT/paper/tables:$ROOT/paper/figures"

echo "Wrote $JAMIA/jamia_main.docx"
echo "Open in Word: Layout -> Paragraph -> Line spacing -> Double (verify)."
