#!/usr/bin/env bash
# Optional Word export of anonymized main (MDM also accepts PDF+TeX).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MDM="$ROOT/paper/mdm"
cd "$MDM"

FLAT="$(python3 flatten_for_docx.py)"
CSL="$MDM/vancouver.csl"
if [[ ! -f "$CSL" ]]; then
  curl -fsSL -o "$CSL" "https://www.zotero.org/styles/vancouver"
fi

pandoc "$FLAT" \
  -o mdm_main.docx \
  --from=latex \
  --resource-path="$ROOT/paper:$ROOT/paper/tables:$ROOT/paper/figures"

echo "Wrote $MDM/mdm_main.docx"
