#!/usr/bin/env bash
# Create a reproducibility archive for Zenodo / journal submission.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:-jamia-v1.0.0}"
OUT="$ROOT/dist/${TAG}"
rm -rf "$OUT"
mkdir -p "$OUT"

rsync -a \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude 'data/imaging/**/raw' \
  --exclude 'outputs/metabric_repeats/seed_*.json' \
  "$ROOT/" "$OUT/"

(
  cd "$OUT"
  find outputs -name 'summary.json' -o -name 'registry.json' | head
  git -C "$ROOT" rev-parse HEAD > REVISION.txt 2>/dev/null || true
  echo "$TAG" > RELEASE_TAG.txt
)

( cd "$ROOT/dist" && zip -rq "${TAG}.zip" "$TAG" )
echo "Wrote $ROOT/dist/${TAG}.zip"
echo "Upload to Zenodo and replace DOI in paper/jamia/main.tex + CITATION.cff"
