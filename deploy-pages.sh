#!/usr/bin/env bash
# Build the static demo (in-browser recognition + tab-to-tab collaboration)
# and publish it to the gh-pages branch -> https://<user>.github.io/mathLab/
#
# The ONNX model must exist first:
#   (cd recognizer && ../.venv/bin/python scripts/export_onnx.py --checkpoint checkpoints/best.pt)
set -euo pipefail
cd "$(dirname "$0")"

[ -f web/public/model/model.onnx ] || { echo "missing web/public/model/model.onnx — run scripts/export_onnx.py first" >&2; exit 1; }
REMOTE=$(git remote get-url origin)

(cd web && npm run build:pages)
touch web/dist-pages/.nojekyll

# Publish as a single orphan commit so large model files never accumulate in history.
TMP=$(mktemp -d)
cp -R web/dist-pages/. "$TMP"
git -C "$TMP" init -q -b gh-pages
git -C "$TMP" add -A
git -C "$TMP" -c user.name="$(git config user.name)" -c user.email="$(git config user.email)" \
  commit -q -m "Deploy demo from $(git rev-parse --short HEAD)"
git -C "$TMP" push -q -f "$REMOTE" gh-pages
rm -rf "$TMP"
echo "Deployed. It can take a minute for GitHub Pages to update."
