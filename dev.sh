#!/usr/bin/env bash
# Start everything for local development:
#   recognizer API  :8000  (Python, FastAPI)
#   collab server   :3002  (Node, Socket.IO; proxies /api to the recognizer)
#   web UI          :5173  (Vite; proxies /socket.io and /api to the collab server)
set -euo pipefail
cd "$(dirname "$0")"

[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -r recognizer/requirements.txt; }
[ -d server/node_modules ] || (cd server && npm install)
[ -d web/node_modules ] || (cd web && npm install)

trap 'kill 0' EXIT
.venv/bin/python recognizer/scripts/serve.py --port 8000 &
(cd server && node index.js) &
(cd web && npx vite --port 5173) &
wait
