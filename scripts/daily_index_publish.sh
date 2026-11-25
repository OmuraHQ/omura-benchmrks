#!/usr/bin/env bash
# Daily republication of the Omura embedding index to Walrus (M3 pilot evidence).
# Writes a .npy snapshot of the live store, stores it via the walrus CLI
# (the HTTP publisher endpoint is not reachable from this host), and appends
# the resulting blob/object ids to data/published_index_log.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
WORKDIR=$(mktemp -d)
trap 'rm -rf "$WORKDIR"' EXIT
.venv/bin/python - "$WORKDIR" <<'PY'
import sys, numpy as np, pathlib
e = np.load('data/vector_index/embeddings.npy', mmap_mode='r')
np.save(pathlib.Path(sys.argv[1]) / 'index_snapshot.npy', np.asarray(e))
PY
OUT=$(walrus store "$WORKDIR/index_snapshot.npy" --epochs 53 --json 2>/dev/null | tail -1)
.venv/bin/python - "$STAMP" "$OUT" <<'PY'
import sys, json, re, pathlib
stamp, out = sys.argv[1], sys.argv[2]
try:
    parsed = json.loads(out)
except Exception:
    parsed = {"raw": out}
rec = {"utc": stamp, "store": "data/vector_index", "walrus": parsed}
with open('data/published_index_log.jsonl', 'a') as fh:
    fh.write(json.dumps(rec) + "\n")
print(stamp, "published", out[:200])
PY
