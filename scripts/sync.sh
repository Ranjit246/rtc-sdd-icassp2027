#!/usr/bin/env bash
# Sync code to a GPU box, stamping the git SHA so runs there record real provenance.
# For boxes with no clone (no git credentials on a shared machine), the commit id has to
# travel with the files.
#   HOST=user@gpu-box DEST=/mnt/rtc-sdd/project bash scripts/sync.sh
set -e
HOST=${HOST:?set HOST=user@host of the GPU box}
DEST=${DEST:-/mnt/rtc-sdd/project}
cd "$(dirname "$0")/.."
SHA=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain | head -1)
echo "$SHA${DIRTY:+ dirty}" > GIT_SHA
[ -n "$DIRTY" ] && echo "WARNING: dirty tree -- runs will be flagged non-reproducible"
rsync -az --exclude '.git' --exclude 'data/rtcfake' --exclude '__pycache__' \
      --exclude 'results' ./ "$HOST:$DEST/"
echo "synced $SHA${DIRTY:+ (dirty)} -> $HOST:$DEST"
