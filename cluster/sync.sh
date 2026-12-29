#!/usr/bin/env bash
# Only needed when the GPU node cannot reach Hugging Face. On a machine that can and that sees the same RAC_SCRATCH
# (usually the login node), from the repository folder:
#   bash cluster/sync.sh                                   upload everything once
#   nohup bash cluster/sync.sh 20 > sync.log 2>&1 &        upload every 20 minutes while the node trains
# Run it once more by hand after the last run has finished: that upload is the one that counts.
set -uo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
rac_ready
: "${HF_TOKEN:?no token found: run  bash cluster/setup.sh  first}"
every=${1:-0}
while :; do
    echo "== $(date '+%Y-%m-%d %H:%M:%S') sync to $RAC_REPO"
    rac sync || echo "!!! sync failed; it is tried again at the next round"
    [ "$every" = 0 ] && break
    sleep $((every * 60))
done
