#!/usr/bin/env bash
# On the GPU node, from the repository folder:
#   nohup bash cluster/train.sh > train.log 2>&1 &        works through the whole queue, on every GPU of the node
#   bash cluster/train.sh 10                               the same for 10 hours; then it saves and stops
# With internet on the node everything is uploaded to Hugging Face while it runs. Without, results go to $RAC_SCRATCH/rac/hub
# and cluster/sync.sh uploads them from the login node.
# The first GPU also runs the step-0 analysis before it trains, and the swap and the report at the end (RAC_ANALYSES=0: no).
# The queue is RAC, the vote and gold labels, one run each. More arms (RAC_STAGE=8) and repeats (RAC_STAGE=9) start only when asked:
#   RAC_STAGE=8 nohup bash cluster/train.sh > more.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
rac_ready
hours=${1:-}
mode=$(rac_mode)
flags=""
if [ "$mode" = offline ]; then
    flags="--offline"
    echo "OFFLINE: Hugging Face cannot be reached from here. Results are written to $RAC_ROOT/hub."
    echo "         On a machine with internet, keep this running:  nohup bash cluster/sync.sh 20 > sync.log 2>&1 &"
else
    : "${HF_TOKEN:?no token found: run  bash cluster/setup.sh  first}"
    echo "ONLINE: logs every 10 steps and a checkpoint every 50 steps go to https://huggingface.co/datasets/$RAC_REPO"
fi
[ "${RAC_ANALYSES:-1}" = 1 ] && extra="--analyses" || extra=""
# shellcheck disable=SC2086
rac doctor $flags
# shellcheck disable=SC2086
rac launch $flags $extra ${hours:+--hours "$hours"} ${RAC_STAGE:+--stage "$RAC_STAGE"}
