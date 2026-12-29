#!/usr/bin/env bash
# On a GPU node, from the repository folder:   bash cluster/train.sh 10      (hours; then it saves and stops)
# Uses every GPU the node or the scheduler gives you. Needs no internet: results stay in $RAC_SCRATCH/rac/hub.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
hours=${1:?say for how many hours, for example: bash cluster/train.sh 10}
rac doctor --offline
rac launch --offline --hours "$hours"
