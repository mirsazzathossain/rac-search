#!/usr/bin/env bash
# Any command of the code, with the settings of this machine (online or offline is detected). From the repository folder:
#   bash cluster/run.sh plan                    the queue: done, running, paused, not started
#   bash cluster/run.sh status                  what is stored on Hugging Face, and how much storage it uses
#   bash cluster/run.sh report                  all tables (no GPU)
#   CUDA_VISIBLE_DEVICES=0 bash cluster/run.sh train omgrpo:1        one chosen run (arm:seed) on GPU 0
#   CUDA_VISIBLE_DEVICES=0 bash cluster/run.sh swap                  one analysis on GPU 0
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
rac_ready
[ $# -gt 0 ] || { sed -n 2,7p "$0"; exit 1; }
flags=""
[ "$(rac_mode)" = offline ] && flags="--offline"
# shellcheck disable=SC2086
rac "$@" $flags
