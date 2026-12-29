#!/usr/bin/env bash
# Once, on a machine with internet (the node itself if it has internet, otherwise the login node), from the repository folder:
#   bash cluster/setup.sh
# It asks for the Hugging Face token, builds the Python environment, checks the account and downloads the model and the data.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh

if [ -z "${HF_TOKEN:-}" ]; then
    read -rsp "Hugging Face token of $RAC_HF_USER (write access). Paste it and press Enter; it is not shown: " HF_TOKEN
    echo
    export HF_TOKEN
fi
[ -n "$HF_TOKEN" ] || { echo "no token given"; exit 1; }
(umask 077; printf '%s' "$HF_TOKEN" > "$RAC_TOKEN_FILE")

if [ ! -x "$RAC_ENV/bin/python" ]; then
    if command -v conda > /dev/null; then
        conda create -y -q -p "$RAC_ENV" python=3.12 pip
    elif command -v python3.12 > /dev/null; then
        python3.12 -m venv "$RAC_ENV"
    else
        echo "neither conda nor python3.12 was found: load a conda or a Python 3.12 module first"; exit 1
    fi
fi
"$RAC_ENV/bin/python" -m pip install -q --no-deps -r cluster/requirements.lock

rc=0; rac hfcheck || rc=$?
if [ "$rc" = 2 ]; then rm -f "$RAC_TOKEN_FILE"; echo "the token was not accepted and is not kept; run this script again"; fi
if [ "$rc" = 3 ]; then echo "this machine has no internet: run this script on one that has, with the same RAC_SCRATCH"; fi
[ "$rc" = 0 ] || exit "$rc"

rac fetch
echo "SETUP DONE: environment in $RAC_ENV, results go to https://huggingface.co/datasets/$RAC_REPO"
