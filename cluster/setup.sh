#!/usr/bin/env bash
# Once, on a node with internet (usually the login node), from the repository folder:
#   export HF_TOKEN=...   ;   bash cluster/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
: "${HF_TOKEN:?export HF_TOKEN=... first}"
[ -x "$RAC_ENV/bin/python" ] || conda create -y -q -p "$RAC_ENV" python=3.12 pip
"$RAC_ENV/bin/python" -m pip install -q --no-deps -r cluster/requirements.lock
rac fetch
echo "SETUP DONE: environment in $RAC_ENV"
