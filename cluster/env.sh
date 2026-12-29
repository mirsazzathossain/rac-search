# Settings for the H100 node. Every script in this folder reads them; in your own shell: source cluster/env.sh
# RAC_SCRATCH must be a folder with 100 GB free that the GPU node can see (and the login node too, if only the login node has
# internet). Not your home folder: it usually has a small quota.
export RAC_SCRATCH=${RAC_SCRATCH:-$PWD/scratch}
export RAC_MODELS=${RAC_MODELS:-llama8b}                    # the only model this machine may use: Llama-3.1-8B-Instruct
export RAC_HF_USER=${RAC_HF_USER:-mirsazzathossain}         # the Hugging Face account that stores everything
export RAC_REPO=${RAC_REPO:-$RAC_HF_USER/evigate-runs}      # private dataset repo: logs, evaluations, every checkpoint
# export RAC_HUB_OPTIMIZER=0                              # free account (100 GB): store checkpoints without the optimizer state
export RAC_ROOT=$RAC_SCRATCH/rac HF_HOME=$RAC_SCRATCH/hf PIP_CACHE_DIR=$RAC_SCRATCH/pip VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1
export RAC_ENV=$RAC_SCRATCH/env
mkdir -p "$RAC_ROOT/logs" "$HF_HOME"

# The token is never written into the repository. cluster/setup.sh asks for it once and keeps it in this file, readable by you only.
RAC_TOKEN_FILE=$RAC_SCRATCH/.hf_token
if [ -z "${HF_TOKEN:-}" ] && [ -s "$RAC_TOKEN_FILE" ]; then
    HF_TOKEN=$(cat "$RAC_TOKEN_FILE"); export HF_TOKEN
fi

rac() { "$RAC_ENV/bin/python" -m rac "$@"; }
rac_ready() { [ -x "$RAC_ENV/bin/python" ] || { echo "no environment in $RAC_ENV: run  bash cluster/setup.sh  first"; exit 1; }; }

# online: this machine reaches Hugging Face, so every log and checkpoint is uploaded while training runs.
# offline: it does not; results are written to $RAC_ROOT/hub and cluster/sync.sh uploads them from a machine with internet.
# Set RAC_MODE=online or RAC_MODE=offline to skip the test.
rac_mode() {
    case "${RAC_MODE:-auto}" in online | offline) echo "$RAC_MODE"; return ;; esac
    if rac hfcheck --quick > /dev/null 2>&1; then echo online; else echo offline; fi
}
