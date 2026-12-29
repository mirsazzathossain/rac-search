# Settings for the cluster. Change RAC_SCRATCH to a folder that the login node AND the GPU nodes can see, with 80 GB free
# (not your home folder: it usually has a small quota).
export RAC_SCRATCH=${RAC_SCRATCH:-$PWD/scratch}
export RAC_MODELS=${RAC_MODELS:-llama8b}       # the only model this machine may use: Llama-3.1-8B-Instruct. Alternative: mistral
export RAC_ROOT=$RAC_SCRATCH/rac HF_HOME=$RAC_SCRATCH/hf PIP_CACHE_DIR=$RAC_SCRATCH/pip VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1
export RAC_ENV=$RAC_SCRATCH/env
mkdir -p "$RAC_ROOT/logs" "$HF_HOME"
rac() { "$RAC_ENV/bin/python" -m rac "$@"; }
