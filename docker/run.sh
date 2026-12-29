#!/usr/bin/env bash
# Usage, from the repository folder on each GPU machine:
#   export HF_TOKEN=...          write access; it is passed to the container and never stored in the image
#   ./docker/run.sh build        build the image (no GPU needed)
#   ./docker/run.sh fetch        download the model and the datasets (no GPU needed)
#   ./docker/run.sh doctor       check GPU, driver, disk, memory and Hugging Face access
#   ./docker/run.sh start 10     train for 10 hours on every GPU of this machine, in the background
#   ./docker/run.sh logs         follow the training logs
#   ./docker/run.sh stop         stop (runs continue later from their last checkpoint)
#   ./docker/run.sh plan         any other command of `python -m rac`
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${IMAGE:-rac-search}
SCRATCH=${SCRATCH:-$PWD/scratch}          # needs about 80 GB free
GPUS=${GPUS:-all}                         # for one GPU of a shared machine: GPUS='"device=1"'
cmd=${1:-help}; shift || true
mkdir -p "$SCRATCH/rac/logs" "$SCRATCH/hf"
base=(--rm --init --ipc=host -e HF_TOKEN -v "$SCRATCH:/scratch")
need_token() { [ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set: export HF_TOKEN=..."; exit 1; }; }
case "$cmd" in
  build)  docker build -t "$IMAGE" -f docker/Dockerfile . ;;
  fetch)  need_token; docker run "${base[@]}" "$IMAGE" fetch "$@" ;;
  start)  need_token
          hours=${1:?say for how many hours, for example: ./docker/run.sh start 10}; shift
          if [ -n "$(docker ps -q -f name='^rac$')" ]; then echo "already running; see ./docker/run.sh logs"; exit 1; fi
          docker rm rac >/dev/null 2>&1 || true
          docker run -d --name rac --gpus "$GPUS" "${base[@]:1}" "$IMAGE" launch --setup closed --hours "$hours" "$@"
          sleep 10; docker logs rac
          if [ -z "$(docker ps -q -f name='^rac$')" ]; then echo "it stopped at once; the reason is printed above"; exit 1; fi
          echo "started. Follow it with: ./docker/run.sh logs" ;;
  logs)   tail -n 40 -F "$SCRATCH"/rac/logs/gpu*.log ;;
  stop)   docker stop -t 60 rac ;;
  plan|status|report|smoke|--help) docker run "${base[@]}" "$IMAGE" "$cmd" "$@" ;;
  help)   sed -n '2,11p' "$0" ;;
  *)      need_token; docker run --gpus "$GPUS" "${base[@]}" "$IMAGE" "$cmd" "$@" ;;
esac
