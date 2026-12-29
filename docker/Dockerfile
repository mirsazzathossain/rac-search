# RAC training image. The CUDA libraries come with the PyTorch wheel (CUDA 13.0), so the host only needs an NVIDIA driver
# (580 or newer) and the NVIDIA container toolkit. Versions: vLLM 0.33.0 and peft 0.21.2, the releases of early November 2026.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git libnuma1 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY docker/requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --no-deps -r /tmp/requirements.lock
WORKDIR /app
COPY rac ./rac
COPY tests ./tests
ENV RAC_ROOT=/scratch/rac HF_HOME=/scratch/hf PYTHONUNBUFFERED=1 VLLM_NO_USAGE_STATS=1
ENTRYPOINT ["python", "-m", "rac"]
CMD ["--help"]
