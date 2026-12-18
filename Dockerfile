FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY docker/requirements-docker.txt .
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-docker.txt \
    && pip uninstall -y triton \
    && find /usr/local/lib/python3.11 -name "__pycache__" -type d -prune -exec rm -rf {} +

RUN python -c "import whisper; whisper.load_model('small', device='cpu', download_root='/app/models/whisper')"

ENV HF_HOME=/app/hf_cache
RUN pip install --no-cache-dir transformers==5.8.0 peft==0.21.2 accelerate==1.16.0 safetensors==0.5.3 \
    tokenizers==0.22.2 huggingface_hub==1.33.0 \
    && python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-large-v3-turbo', revision='41f01f3fe87f28c78e2fbf8b568835947dd65ed9', allow_patterns=['*.json', '*.txt', 'model.safetensors'])" \
    && chmod -R a+rX /app

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    WHISPER_DIR=/app/models/whisper OUT_DIR=/out DATA_DIR=/data \
    HOME=/tmp MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache TORCH_HOME=/tmp/torch NUMBA_CACHE_DIR=/tmp/numba

COPY src/ src/
COPY configs/ configs/
COPY scripts/docker_evaluate.py scripts/demo_arabic_asr.py scripts/
COPY models/v4/clearspeech_net_v4/ models/v4/clearspeech_net_v4/
COPY models/clearspeech_asr/adapter/ models/clearspeech_asr/adapter/
COPY results/experiments/2026-12-04_v2/report/ results/experiments/2026-12-04_v2/report/
COPY docker/data/ docker/data/
COPY README.md docker/README_DOCKER.md ./

RUN chmod -R a+rX /app && useradd -m -u 10001 runner
USER runner

ENTRYPOINT ["python", "scripts/docker_evaluate.py"]
