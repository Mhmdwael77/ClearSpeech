# ClearSpeech - DSAI 456 final submission image (CPU only, evaluation only, no training)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pinned versions (same as the project's recorded environment, CPU build of torch)
COPY docker/requirements-docker.txt .
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-docker.txt

# Whisper Small checkpoint baked into the image: the run needs no internet
RUN python -c "import whisper; whisper.load_model('small', device='cpu')"

# Code, trained weights, configs, recorded results, test subset, README
COPY src/ src/
COPY configs/ configs/
COPY scripts/docker_evaluate.py scripts/
COPY models/v4/clearspeech_net_v4/ models/v4/clearspeech_net_v4/
COPY results/experiments/2026-12-04_v2/report/ results/experiments/2026-12-04_v2/report/
COPY docker/data/ docker/data/
COPY README.md docker/README_DOCKER.md ./

CMD ["python", "scripts/docker_evaluate.py"]
