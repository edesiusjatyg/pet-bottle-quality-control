# Hugging Face Space (Docker SDK). Build context = the folder produced by build_space.sh.
FROM python:3.12-slim

# libgomp1: OpenMP runtime needed by xgboost on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    ALLOWED_ORIGINS=* \
    OMP_NUM_THREADS=2
WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# DINOv2 weights are fetched at build time so the Space does not download them on every start.
RUN python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov2-small')"

COPY --chown=user progress3_403030 ./progress3_403030
COPY --chown=user demo ./demo

# Hugging Face routes traffic to port 7860.
EXPOSE 7860
CMD ["uvicorn", "demo.backend.app:app", "--host", "0.0.0.0", "--port", "7860"]
