# Build veritas:azure-base from the root Dockerfile for linux/amd64 first.
# The build context here is the verified bundle-v4 directory only.
FROM veritas:azure-base
ENV RUN=runs/v4 THREADS=2 TOKENIZERS_PARALLELISM=false
COPY data/ ./data/
COPY models/ ./models/
COPY runs/v4/ ./runs/v4/
