FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
ENV HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
COPY engine.py evidence.py fusion.py context_nli.py reasoning.py ensemble.py strong.py api.py ./
COPY web/ ./web/
USER 10001
EXPOSE 8000
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready',timeout=3)"
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000","--no-access-log","--limit-concurrency","32"]
