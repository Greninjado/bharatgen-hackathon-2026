# BharatGen Hackathon — Reproducibility Container
# Patram 1.5-7B on Apple Silicon MPS backend

FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code
COPY . .

# Non-interactive matplotlib
ENV MPLBACKEND=Agg
ENV PYTHONUNBUFFERED=1

EXPOSE 8501

CMD ["streamlit", "run", "src/demo/app.py", "--server.port=8501", "--server.headless=true"]
