FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    libeigen3-dev \
    libsentencepiece-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p build && \
    g++ -std=c++17 -O2 \
    -I/usr/include/eigen3 \
    cpp/server.cpp \
    -lsentencepiece \
    -o build/shelly-server

CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 180"]
