FROM python:3.12-slim

WORKDIR /app

# Install system deps for curl_cffi and edge-tts
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libffi-dev curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY . .

RUN chmod +x start.sh

CMD ["bash", "start.sh"]
