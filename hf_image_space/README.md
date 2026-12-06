---
title: BUCKS Image Server
emoji: 🎨
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: "5.9.1"
app_file: app.py
pinned: false
hardware: zero-gpu
---

# BUCKS Image Server

Self-hosted image generation for Chokepoint Analytics.

- **FLUX.1 Schnell** (4-step, fast) — primary
- **SDXL** (25-step, high quality) — fallback
- **No content filter** — no unnecessary flagging of news graphics

## API Usage

```python
from gradio_client import Client

client = Client("YOUR_USERNAME/bucks-image-server")
result = client.predict(
    prompt="Professional geopolitics news graphic about trade sanctions",
    model="flux",
    width=1024,
    height=1024,
    steps=0,
    seed=-1,
    api_name="/generate_api"
)
# result is base64-encoded JPEG
```

## Environment

Runs on HuggingFace Spaces with ZeroGPU (free tier).
GPU is allocated on-demand per request and released after.
