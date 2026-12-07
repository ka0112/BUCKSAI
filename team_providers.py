"""
BUCKS v2 - Team Providers
===========================
Extended provider layer for the multi-model agent team.
Each specialist agent runs on a different free model, spread across
providers to maximize total free-tier throughput.

Provider Map (all free, no credit card):
─────────────────────────────────────────────────────────────
  Role          │ Model                     │ Provider        │ Why
─────────────────────────────────────────────────────────────
  Orchestrator  │ Gemini 4 Hydrogen         │ Google AI Studio│ Best free model, tool calling
  Researcher    │ Nemotron 3 Ultra 550B     │ OpenRouter      │ Huge context (1M), deep reasoning
  Coder         │ DeepSeek-V3.1             │ SambaNova       │ Strong at code, fast
  Writer        │ Llama 3.3 70B             │ Groq            │ Fast inference, good writing
  Analyst       │ Gemma 4 31B               │ Google AI Studio│ Good reasoning, tool calling
  Critic        │ Gemma 4 26B A4B           │ OpenRouter      │ Quality review, error catching
─────────────────────────────────────────────────────────────

Each provider has its own rate limits, so spreading across them gives us
~6x the total throughput vs. using a single provider.
"""

import logging
import os

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("bucks.team_providers")

# API Keys
GOOGLE_AI_API_KEY = os.getenv("GOOGLE_AI_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
SAMBANOVA_API_KEY = os.getenv("SAMBANOVA_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")

TIMEOUT = 90  # Generous timeout for large models

# Self-hosted image generation (HuggingFace Space)
HF_IMAGE_SPACE_URL = os.getenv("HF_IMAGE_SPACE_URL", "")  # e.g. https://your-username-bucks-image-server.hf.space
HF_IMAGE_SPACE_TOKEN = os.getenv("HF_IMAGE_SPACE_TOKEN", "")  # optional, for private spaces


class TeamProviderError(Exception):
    pass


# --------------------------------------------------------------------------
# Individual provider call functions
# --------------------------------------------------------------------------

def call_google_ai(messages: list[dict], model: str = "gemini-4-hydrogen",
                   tools: list[dict] | None = None,
                   max_tokens: int = 4096, temperature: float = 0.7) -> dict:
    """Google AI Studio - Gemini / Gemma models."""
    if not GOOGLE_AI_API_KEY:
        raise TeamProviderError("GOOGLE_AI_API_KEY not set")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    res = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        headers={
            "Authorization": f"Bearer {GOOGLE_AI_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=TIMEOUT,
    )
    if not res.ok:
        raise TeamProviderError(f"Google AI [{model}] {res.status_code}: {res.text[:300]}")
    return res.json()["choices"][0]["message"]


def call_openrouter(messages: list[dict],
                    model: str = "nvidia/nemotron-3-ultra-550b-a55b:free",
                    tools: list[dict] | None = None,
                    max_tokens: int = 4096, temperature: float = 0.7) -> dict:
    """OpenRouter - free tier models (Nemotron, Gemma, etc.)."""
    headers = {"Content-Type": "application/json"}
    if OPENROUTER_API_KEY:
        headers["Authorization"] = f"Bearer {OPENROUTER_API_KEY}"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    res = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers, json=payload, timeout=TIMEOUT,
    )
    if not res.ok:
        raise TeamProviderError(f"OpenRouter [{model}] {res.status_code}: {res.text[:300]}")
    return res.json()["choices"][0]["message"]


def call_sambanova(messages: list[dict],
                   model: str = "DeepSeek-V3-0324",
                   max_tokens: int = 4096, temperature: float = 0.7,
                   tools: list[dict] = None) -> dict:
    """SambaNova Cloud - DeepSeek, Llama, Gemma models."""
    if not SAMBANOVA_API_KEY:
        raise TeamProviderError("SAMBANOVA_API_KEY not set")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    res = requests.post(
        "https://api.sambanova.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {SAMBANOVA_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=TIMEOUT,
    )
    if not res.ok:
        raise TeamProviderError(f"SambaNova [{model}] {res.status_code}: {res.text[:300]}")
    return res.json()["choices"][0]["message"]


def call_groq(messages: list[dict],
              model: str = "llama-3.1-8b-instant",
              max_tokens: int = 4096, temperature: float = 0.7,
              tools: list[dict] = None) -> dict:
    """Groq - blazing fast inference, Llama and Gemma models."""
    if not GROQ_API_KEY:
        raise TeamProviderError("GROQ_API_KEY not set")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    res = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=TIMEOUT,
    )
    if not res.ok:
        raise TeamProviderError(f"Groq [{model}] {res.status_code}: {res.text[:300]}")
    return res.json()["choices"][0]["message"]


def call_cerebras(messages: list[dict],
                  model: str = "qwen-3.8-27b",
                  max_tokens: int = 4096, temperature: float = 0.7,
                  tools: list[dict] = None) -> dict:
    """Cerebras - ultra-fast inference."""
    if not CEREBRAS_API_KEY:
        raise TeamProviderError("CEREBRAS_API_KEY not set")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    res = requests.post(
        "https://api.cerebras.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {CEREBRAS_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=TIMEOUT,
    )
    if not res.ok:
        raise TeamProviderError(f"Cerebras [{model}] {res.status_code}: {res.text[:300]}")
    return res.json()["choices"][0]["message"]


def call_mistral(messages: list[dict],
                  model: str = "mistral-small-latest",
                  tools: list[dict] | None = None,
                  max_tokens: int = 4096, temperature: float = 0.7) -> dict:
    """Mistral AI - Free experiment tier (~1B tokens/month, OpenAI-compatible)."""
    if not MISTRAL_API_KEY:
        raise TeamProviderError("MISTRAL_API_KEY not set")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    res = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {MISTRAL_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=TIMEOUT,
    )
    if not res.ok:
        raise TeamProviderError(f"Mistral [{model}] {res.status_code}: {res.text[:300]}")
    return res.json()["choices"][0]["message"]


def call_together(messages: list[dict],
                  model: str = "meta-llama/Llama-3.3-70B-Instruct-Turbo",
                  tools: list[dict] | None = None,
                  max_tokens: int = 4096, temperature: float = 0.7) -> dict:
    """Together AI - 200+ open models, free credits on signup (OpenAI-compatible)."""
    if not TOGETHER_API_KEY:
        raise TeamProviderError("TOGETHER_API_KEY not set")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    res = requests.post(
        "https://api.together.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {TOGETHER_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=TIMEOUT,
    )
    if not res.ok:
        raise TeamProviderError(f"Together [{model}] {res.status_code}: {res.text[:300]}")
    return res.json()["choices"][0]["message"]


def call_huggingface(messages: list[dict],
                     model: str = "meta-llama/Llama-3.1-8B-Instruct",
                     max_tokens: int = 2048, temperature: float = 0.7,
                     tools: list[dict] = None) -> dict:
    """HuggingFace Inference - safety net fallback."""
    if not HUGGINGFACE_API_KEY:
        raise TeamProviderError("HUGGINGFACE_API_KEY not set")

    res = requests.post(
        "https://router.huggingface.co/v1/chat/completions",
        headers={"Authorization": f"Bearer {HUGGINGFACE_API_KEY}"},
        json={
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=TIMEOUT,
    )
    if not res.ok:
        raise TeamProviderError(f"HuggingFace [{model}] {res.status_code}: {res.text[:300]}")
    return res.json()["choices"][0]["message"]


# --------------------------------------------------------------------------
# Agent role → provider + model mapping
# --------------------------------------------------------------------------

AGENT_CONFIGS = {
    "orchestrator": {
        "call": call_google_ai,
        "model": "gemini-4-hydrogen",
        "supports_tools": True,
        "max_tokens": 4096,
        "fallbacks": [
            {"call": call_openrouter, "model": "nvidia/nemotron-3-ultra-550b-a55b:free"},
            {"call": call_mistral, "model": "mistral-small-latest"},
            {"call": call_groq, "model": "llama-3.1-8b-instant"},
        ],
    },
    "researcher": {
        "call": call_openrouter,
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "supports_tools": True,
        "max_tokens": 4096,
        "fallbacks": [
            {"call": call_google_ai, "model": "gemma-4-31b-it"},
            {"call": call_sambanova, "model": "DeepSeek-V3-0324"},
        ],
    },
    "coder": {
        "call": call_sambanova,
        "model": "DeepSeek-V3-0324",
        "supports_tools": False,
        "max_tokens": 4096,
        "fallbacks": [
            {"call": call_together, "model": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"},
            {"call": call_openrouter, "model": "recursive/flint-v1.1:free"},
            {"call": call_groq, "model": "llama-3.1-8b-instant"},
        ],
    },
    "writer": {
        "call": call_groq,
        "model": "llama-3.1-8b-instant",
        "supports_tools": False,
        "max_tokens": 4096,
        "fallbacks": [
            {"call": call_mistral, "model": "mistral-small-latest"},
            {"call": call_openrouter, "model": "google/gemma-4-26b-a4b-it:free"},
            {"call": call_huggingface, "model": "meta-llama/Llama-3.1-8B-Instruct"},
        ],
    },
    "analyst": {
        "call": call_google_ai,
        "model": "gemma-4-31b-it",
        "supports_tools": True,
        "max_tokens": 4096,
        "fallbacks": [
            {"call": call_cerebras, "model": "qwen-3.8-27b"},
            {"call": call_openrouter, "model": "google/gemma-4-26b-a4b-it:free"},
        ],
    },
    "critic": {
        "call": call_openrouter,
        "model": "google/gemma-4-26b-a4b-it:free",
        "supports_tools": False,
        "max_tokens": 2048,
        "fallbacks": [
            {"call": call_groq, "model": "llama-3.1-8b-instant"},
            {"call": call_huggingface, "model": "meta-llama/Llama-3.1-8B-Instruct"},
        ],
    },
}


def call_agent(role: str, messages: list[dict],
               tools: list[dict] | None = None) -> dict:
    """
    Call the model assigned to a specific agent role, with automatic fallback.

    Args:
        role: Agent role name (orchestrator, researcher, coder, writer, analyst, critic)
        messages: Chat messages in OpenAI format
        tools: Optional tool definitions (only used if role supports tools)

    Returns:
        Assistant message dict (may contain tool_calls if supported)
    """
    config = AGENT_CONFIGS.get(role)
    if not config:
        raise ValueError(f"Unknown agent role: {role}")

    # Only pass tools if the role's model supports them
    use_tools = tools if (tools and config.get("supports_tools")) else None

    # Try primary
    try:
        result = config["call"](
            messages, model=config["model"],
            tools=use_tools, max_tokens=config["max_tokens"],
        )
        logger.info(f"[{role}] served by {config['model']}")
        return result
    except (TeamProviderError, Exception) as e:
        logger.warning(f"[{role}] primary ({config['model']}) failed: {e}")

    # Try fallbacks
    for fb in config.get("fallbacks", []):
        try:
            result = fb["call"](messages, model=fb["model"], max_tokens=config["max_tokens"])
            logger.info(f"[{role}] served by fallback {fb['model']}")
            return result
        except (TeamProviderError, Exception) as e:
            logger.warning(f"[{role}] fallback ({fb['model']}) failed: {e}")

    raise TeamProviderError(f"All providers failed for role '{role}'")


# --------------------------------------------------------------------------
# Image generation for news posts
# --------------------------------------------------------------------------

def generate_news_image(prompt: str, width: int = 1080, height: int = 1080) -> bytes | str:
    """
    Generate an image for a news post. Returns image bytes or a URL.
    Tries multiple free providers in order:
    0. Self-hosted HF Space (FLUX/SDXL, no content filter — TOP PRIORITY)
    1. Together AI (FLUX.1 Schnell - free, high quality)
    2. Pollinations (no API key, but rate-limited)
    3. HuggingFace (Stable Diffusion)
    4. Cloudflare Workers AI
    """
    errors = []

    # --- 0. Self-hosted HuggingFace Space (no content filter) ---
    if HF_IMAGE_SPACE_URL:
        try:
            from gradio_client import Client
            client_kwargs = {"src": HF_IMAGE_SPACE_URL}
            if HF_IMAGE_SPACE_TOKEN:
                client_kwargs["hf_token"] = HF_IMAGE_SPACE_TOKEN

            client = Client(**client_kwargs)
            result = client.predict(
                prompt=prompt,
                model="flux",
                width=width,
                height=height,
                steps=0,  # auto
                seed=-1,
                api_name="/generate_api",
            )
            # Result is base64 JPEG
            import base64
            image_bytes = base64.b64decode(result)
            if len(image_bytes) > 1000:
                logger.info("Image generated via self-hosted HF Space (no filter)")
                return image_bytes
        except Exception as e:
            errors.append(f"HF Space: {e}")
            logger.warning(f"Self-hosted HF Space failed: {e}")

    # --- 1. Together AI FLUX ---
    if TOGETHER_API_KEY:
        try:
            res = requests.post(
                "https://api.together.ai/v1/images/generations",
                headers={
                    "Authorization": f"Bearer {TOGETHER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "black-forest-labs/FLUX.1-schnell",
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "steps": 4,
                    "n": 1,
                },
                timeout=60,
            )
            if res.ok:
                data = res.json()
                img_url = data.get("data", [{}])[0].get("url", "")
                if img_url:
                    img_res = requests.get(img_url, timeout=30)
                    if img_res.ok:
                        logger.info("Image generated via Together AI FLUX")
                        return img_res.content
        except Exception as e:
            errors.append(f"Together: {e}")

    # --- 2. Pollinations (free, no API key) ---
    try:
        import urllib.parse
        encoded = urllib.parse.quote(prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={height}&seed={int(__import__('time').time())}"
        res = requests.get(url, timeout=90)
        if res.ok and len(res.content) > 1000:
            logger.info("Image generated via Pollinations")
            return res.content
    except Exception as e:
        errors.append(f"Pollinations: {e}")

    # --- 3. HuggingFace ---
    if HUGGINGFACE_API_KEY:
        try:
            res = requests.post(
                "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-xl-base-1.0",
                headers={"Authorization": f"Bearer {HUGGINGFACE_API_KEY}"},
                json={"inputs": prompt},
                timeout=120,
            )
            if res.ok and res.headers.get("content-type", "").startswith("image"):
                logger.info("Image generated via HuggingFace SDXL")
                return res.content
        except Exception as e:
            errors.append(f"HuggingFace: {e}")

    # --- 4. Cloudflare Workers AI ---
    cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
    cf_token = os.getenv("CLOUDFLARE_API_TOKEN", "")
    if cf_account and cf_token:
        try:
            res = requests.post(
                f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/@cf/stabilityai/stable-diffusion-xl-base-1.0",
                headers={"Authorization": f"Bearer {cf_token}"},
                json={"prompt": prompt},
                timeout=60,
            )
            if res.ok:
                logger.info("Image generated via Cloudflare")
                return res.content
        except Exception as e:
            errors.append(f"Cloudflare: {e}")

    raise TeamProviderError(f"All image providers failed: {'; '.join(errors)}")
