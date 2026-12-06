"""
BUCKS Provider Layer v2
========================
Gemma 4 31B (Google AI Studio free tier) as primary text brain,
with OpenRouter free Gemma 4 26B and HuggingFace Llama 3.1 8B as fallbacks.

All text providers use the OpenAI-compatible chat completions format,
including tool/function calling support.

Image providers unchanged from v1 (Pollinations → Cloudflare → HF → HF Space).
Speech providers unchanged (Groq Whisper → HF Whisper; edge-tts for output).
"""

import asyncio
import base64
import io
import logging
import os
import urllib.parse

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bucks.providers")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

GOOGLE_AI_API_KEY = os.getenv("GOOGLE_AI_API_KEY")       # Google AI Studio
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")  # OpenRouter (free models)
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")              # kept for Whisper STT
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

REQUEST_TIMEOUT = 60  # bumped from 30 for larger models


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class ProviderError(Exception):
    """A single provider failed."""

class AllProvidersFailedError(Exception):
    """Every provider in the chain failed."""


# --------------------------------------------------------------------------
# Text providers (all OpenAI-compatible chat completions)
# --------------------------------------------------------------------------

def _google_ai_chat(messages: list[dict], tools: list[dict] = None,
                    model: str = "gemma-4-31b-it") -> dict:
    """
    Primary: Gemma 4 31B via Google AI Studio free tier.
    OpenAI-compatible endpoint. Free: ~30 RPM, ~14400 RPD, 15K TPM.
    Supports function/tool calling in OpenAI format.
    """
    if not GOOGLE_AI_API_KEY:
        raise ProviderError("GOOGLE_AI_API_KEY not set")

    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 2048,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    try:
        res = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {GOOGLE_AI_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as e:
        raise ProviderError(f"Google AI Studio request failed: {e}")

    if res.status_code == 429:
        raise ProviderError("Google AI Studio rate limit hit")
    if not res.ok:
        raise ProviderError(f"Google AI Studio returned {res.status_code}: {res.text[:300]}")

    data = res.json()
    try:
        return data["choices"][0]["message"]
    except (KeyError, IndexError) as e:
        raise ProviderError(f"Google AI Studio response malformed: {e}")


def _openrouter_chat(messages: list[dict], tools: list[dict] = None,
                     model: str = "google/gemma-4-26b-a4b-it:free") -> dict:
    """
    Fallback #1: Gemma 4 26B A4B via OpenRouter free tier.
    No API key needed for free models, but having one gets better limits.
    """
    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {"Content-Type": "application/json"}
    if OPENROUTER_API_KEY:
        headers["Authorization"] = f"Bearer {OPENROUTER_API_KEY}"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 2048,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    try:
        res = requests.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as e:
        raise ProviderError(f"OpenRouter request failed: {e}")

    if res.status_code == 429:
        raise ProviderError("OpenRouter rate limit hit")
    if not res.ok:
        raise ProviderError(f"OpenRouter returned {res.status_code}: {res.text[:300]}")

    data = res.json()
    try:
        return data["choices"][0]["message"]
    except (KeyError, IndexError) as e:
        raise ProviderError(f"OpenRouter response malformed: {e}")


def _huggingface_chat(messages: list[dict], tools: list[dict] = None,
                      model: str = "meta-llama/Llama-3.1-8B-Instruct") -> dict:
    """
    Fallback #2: Llama 3.1 8B via HF Inference Providers.
    Weaker model, no reliable tool calling, but always-free safety net.
    Tool calls are stripped - this fallback returns plain text only.
    """
    if not HUGGINGFACE_API_KEY:
        raise ProviderError("HUGGINGFACE_API_KEY not set")

    # HF's 8B model doesn't reliably do tool calling, so we convert
    # tool definitions into a system prompt addendum instead
    hf_messages = list(messages)
    if tools:
        tool_text = _tools_to_text_prompt(tools)
        # Prepend tool instructions to the system message
        if hf_messages and hf_messages[0]["role"] == "system":
            hf_messages[0] = {
                "role": "system",
                "content": hf_messages[0]["content"] + "\n\n" + tool_text,
            }
        else:
            hf_messages.insert(0, {"role": "system", "content": tool_text})

    try:
        res = requests.post(
            "https://router.huggingface.co/v1/chat/completions",
            headers={"Authorization": f"Bearer {HUGGINGFACE_API_KEY}"},
            json={
                "model": model,
                "messages": hf_messages,
                "max_tokens": 1024,
                "temperature": 0.7,
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as e:
        raise ProviderError(f"Hugging Face request failed: {e}")

    if res.status_code == 429:
        raise ProviderError("Hugging Face rate limit hit")
    if res.status_code == 503:
        raise ProviderError("Hugging Face model is loading (cold start)")
    if not res.ok:
        raise ProviderError(f"Hugging Face returned {res.status_code}: {res.text[:300]}")

    data = res.json()
    try:
        return data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise ProviderError(f"Hugging Face response malformed: {e}")


def _tools_to_text_prompt(tools: list[dict]) -> str:
    """Convert OpenAI tool schemas to a text description for models without
    native tool calling. The model is told to output JSON tool calls."""
    lines = ["You have these tools available. To use one, reply with ONLY a JSON object like:",
             '{"tool_call": {"name": "tool_name", "arguments": {"arg": "value"}}}',
             "",
             "Available tools:"]
    for tool in tools:
        fn = tool.get("function", {})
        name = fn.get("name", "?")
        desc = fn.get("description", "")
        params = fn.get("parameters", {}).get("properties", {})
        param_list = ", ".join(f"{k}: {v.get('description', v.get('type', ''))}"
                               for k, v in params.items())
        lines.append(f"- {name}({param_list}): {desc}")
    lines.append("")
    lines.append("If you don't need a tool, just reply normally with text.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Unified text generation with tool calling
# --------------------------------------------------------------------------

TEXT_PROVIDERS = {
    "google": ("Google AI Studio (Gemma 4 31B)", _google_ai_chat),
    "openrouter": ("OpenRouter (Gemma 4 26B)", _openrouter_chat),
    "huggingface": ("Hugging Face (Llama 3.1 8B)", _huggingface_chat),
}

TEXT_PROVIDER_CHOICES = [("auto", "Auto (Google → OpenRouter → HF fallback)")] + [
    (key, name) for key, (name, _fn) in TEXT_PROVIDERS.items()
]

_AUTO_ORDER = ["google", "openrouter", "huggingface"]


def chat_completion(messages: list[dict], tools: list[dict] = None,
                    provider: str = "auto") -> dict:
    """
    Send a chat completion request with optional tool definitions.
    Returns the assistant message dict (may contain tool_calls).

    This is the core function the agent loop calls. It replaces the old
    generate_text() single-prompt interface.
    """
    if provider != "auto":
        if provider not in TEXT_PROVIDERS:
            raise ValueError(f"Unknown text provider: {provider!r}")
        name, fn = TEXT_PROVIDERS[provider]
        try:
            result = fn(messages, tools)
            logger.info(f"chat_completion: served by {name} (explicit)")
            return result
        except ProviderError as e:
            raise AllProvidersFailedError(f"{name} failed: {e}")

    last_error = None
    for key in _AUTO_ORDER:
        name, fn = TEXT_PROVIDERS[key]
        try:
            result = fn(messages, tools)
            logger.info(f"chat_completion: served by {name}")
            return result
        except ProviderError as e:
            logger.warning(f"chat_completion: {name} failed - {e}")
            last_error = e
            continue

    raise AllProvidersFailedError(f"All text providers failed. Last error: {last_error}")


def generate_text(prompt: str, system_prompt: str = None, provider: str = "auto") -> str:
    """
    Backward-compatible simple text generation (no tool calling).
    Used by sports_bot.py and other simple callers.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    result = chat_completion(messages, provider=provider)
    return result.get("content", "").strip()


# --------------------------------------------------------------------------
# Image providers (unchanged from v1)
# --------------------------------------------------------------------------

def _pollinations_image(prompt: str, width: int = 1024, height: int = 1024) -> bytes:
    encoded = urllib.parse.quote(prompt)
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={width}&height={height}&nologo=true&model=flux"
    )
    try:
        res = requests.get(url, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as e:
        raise ProviderError(f"Pollinations request failed: {e}")
    if not res.ok:
        raise ProviderError(f"Pollinations returned {res.status_code}")
    if "image" not in res.headers.get("Content-Type", ""):
        raise ProviderError("Pollinations did not return an image")
    return res.content


def _cloudflare_image(prompt: str) -> bytes:
    if not (CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN):
        raise ProviderError("Cloudflare credentials not set")
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )
    try:
        res = requests.post(
            url,
            headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"},
            json={"prompt": prompt},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as e:
        raise ProviderError(f"Cloudflare request failed: {e}")
    if res.status_code == 429:
        raise ProviderError("Cloudflare rate limit hit")
    if not res.ok:
        raise ProviderError(f"Cloudflare returned {res.status_code}: {res.text[:200]}")
    data = res.json()
    try:
        return base64.b64decode(data["result"]["image"])
    except (KeyError, TypeError) as e:
        raise ProviderError(f"Cloudflare response malformed: {e}")


def _huggingface_image(prompt: str) -> bytes:
    if not HUGGINGFACE_API_KEY:
        raise ProviderError("HUGGINGFACE_API_KEY not set")
    try:
        res = requests.post(
            "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
            headers={"Authorization": f"Bearer {HUGGINGFACE_API_KEY}"},
            json={"inputs": prompt},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as e:
        raise ProviderError(f"Hugging Face image request failed: {e}")
    if res.status_code == 429:
        raise ProviderError("Hugging Face rate limit hit")
    if res.status_code == 503:
        raise ProviderError("Hugging Face model is loading (cold start)")
    if not res.ok:
        raise ProviderError(f"Hugging Face returned {res.status_code}: {res.text[:200]}")
    if "image" not in res.headers.get("Content-Type", ""):
        raise ProviderError("Hugging Face did not return an image")
    return res.content


IMAGE_PROVIDERS = {
    "cloudflare": ("Cloudflare Workers AI (FLUX.1-schnell)", lambda p, w, h: _cloudflare_image(p)),
    "huggingface": ("Hugging Face (FLUX.1-schnell)", lambda p, w, h: _huggingface_image(p)),
    "pollinations": ("Pollinations (Flux)", lambda p, w, h: _pollinations_image(p, w, h)),
}
IMAGE_PROVIDER_CHOICES = [("auto", "Auto (Cloudflare → HF → Pollinations)")] + [
    (key, name) for key, (name, _fn) in IMAGE_PROVIDERS.items()
]


def generate_image(prompt: str, width: int = 1024, height: int = 1024,
                   provider: str = "auto") -> bytes:
    if provider != "auto":
        if provider not in IMAGE_PROVIDERS:
            raise ValueError(f"Unknown image provider: {provider!r}")
        name, fn = IMAGE_PROVIDERS[provider]
        try:
            result = fn(prompt, width, height)
            logger.info(f"generate_image: served by {name} (explicit)")
            return result
        except ProviderError as e:
            raise AllProvidersFailedError(f"{name} failed: {e}")

    for key in ["cloudflare", "huggingface", "pollinations"]:
        name, fn = IMAGE_PROVIDERS[key]
        try:
            result = fn(prompt, width, height)
            logger.info(f"generate_image: served by {name}")
            return result
        except ProviderError as e:
            logger.warning(f"generate_image: {name} failed - {e}")
            continue

    raise AllProvidersFailedError("All image providers failed.")


# --------------------------------------------------------------------------
# Image editing (unchanged)
# --------------------------------------------------------------------------

def edit_image(prompt: str, image_bytes: bytes, provider: str = "huggingface") -> bytes:
    if not HUGGINGFACE_API_KEY:
        raise AllProvidersFailedError("HUGGINGFACE_API_KEY not set for image editing")
    try:
        from huggingface_hub import InferenceClient
        client = InferenceClient(api_key=HUGGINGFACE_API_KEY)
        result_image = client.image_to_image(image_bytes, prompt=prompt,
                                              model="black-forest-labs/FLUX.1-Kontext-dev")
    except Exception as e:
        raise AllProvidersFailedError(f"Image edit failed: {e}")
    buf = io.BytesIO()
    result_image.save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------
# Speech-to-text (Groq Whisper primary, HF Whisper fallback)
# --------------------------------------------------------------------------

def _groq_transcribe(audio_bytes: bytes, filename: str = "audio.ogg") -> str:
    if not GROQ_API_KEY:
        raise ProviderError("GROQ_API_KEY not set")
    try:
        res = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files={"file": (filename, audio_bytes)},
            data={"model": "whisper-large-v3-turbo"},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as e:
        raise ProviderError(f"Groq transcription failed: {e}")
    if res.status_code == 429:
        raise ProviderError("Groq rate limit hit")
    if not res.ok:
        raise ProviderError(f"Groq returned {res.status_code}: {res.text[:200]}")
    return res.json().get("text", "").strip()


def _huggingface_transcribe(audio_bytes: bytes, filename: str = "audio.ogg") -> str:
    if not HUGGINGFACE_API_KEY:
        raise ProviderError("HUGGINGFACE_API_KEY not set")
    try:
        res = requests.post(
            "https://api-inference.huggingface.co/models/openai/whisper-large-v3",
            headers={
                "Authorization": f"Bearer {HUGGINGFACE_API_KEY}",
                "Content-Type": "application/octet-stream",
            },
            data=audio_bytes,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as e:
        raise ProviderError(f"HF transcription failed: {e}")
    if res.status_code in (429, 503):
        raise ProviderError(f"HF transcription: {res.status_code}")
    if not res.ok:
        raise ProviderError(f"HF returned {res.status_code}: {res.text[:200]}")
    return res.json().get("text", "").strip()


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.ogg") -> str:
    for name, fn in [("Groq Whisper", _groq_transcribe),
                     ("HF Whisper", _huggingface_transcribe)]:
        try:
            result = fn(audio_bytes, filename)
            logger.info(f"transcribe_audio: served by {name}")
            return result
        except ProviderError as e:
            logger.warning(f"transcribe_audio: {name} failed - {e}")
            continue
    raise AllProvidersFailedError("All transcription providers failed.")


# --------------------------------------------------------------------------
# Text-to-speech (edge-tts, unchanged)
# --------------------------------------------------------------------------

def synthesize_speech(text: str, voice: str = "en-US-AriaNeural") -> bytes:
    import edge_tts
    async def _run() -> bytes:
        communicate = edge_tts.Communicate(text, voice)
        chunks = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.extend(chunk["data"])
        return bytes(chunks)
    try:
        return asyncio.run(_run())
    except RuntimeError as e:
        raise ProviderError(f"synthesize_speech event loop error: {e}")
