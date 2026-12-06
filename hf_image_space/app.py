"""
BUCKS Image Server - HuggingFace Space (ZeroGPU)
==================================================
Self-hosted image generation with NO content filter.
Runs FLUX.1 Schnell + SDXL fallback on ZeroGPU (free).

Deploy as a HuggingFace Space with ZeroGPU hardware.
Exposes a Gradio API that BUCKS calls for image generation.

Setup:
1. Create a new Space on huggingface.co/new-space
2. Select "Gradio" SDK and "ZeroGPU" hardware
3. Upload this app.py and requirements.txt
4. Set HF_IMAGE_SPACE_URL in your BUCKS .env to the Space URL
5. Optionally set HF_IMAGE_SPACE_TOKEN for private Spaces
"""

import io
import base64
import logging
import os
import time

import gradio as gr
import spaces
import torch
from diffusers import FluxPipeline, StableDiffusionXLPipeline
from PIL import Image

logger = logging.getLogger("bucks.image_server")

# --------------------------------------------------------------------------
# Model loading (happens at startup, on CPU — ZeroGPU handles CUDA transfer)
# --------------------------------------------------------------------------

flux_pipe = None
sdxl_pipe = None


def load_flux():
    global flux_pipe
    if flux_pipe is None:
        logger.info("Loading FLUX.1 Schnell...")
        flux_pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-schnell",
            torch_dtype=torch.bfloat16,
        )
        flux_pipe.to("cuda")
        logger.info("FLUX.1 Schnell loaded.")
    return flux_pipe


def load_sdxl():
    global sdxl_pipe
    if sdxl_pipe is None:
        logger.info("Loading SDXL...")
        sdxl_pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        # NO safety checker — this is the whole point of self-hosting
        sdxl_pipe.safety_checker = None
        sdxl_pipe.to("cuda")
        logger.info("SDXL loaded (no safety checker).")
    return sdxl_pipe


# --------------------------------------------------------------------------
# Generation functions (decorated with @spaces.GPU for ZeroGPU)
# --------------------------------------------------------------------------

@spaces.GPU(duration=30)
def generate_flux(prompt: str, width: int = 1024, height: int = 1024,
                  steps: int = 4, seed: int = -1) -> Image.Image:
    """Generate with FLUX.1 Schnell (fast, 4 steps)."""
    pipe = load_flux()
    generator = None
    if seed >= 0:
        generator = torch.Generator("cuda").manual_seed(seed)

    image = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        generator=generator,
        guidance_scale=0.0,  # FLUX Schnell uses no guidance
    ).images[0]
    return image


@spaces.GPU(duration=45)
def generate_sdxl(prompt: str, width: int = 1024, height: int = 1024,
                  steps: int = 25, seed: int = -1) -> Image.Image:
    """Generate with SDXL (higher quality, more steps)."""
    pipe = load_sdxl()
    generator = None
    if seed >= 0:
        generator = torch.Generator("cuda").manual_seed(seed)

    image = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        generator=generator,
        guidance_scale=7.5,
    ).images[0]
    return image


# --------------------------------------------------------------------------
# Main generation endpoint
# --------------------------------------------------------------------------

def generate_image(prompt: str, model: str = "flux",
                   width: int = 1024, height: int = 1024,
                   steps: int = 0, seed: int = -1) -> Image.Image:
    """
    Main generation function. Tries FLUX first, falls back to SDXL.

    Args:
        prompt: Text description of the image
        model: "flux" or "sdxl" (default: flux)
        width: Image width (default 1024)
        height: Image height (default 1024)
        steps: Inference steps (0 = auto: 4 for FLUX, 25 for SDXL)
        seed: Random seed (-1 = random)

    Returns:
        PIL Image
    """
    # Clamp dimensions to reasonable range
    width = max(512, min(1536, width))
    height = max(512, min(1536, height))
    # Round to nearest 64 (required by most diffusion models)
    width = (width // 64) * 64
    height = (height // 64) * 64

    if model == "sdxl":
        actual_steps = steps if steps > 0 else 25
        return generate_sdxl(prompt, width, height, actual_steps, seed)

    # Default: try FLUX, fall back to SDXL
    try:
        actual_steps = steps if steps > 0 else 4
        return generate_flux(prompt, width, height, actual_steps, seed)
    except Exception as e:
        logger.warning(f"FLUX failed ({e}), falling back to SDXL...")
        actual_steps = steps if steps > 0 else 25
        return generate_sdxl(prompt, width, height, actual_steps, seed)


# --------------------------------------------------------------------------
# API endpoint (returns base64 for easy integration)
# --------------------------------------------------------------------------

def generate_api(prompt: str, model: str = "flux",
                 width: int = 1024, height: int = 1024,
                 steps: int = 0, seed: int = -1) -> str:
    """API-friendly wrapper that returns base64-encoded JPEG."""
    image = generate_image(prompt, model, width, height, steps, seed)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# --------------------------------------------------------------------------
# Gradio UI
# --------------------------------------------------------------------------

with gr.Blocks(title="BUCKS Image Server") as demo:
    gr.Markdown("# BUCKS Image Server\nSelf-hosted image generation (FLUX + SDXL, no content filter)")

    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="Prompt",
                placeholder="Professional geopolitics news graphic...",
                lines=3,
            )
            model_choice = gr.Radio(
                choices=["flux", "sdxl"],
                value="flux",
                label="Model",
            )
            with gr.Row():
                width_input = gr.Slider(512, 1536, value=1024, step=64, label="Width")
                height_input = gr.Slider(512, 1536, value=1024, step=64, label="Height")
            with gr.Row():
                steps_input = gr.Slider(0, 50, value=0, step=1, label="Steps (0=auto)")
                seed_input = gr.Number(value=-1, label="Seed (-1=random)")
            generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column():
            output_image = gr.Image(label="Generated Image", type="pil")

    generate_btn.click(
        fn=generate_image,
        inputs=[prompt_input, model_choice, width_input, height_input, steps_input, seed_input],
        outputs=output_image,
    )

demo.launch()
