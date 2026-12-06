"""
BUCKS v2 - Instagram Publishing
=================================
Instagram Business Login API (no Facebook Page needed).
Scopes: instagram_business_basic + instagram_business_content_publish

Two-step process:
1. Create a media container (image URL + caption)
2. Publish the container

For image posts, the image must be publicly accessible via URL.
We upload to a free image host (imgbb) first, then pass the URL to Instagram.
"""

import io
import logging
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("bucks.instagram")

INSTAGRAM_ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN")
INSTAGRAM_USER_ID = os.getenv("INSTAGRAM_USER_ID")
IMGBB_API_KEY = os.getenv("IMGBB_API_KEY")  # free image hosting for IG

GRAPH_API_BASE = "https://graph.instagram.com/v21.0"


class InstagramError(Exception):
    pass


def _upload_image_to_host(image_bytes: bytes) -> str:
    """
    Upload image bytes to a public image host and return the URL.
    Uses imgbb.com (free tier: 32MB, no expiry).
    Falls back to file.io if imgbb fails.
    """
    import base64

    # Try imgbb first
    if IMGBB_API_KEY:
        try:
            b64 = base64.b64encode(image_bytes).decode()
            resp = requests.post(
                "https://api.imgbb.com/1/upload",
                data={"key": IMGBB_API_KEY, "image": b64},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("success"):
                url = data["data"]["url"]
                logger.info(f"Image uploaded to imgbb: {url}")
                return url
        except Exception as e:
            logger.warning(f"imgbb upload failed: {e}")

    # Fallback: file.io (temporary, 14 day expiry)
    try:
        resp = requests.post(
            "https://file.io",
            files={"file": ("post.jpg", io.BytesIO(image_bytes), "image/jpeg")},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("success"):
            url = data["link"]
            logger.info(f"Image uploaded to file.io: {url}")
            return url
    except Exception as e:
        logger.warning(f"file.io upload failed: {e}")

    raise InstagramError(
        "Could not upload image to any host. "
        "Set IMGBB_API_KEY (free at imgbb.com) for reliable uploads."
    )


def publish_to_instagram(caption: str, image_bytes: bytes | None = None,
                          image_url: str | None = None) -> str:
    """
    Publish a post to Instagram.

    Args:
        caption: Post caption with hashtags
        image_bytes: Raw image bytes (will be uploaded to get a URL)
        image_url: Direct URL to a publicly accessible image

    Returns:
        Status string with the post ID or error message
    """
    if not INSTAGRAM_ACCESS_TOKEN:
        raise InstagramError(
            "INSTAGRAM_ACCESS_TOKEN not set. "
            "Complete the Instagram Business Login OAuth flow first."
        )
    if not INSTAGRAM_USER_ID:
        raise InstagramError(
            "INSTAGRAM_USER_ID not set. "
            "Get your Instagram user ID from the API after OAuth."
        )

    # Get a public URL for the image
    if not image_url and image_bytes:
        image_url = _upload_image_to_host(image_bytes)
    elif not image_url and not image_bytes:
        raise InstagramError("Either image_bytes or image_url is required.")

    # Step 1: Create media container
    logger.info("Creating Instagram media container...")
    container_resp = requests.post(
        f"{GRAPH_API_BASE}/{INSTAGRAM_USER_ID}/media",
        data={
            "image_url": image_url,
            "caption": caption,
            "access_token": INSTAGRAM_ACCESS_TOKEN,
        },
        timeout=30,
    )

    if container_resp.status_code != 200:
        error = container_resp.json().get("error", {})
        raise InstagramError(
            f"Container creation failed: {error.get('message', container_resp.text)}"
        )

    container_id = container_resp.json().get("id")
    if not container_id:
        raise InstagramError("No container ID returned from Instagram API.")

    logger.info(f"Container created: {container_id}")

    # Step 2: Wait for container to be ready (Instagram processes the image)
    for attempt in range(10):
        status_resp = requests.get(
            f"{GRAPH_API_BASE}/{container_id}",
            params={
                "fields": "status_code",
                "access_token": INSTAGRAM_ACCESS_TOKEN,
            },
            timeout=15,
        )
        status = status_resp.json().get("status_code", "")
        if status == "FINISHED":
            break
        if status == "ERROR":
            raise InstagramError("Instagram rejected the image. Check format/size.")
        logger.info(f"Container status: {status}, waiting... (attempt {attempt + 1})")
        time.sleep(3)
    else:
        raise InstagramError("Container processing timed out after 30s.")

    # Step 3: Publish the container
    logger.info("Publishing to Instagram...")
    publish_resp = requests.post(
        f"{GRAPH_API_BASE}/{INSTAGRAM_USER_ID}/media_publish",
        data={
            "creation_id": container_id,
            "access_token": INSTAGRAM_ACCESS_TOKEN,
        },
        timeout=30,
    )

    if publish_resp.status_code != 200:
        error = publish_resp.json().get("error", {})
        raise InstagramError(
            f"Publish failed: {error.get('message', publish_resp.text)}"
        )

    post_id = publish_resp.json().get("id")
    logger.info(f"Published to Instagram! Post ID: {post_id}")
    return f"Published! Post ID: {post_id}"


def get_instagram_auth_url(app_id: str, redirect_uri: str) -> str:
    """
    Generate the Instagram Business Login OAuth URL.
    The user visits this, grants permissions, and gets redirected with a code.
    """
    return (
        f"https://www.instagram.com/oauth/authorize"
        f"?enable_fb_login=0"
        f"&force_authentication=1"
        f"&client_id={app_id}"
        f"&redirect_uri={redirect_uri}"
        f"&response_type=code"
        f"&scope=instagram_business_basic,instagram_business_content_publish"
    )


def exchange_code_for_token(app_id: str, app_secret: str,
                              code: str, redirect_uri: str) -> dict:
    """
    Exchange the OAuth code for a short-lived access token,
    then exchange that for a long-lived token (60 days).
    """
    # Short-lived token
    resp = requests.post(
        "https://api.instagram.com/oauth/access_token",
        data={
            "client_id": app_id,
            "client_secret": app_secret,
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
            "code": code,
        },
        timeout=15,
    )
    resp.raise_for_status()
    short_token = resp.json()["access_token"]
    user_id = resp.json()["user_id"]

    # Long-lived token
    resp = requests.get(
        "https://graph.instagram.com/access_token",
        params={
            "grant_type": "ig_exchange_token",
            "client_secret": app_secret,
            "access_token": short_token,
        },
        timeout=15,
    )
    resp.raise_for_status()
    long_token = resp.json()["access_token"]
    expires_in = resp.json().get("expires_in", 5184000)  # ~60 days

    return {
        "access_token": long_token,
        "user_id": user_id,
        "expires_in": expires_in,
    }
