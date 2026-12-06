# BUCKS v2 — Deployment Guide

## Architecture

```
┌──────────────────────────────────────────────────────┐
│  Render (Free Web Service)                            │
│  ┌──────────────┐  ┌───────────┐  ┌───────────┐      │
│  │ telegram_bot  │  │ sports_bot│  │news_monitor│     │
│  │ (webhook)     │  │ (loop)    │  │ (loop)     │     │
│  └──────┬───────┘  └─────┬─────┘  └─────┬─────┘      │
│         │                │               │            │
│         ▼                ▼               ▼            │
│  ┌──────────────────────────────────────────────────┐ │
│  │          agent.py (tool-calling loop)             │ │
│  │  agent_memory.py (long-term learning)            │ │
│  │  providers.py (Gemma→OpenRouter→HuggingFace)     │ │
│  │  memory.py (Turso DB)                            │ │
│  └──────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────┘
         │                 │                    │
         ▼                 ▼                    ▼
   Telegram API     Turso (libSQL)     HuggingFace Space
   Instagram API    (Persistent DB)    (Self-hosted FLUX/SDXL)
   Sofascore API
```

## Step-by-Step Setup

### 1. Get API Keys

#### Telegram Bot
1. Message `@BotFather` on Telegram
2. Send `/newbot`, follow the prompts
3. Copy the bot token → `TELEGRAM_BOT_TOKEN`
4. Message your bot, then visit `https://api.telegram.org/bot<TOKEN>/getUpdates`
5. Find your `chat.id` → `TELEGRAM_ALLOWED_USER_IDS` and `NEWS_CHAT_ID`

#### Google AI Studio (Primary AI - Free)
1. Go to https://aistudio.google.com/apikey
2. Create an API key → `GOOGLE_AI_API_KEY`
3. Free tier: ~30 RPM, ~14,400 RPD, 15K TPM

#### OpenRouter (Fallback AI - Free)
1. Go to https://openrouter.ai/keys
2. Create an API key → `OPENROUTER_API_KEY`
3. Free models available (Gemma 4 26B)

#### HuggingFace (Last Resort Fallback - Free)
1. Go to https://huggingface.co/settings/tokens
2. Create a token → `HUGGINGFACE_API_KEY`

#### Groq (Voice + Writer Agent - Free)
1. Go to https://console.groq.com/keys
2. Create key → `GROQ_API_KEY`
3. Used for Whisper speech-to-text + Writer agent in team mode

#### SambaNova (Team Coder Agent - Free)
1. Go to https://cloud.sambanova.ai
2. Sign up and create API key → `SAMBANOVA_API_KEY`
3. Free: 20 RPM, 200K tokens/day — powers DeepSeek-V3.1 for coding tasks

#### Cerebras (Team Analyst Fallback - Free Trial)
1. Go to https://cloud.cerebras.ai
2. Sign up → `CEREBRAS_API_KEY`
3. $5 trial credit — ultra-fast inference for Qwen 3.8 27B

#### Turso Database (Free)
1. Install: `curl -sSfL https://get.tur.so/install.sh | bash`
2. `turso auth signup`
3. `turso db create bucks`
4. `turso db show bucks --url` → `TURSO_DATABASE_URL`
5. `turso db tokens create bucks` → `TURSO_AUTH_TOKEN`

#### Instagram (Business Login)
1. Go to https://developers.facebook.com/apps/
2. Create a new app → "Other" → "Business"
3. Add "Instagram" product
4. Under "Instagram > Business Login":
   - Add `instagram_business_basic` and `instagram_business_content_publish` scopes
5. Set a redirect URI (can be your Render URL + `/auth/instagram/callback`)
6. Use the OAuth URL to authorize your Instagram account
7. Exchange the code for a long-lived token (see `instagram.py` helper functions)
8. Set `INSTAGRAM_ACCESS_TOKEN`, `INSTAGRAM_USER_ID`, `INSTAGRAM_APP_ID`, `INSTAGRAM_APP_SECRET`

#### imgbb (Free Image Hosting for Instagram)
1. Go to https://api.imgbb.com/
2. Sign up and get API key → `IMGBB_API_KEY`
3. Free tier: 32MB per image, no expiry

#### Tavily (Optional Search Fallback)
1. Go to https://tavily.com
2. Sign up → `TAVILY_API_KEY`
3. Free: 1000 credits/month

### 2. Deploy to Render

#### Option A: Deploy from GitHub
1. Push the code to a GitHub repo
2. Go to https://dashboard.render.com
3. New → Web Service → Connect your repo
4. Settings:
   - **Runtime**: Docker
   - **Instance Type**: Free
   - **Health Check Path**: leave empty (Telegram webhook handles it)
5. Add all environment variables from `.env.example`
6. Deploy!

#### Option B: Deploy with render.yaml
Create `render.yaml` in your repo root:
```yaml
services:
  - type: web
    name: bucks-v2
    runtime: docker
    plan: free
    envVars:
      - key: TELEGRAM_BOT_TOKEN
        sync: false
      - key: GOOGLE_AI_API_KEY
        sync: false
      # ... add all vars from env.example
```

### 3. Set Telegram Webhook

After deploying, set the webhook URL:
```bash
curl "https://api.telegram.org/bot<TOKEN>/setWebhook?url=https://your-app.onrender.com/telegram-webhook"
```

Verify:
```bash
curl "https://api.telegram.org/bot<TOKEN>/getWebhookInfo"
```

### 4. Keep-Alive (Render Free Tier Spins Down)

Render's free tier sleeps after 15 minutes of inactivity.
Use cron-job.org to ping your app every 5-10 minutes:

1. Go to https://cron-job.org
2. Create a free account
3. New cron job:
   - **URL**: `https://your-app.onrender.com/telegram-webhook` (POST, empty body is fine — Telegram webhook handler ignores bad data gracefully)
   - **Schedule**: Every 5 minutes
   - **Execution timeout**: 30 seconds

This keeps the free instance awake.

### 5. Refresh Instagram Token

Instagram long-lived tokens expire after 60 days.
Set a reminder to refresh before expiry:

```bash
curl "https://graph.instagram.com/refresh_access_token?grant_type=ig_refresh_token&access_token=<CURRENT_TOKEN>"
```

Update the `INSTAGRAM_ACCESS_TOKEN` env var on Render after refreshing.

### 6. Deploy Self-Hosted Image Generation (HuggingFace Space)

This gives you uncensored FLUX + SDXL image generation as the top-priority provider.

1. Go to https://huggingface.co/spaces and click "Create new Space"
2. Settings:
   - **Name**: `bucks-image-server`
   - **SDK**: Gradio
   - **Hardware**: ZeroGPU (free tier = 5 min GPU/day; PRO at $9/mo = 40 min/day)
   - **Visibility**: Private (recommended)
3. Upload the files from `hf_image_space/`:
   - `app.py`
   - `requirements.txt`
   - `README.md`
4. Wait for the Space to build (first build downloads models, takes ~5 min)
5. Once running, your Space URL is: `https://<username>-bucks-image-server.hf.space`
6. Set environment variables on Render:
   - `HF_IMAGE_SPACE_URL` = your Space URL
   - `HF_IMAGE_SPACE_TOKEN` = your HuggingFace token (needs read access)

**How it works**: The Space runs the Gradio app on a CPU 24/7. When an image request comes in, ZeroGPU allocates an NVIDIA RTX Pro 6000 Blackwell (48GB VRAM) for 30-45 seconds to generate the image, then releases it. No content filter — `safety_checker=None`.

**Fallback chain**: Self-hosted HF Space → Together AI FLUX → Pollinations → HuggingFace API → Cloudflare Workers AI

### 7. Agent Memory (Automatic)

Agent memory is built in and requires no extra setup — it uses the same Turso database.

The agent automatically:
- **Learns from feedback**: Tracks which posts you approve/reject to improve drafts over time
- **Remembers conversations**: Summarizes past conversations for context
- **Tracks entities**: Builds knowledge about people, countries, orgs you discuss
- **Stores facts**: Remembers things you teach it ("always use this hashtag format")

Commands:
- `/memory` — View memory stats (approval rate, learned facts, tracked entities)
- In chat, say "remember that..." — Agent stores it as a learned fact
- In chat, say "what do you know about X?" — Agent recalls from memory

## File Overview

| File | Purpose |
|------|---------|
| `telegram_bot.py` | Main Telegram bot with agent loop and approval flow |
| `agent.py` | Tool-calling agent loop (web search, notes, post drafting, memory) |
| `agent_memory.py` | Long-term agent memory (episodic, semantic, feedback, entity) |
| `providers.py` | AI model providers (Google AI → OpenRouter → HuggingFace) |
| `memory.py` | Turso/SQLite persistence (conversations, notes, projects) |
| `team.py` | Multi-model agent team orchestration (group chat) |
| `team_providers.py` | Provider layer for team (8 providers, role mapping, image gen) |
| `autopilot.py` | Autonomous task manager (news team, trending, content calendar) |
| `persona.py` | Jarvis-type system prompt |
| `instagram.py` | Instagram Business Login API publishing |
| `news_monitor.py` | Background news monitoring and post drafting |
| `sports_bot.py` | Background sports score monitoring |
| `sports_watchlist.py` | Sports teams/players/events config |
| `sofascore_client.py` | Sofascore unofficial API client |
| `mindmap.py` | Mind map generation |
| `intent.py` | Regex-based intent detection |
| `hf_image_space/` | Self-hosted FLUX/SDXL image gen (deploy to HF Spaces) |
| `start.sh` | Process launcher |
| `Dockerfile` | Container build |

## Troubleshooting

**Bot not responding?**
- Check Render logs for errors
- Verify webhook: `curl https://api.telegram.org/bot<TOKEN>/getWebhookInfo`
- Check `TELEGRAM_ALLOWED_USER_IDS` includes your Telegram user ID

**AI responses failing?**
- Check `GOOGLE_AI_API_KEY` is valid at https://aistudio.google.com
- Check Render logs for specific provider errors
- The fallback chain is: Google AI → OpenRouter → HuggingFace

**Instagram posting fails?**
- Token may have expired (60-day limit) — refresh it
- Check `INSTAGRAM_USER_ID` is correct
- Ensure app has `instagram_business_content_publish` scope
- Image must be JPEG/PNG, 8MB max, 1:1 or 4:5 or 1.91:1 aspect ratio

**News monitor not sending drafts?**
- Ensure `NEWS_CHAT_ID` is set to your Telegram chat ID
- Check Render logs for RSS/search errors
- DuckDuckGo may rate-limit — Tavily fallback helps

**Sports bot not working?**
- Sofascore may block requests — `curl_cffi` with Chrome impersonation handles this
- Check `sports_watchlist.py` for your teams

## Security Reminders

⚠️ **IMPORTANT**: If you have the old BUCKS repo on GitHub:
1. **Rotate ALL keys** that were ever in the git history (Groq, HF, Cloudflare, Turso)
2. Check if the repo is public — if so, make it private or delete it
3. Never commit `.env` — the `.gitignore` now blocks it
4. Use Render's environment variable settings for all secrets
