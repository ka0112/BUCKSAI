"""
BUCKS v2 - Autopilot (Autonomous Task Manager)
================================================
Agents that pick up tasks on their own without being asked.

Three autonomous loops:
─────────────────────────────────────────────────────
1. NEWS AUTOPILOT
   - News monitor finds a story →
   - Researcher verifies & gathers context →
   - Writer drafts a Chokepoint Analytics post →
   - Critic reviews for voice compliance →
   - Image generator creates a visual →
   - Sends to Telegram for final human approval

2. TRENDING AUTOPILOT
   - Periodically scans for trending geopolitics topics →
   - Analyst evaluates if it fits Chokepoint's niche →
   - If yes, full team writes a post →
   - Queued for approval

3. CONTENT CALENDAR
   - Maintains a posting schedule →
   - If no posts in 24h, proactively researches & drafts →
   - Suggests posts for different days/times
─────────────────────────────────────────────────────

All autopilot actions still require human approval via Telegram
before anything gets posted. The agents do the work; you make the call.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone, timedelta

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("bucks.autopilot")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
NEWS_CHAT_ID = os.getenv("NEWS_CHAT_ID", "")

# How often each autopilot runs (seconds)
NEWS_TEAM_INTERVAL = int(os.getenv("NEWS_TEAM_INTERVAL", "3600"))   # 1 hour
TRENDING_INTERVAL = int(os.getenv("TRENDING_INTERVAL", "7200"))     # 2 hours
CALENDAR_INTERVAL = int(os.getenv("CALENDAR_INTERVAL", "21600"))    # 6 hours


# --------------------------------------------------------------------------
# Shared Telegram helper
# --------------------------------------------------------------------------

def _send_autopilot_draft(draft: dict, source: str = "autopilot"):
    """Send an autopilot-generated draft to Telegram for approval."""
    if not TELEGRAM_BOT_TOKEN or not NEWS_CHAT_ID:
        logger.warning(f"[{source}] No Telegram config — draft lost")
        return

    source_emoji = {
        "news_team": "📰🤖",
        "trending": "🔥🤖",
        "calendar": "📅🤖",
    }.get(source, "🤖")

    text = (
        f"{source_emoji} *AUTOPILOT — {source.upper()}*\n\n"
        f"📰 *{draft.get('topic', 'Untitled')}*\n\n"
        f"📝 {draft.get('caption', '')}\n"
    )
    if draft.get("hashtags"):
        text += f"\n{draft['hashtags']}"
    if draft.get("sources"):
        sources = draft["sources"]
        if isinstance(sources, list):
            sources = ", ".join(sources)
        text += f"\n\n📎 Sources: {sources}"
    if draft.get("image_status"):
        text += f"\n\n🖼️ Image: {draft['image_status']}"
    if draft.get("review_notes"):
        text += f"\n\n🔎 Critic: {draft['review_notes']}"

    # Truncate if too long for Telegram
    if len(text) > 3800:
        text = text[:3800] + "\n\n... (truncated)"

    callback_data_approve = json.dumps({
        "action": "approve_post",
        "index": int(time.time()) % 100000,
        "source": source,
    })
    callback_data_reject = json.dumps({
        "action": "reject_post",
        "index": int(time.time()) % 100000,
    })

    keyboard = {
        "inline_keyboard": [[
            {"text": "✅ Approve & Post", "callback_data": callback_data_approve},
            {"text": "❌ Skip", "callback_data": callback_data_reject},
        ]]
    }

    # Send image if available
    if draft.get("image_bytes"):
        try:
            files = {"photo": ("post_image.jpg", draft["image_bytes"], "image/jpeg")}
            resp = requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                data={
                    "chat_id": NEWS_CHAT_ID,
                    "caption": text[:1024],  # Photo caption limit
                    "parse_mode": "Markdown",
                },
                files=files,
                timeout=30,
            )
            # Send the approve/reject buttons as a separate message
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                json={
                    "chat_id": NEWS_CHAT_ID,
                    "text": "👆 Approve this post?",
                    "reply_markup": keyboard,
                },
                timeout=15,
            )
            logger.info(f"[{source}] Sent draft with image: {draft.get('topic')}")
            return
        except Exception as e:
            logger.warning(f"[{source}] Failed to send image, sending text only: {e}")

    # Text-only fallback
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={
                "chat_id": NEWS_CHAT_ID,
                "text": text,
                "parse_mode": "Markdown",
                "reply_markup": keyboard,
            },
            timeout=15,
        )
        logger.info(f"[{source}] Sent text draft: {draft.get('topic')}")
    except Exception as e:
        logger.error(f"[{source}] Failed to send draft: {e}")


# --------------------------------------------------------------------------
# 1. News Team Autopilot
# --------------------------------------------------------------------------

def _news_team_process(news_items: list[dict]) -> list[dict]:
    """
    Process news items through the full agent team.
    Returns list of complete draft dicts ready for Telegram.
    """
    from team import run_team
    from team_providers import generate_news_image, TeamProviderError

    drafts = []

    for item in news_items[:3]:  # Process top 3 at a time
        topic = item.get("title", "")
        summary = item.get("summary", "")
        source = item.get("source", "")

        logger.info(f"[news_team] Processing: {topic}")

        # Run the team: Researcher → Writer → Critic
        try:
            result = run_team(
                f"Write a Chokepoint Analytics Instagram post about this news:\n"
                f"Headline: {topic}\n"
                f"Summary: {summary}\n"
                f"Source: {source}\n\n"
                f"Follow Chokepoint Analytics voice rules: 200-300 words, hedged language, "
                f"attribution, neutral verbs, two-source rule, end with closing line + question.",
                force_agents=["researcher", "writer", "critic"],
            )

            answer = result.get("answer", "")
            if not answer or len(answer) < 50:
                continue

            # Generate image
            image_bytes = None
            image_status = "No image"
            try:
                image_prompt = (
                    f"Professional news graphic for geopolitics post about {topic}. "
                    f"Clean modern design, dark moody tones, suitable for Instagram. "
                    f"No text overlay, abstract political/global imagery."
                )
                image_bytes = generate_news_image(image_prompt)
                image_status = f"Generated ({len(image_bytes)} bytes)"
            except TeamProviderError as e:
                image_status = f"Failed: {e}"
                logger.warning(f"[news_team] Image generation failed: {e}")

            # Extract critic notes if any
            review_notes = ""
            transcript = result.get("transcript", "")
            if "🔎" in transcript:
                # Find critic's contribution
                for line in transcript.split("\n"):
                    if "🔎" in line:
                        review_notes = line.split("]:", 1)[-1].strip()[:200]
                        break

            draft = {
                "topic": topic,
                "caption": answer,
                "hashtags": "#Geopolitics #ChokePointAnalytics #GlobalNews",
                "sources": [source],
                "image_bytes": image_bytes,
                "image_status": image_status,
                "review_notes": review_notes,
                "agents_used": result.get("agents_used", []),
            }
            drafts.append(draft)

        except Exception as e:
            logger.error(f"[news_team] Failed to process '{topic}': {e}")

    return drafts


# --------------------------------------------------------------------------
# 2. Trending Autopilot
# --------------------------------------------------------------------------

def _check_trending() -> list[dict]:
    """Scan for trending geopolitics topics and draft if relevant."""
    from team import run_team
    from team_providers import generate_news_image, TeamProviderError

    logger.info("[trending] Scanning for trending topics...")

    # Use the team to find trending topics
    try:
        result = run_team(
            "Search for the top 3 trending geopolitics, international trade, or "
            "foreign policy topics right now. For each, tell me:\n"
            "1. What's happening\n"
            "2. Why it matters for Chokepoint Analytics' audience\n"
            "3. Whether it's worth a post (yes/no with reason)\n\n"
            "Only include topics that are genuinely trending and newsworthy.",
            force_agents=["researcher", "analyst"],
        )

        analysis = result.get("answer", "")
        if not analysis:
            return []

        # Now have the writer draft posts for worthy topics
        draft_result = run_team(
            f"Based on this analysis of trending topics:\n\n{analysis}\n\n"
            f"Write Chokepoint Analytics Instagram posts ONLY for topics marked 'worth a post'. "
            f"Return each as a separate post. Follow voice rules: 200-300 words, hedged language, "
            f"attribution, neutral verbs, end with closing line + question.\n\n"
            f"Format each as:\n---\nTOPIC: ...\nPOST: ...\n---",
            force_agents=["writer", "critic"],
        )

        answer = draft_result.get("answer", "")
        if not answer:
            return []

        # Parse individual posts
        drafts = []
        sections = answer.split("---")
        for section in sections:
            section = section.strip()
            if not section or len(section) < 100:
                continue

            topic = "Trending"
            if "TOPIC:" in section:
                topic_line = section.split("TOPIC:", 1)[1].split("\n")[0].strip()
                if topic_line:
                    topic = topic_line

            caption = section
            if "POST:" in section:
                caption = section.split("POST:", 1)[1].strip()

            # Generate image
            image_bytes = None
            try:
                image_bytes = generate_news_image(
                    f"Professional geopolitics news graphic about {topic}. "
                    f"Instagram format, clean design, dark moody tones."
                )
            except TeamProviderError:
                pass

            drafts.append({
                "topic": f"[TRENDING] {topic}",
                "caption": caption,
                "hashtags": "#Geopolitics #Trending #ChokePointAnalytics",
                "sources": ["trending analysis"],
                "image_bytes": image_bytes,
                "image_status": f"{'Generated' if image_bytes else 'None'}",
            })

        return drafts[:2]  # Max 2 trending posts per cycle

    except Exception as e:
        logger.error(f"[trending] Failed: {e}")
        return []


# --------------------------------------------------------------------------
# 3. Content Calendar Autopilot
# --------------------------------------------------------------------------

def _check_content_calendar() -> list[dict]:
    """
    If no posts in the last 24 hours, proactively suggest content.
    """
    from memory import Memory
    from team import run_team
    from team_providers import generate_news_image, TeamProviderError

    mem = Memory()

    # Check when the last post was
    last_post_time = mem.get_preference("last_post_timestamp")
    if last_post_time:
        try:
            last_dt = datetime.fromisoformat(last_post_time)
            hours_since = (datetime.now(timezone.utc) - last_dt).total_seconds() / 3600
            if hours_since < 20:  # Less than 20 hours since last post
                logger.info(f"[calendar] Last post was {hours_since:.1f}h ago, no action needed")
                return []
        except (ValueError, TypeError):
            pass

    logger.info("[calendar] No recent posts detected, generating proactive content...")

    try:
        result = run_team(
            "It's been a while since Chokepoint Analytics posted. "
            "Find the most important current geopolitics or international trade story "
            "that hasn't been covered recently and write a post about it. "
            "Pick something that's genuinely significant, not just filler.\n\n"
            "Follow Chokepoint Analytics voice rules: 200-300 words, hedged language, "
            "attribution, neutral verbs, two-source rule.",
            force_agents=["researcher", "writer", "critic"],
        )

        answer = result.get("answer", "")
        if not answer or len(answer) < 100:
            return []

        image_bytes = None
        try:
            image_bytes = generate_news_image(
                "Professional geopolitics news graphic. Instagram format, "
                "clean design, dark moody analytical tones."
            )
        except TeamProviderError:
            pass

        return [{
            "topic": "[CALENDAR] Suggested post",
            "caption": answer,
            "hashtags": "#Geopolitics #ChokePointAnalytics",
            "sources": result.get("search_results", "")[:200] if result.get("search_results") else [],
            "image_bytes": image_bytes,
            "image_status": f"{'Generated' if image_bytes else 'None'}",
        }]

    except Exception as e:
        logger.error(f"[calendar] Failed: {e}")
        return []


# --------------------------------------------------------------------------
# Main autopilot loops
# --------------------------------------------------------------------------

def run_news_team_cycle():
    """
    Enhanced news check: gather news → team processes → send with images.
    This replaces the basic news_monitor for the team version.
    """
    from news_monitor import _gather_news, _mark_seen, _hash_headline

    logger.info("[news_team] Starting enhanced news cycle...")
    items = _gather_news()
    if not items:
        logger.info("[news_team] No new items.")
        return

    # Only process the most relevant items (up to 5)
    items = items[:5]

    drafts = _news_team_process(items)
    for draft in drafts:
        _send_autopilot_draft(draft, source="news_team")

    # Mark all as seen
    for item in items:
        _mark_seen(_hash_headline(item["title"]))


def run_trending_cycle():
    """Check for trending topics and draft posts."""
    drafts = _check_trending()
    for draft in drafts:
        _send_autopilot_draft(draft, source="trending")


def run_calendar_cycle():
    """Check if we need to suggest content."""
    drafts = _check_content_calendar()
    for draft in drafts:
        _send_autopilot_draft(draft, source="calendar")


def autopilot_loop():
    """
    Main autopilot daemon. Runs all three autonomous loops on their own schedules.
    """
    logger.info("🤖 Autopilot starting...")
    logger.info(f"  News team: every {NEWS_TEAM_INTERVAL}s")
    logger.info(f"  Trending:  every {TRENDING_INTERVAL}s")
    logger.info(f"  Calendar:  every {CALENDAR_INTERVAL}s")

    last_news = 0
    last_trending = 0
    last_calendar = 0

    while True:
        now = time.time()

        # News team cycle
        if now - last_news >= NEWS_TEAM_INTERVAL:
            try:
                run_news_team_cycle()
            except Exception as e:
                logger.exception(f"[news_team] cycle failed: {e}")
            last_news = now

        # Trending cycle
        if now - last_trending >= TRENDING_INTERVAL:
            try:
                run_trending_cycle()
            except Exception as e:
                logger.exception(f"[trending] cycle failed: {e}")
            last_trending = now

        # Content calendar cycle
        if now - last_calendar >= CALENDAR_INTERVAL:
            try:
                run_calendar_cycle()
            except Exception as e:
                logger.exception(f"[calendar] cycle failed: {e}")
            last_calendar = now

        # Sleep 60s between checks
        time.sleep(60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    autopilot_loop()
