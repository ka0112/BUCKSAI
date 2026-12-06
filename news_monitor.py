"""
BUCKS v2 - News Monitor
=========================
Background service that checks for breaking geopolitics/marketing news
on a schedule and drafts posts for Telegram approval.

Runs as a separate async loop alongside the Telegram bot.
Uses web search (DuckDuckGo primary, Tavily fallback) and RSS feeds.
"""

import asyncio
import hashlib
import logging
import os
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

from memory import Memory
from providers import chat_completion, AllProvidersFailedError

load_dotenv()

logger = logging.getLogger("bucks.news_monitor")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
NEWS_CHAT_ID = os.getenv("NEWS_CHAT_ID")  # Chat ID to send news drafts to
CHECK_INTERVAL = int(os.getenv("NEWS_CHECK_INTERVAL", "1800"))  # 30 min default

# RSS feeds for geopolitics and marketing news
RSS_FEEDS = [
    # Geopolitics
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://feeds.reuters.com/reuters/worldNews",
    # Marketing / Business
    "https://feeds.feedburner.com/marketingland",
    "https://feeds.feedburner.com/SearchEngineLand",
    "https://www.adweek.com/feed/",
    # Trade / Economics
    "https://feeds.ft.com/rss/world",
]

# Telegram channels to monitor (via web search)
TELEGRAM_CHANNELS = [
    "geopolitics_live",
    "worldnewstoday",
]

# Topics to search for
SEARCH_TOPICS = [
    "breaking geopolitics news today",
    "international trade war tariffs sanctions today",
    "global marketing industry news today",
    "BRICS economic alliance news",
    "NATO military alliance news today",
    "Middle East conflict news today",
    "US China relations news today",
    "India foreign policy news today",
]

# Post drafting system prompt (Chokepoint Analytics voice)
DRAFTING_PROMPT = """You are the content writer for Chokepoint Analytics, an Instagram/X page about geopolitics and marketing.

VOICE AND STYLE (based on competitor analysis):
- 200-300 words, narrative sourced writing
- Hedged language: "reportedly", "according to", "sources indicate"
- Attribution always: name the source (Reuters, AP, official statement)
- Neutral verbs: "stated", "announced", "reported" — NOT "slammed", "destroyed", "obliterated"
- End with a short closing line + thought-provoking question
- No predictions or speculation
- Distinguish confirmed/reported/claimed
- Two-independent-source rule: if only one source, say "according to [source]"

FORMAT:
Return a JSON object with these fields:
{
    "worth_posting": true/false,
    "topic": "Brief topic title",
    "caption": "The full Instagram/X caption text",
    "hashtags": "#relevant #hashtags",
    "image_prompt": "Description for finding/generating a relevant image",
    "urgency": "breaking/important/routine",
    "sources": ["source1", "source2"]
}

If the news is not significant enough for Chokepoint Analytics, set worth_posting to false.
Focus on: geopolitical shifts, trade wars, sanctions, military conflicts, major economic policy changes, significant marketing industry shifts.
Skip: celebrity gossip, sports (separate bot handles that), local news, minor policy tweaks."""

mem = Memory()


def _fetch_rss(url: str, timeout: int = 10) -> list[dict]:
    """Fetch and parse an RSS feed. Returns list of {title, link, summary}."""
    try:
        import xml.etree.ElementTree as ET
        resp = requests.get(url, timeout=timeout, headers={
            "User-Agent": "BUCKS-NewsBot/2.0"
        })
        resp.raise_for_status()
        root = ET.fromstring(resp.content)

        items = []
        # Handle both RSS 2.0 and Atom
        for item in root.iter("item"):
            title = item.findtext("title", "")
            link = item.findtext("link", "")
            desc = item.findtext("description", "")
            pub_date = item.findtext("pubDate", "")
            items.append({
                "title": title.strip(),
                "link": link.strip(),
                "summary": desc[:300].strip(),
                "pub_date": pub_date,
                "source": url.split("/")[2],
            })

        # Also check Atom entries
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.iter("{http://www.w3.org/2005/Atom}entry"):
            title = entry.findtext("{http://www.w3.org/2005/Atom}title", "")
            link_el = entry.find("{http://www.w3.org/2005/Atom}link")
            link = link_el.get("href", "") if link_el is not None else ""
            summary = entry.findtext("{http://www.w3.org/2005/Atom}summary", "")
            items.append({
                "title": title.strip(),
                "link": link.strip(),
                "summary": summary[:300].strip(),
                "source": url.split("/")[2],
            })

        return items[:10]  # Latest 10 per feed
    except Exception as e:
        logger.debug(f"RSS fetch failed for {url}: {e}")
        return []


def _web_search(query: str) -> list[dict]:
    """Search using DuckDuckGo, fallback to Tavily."""
    # DuckDuckGo
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddg:
            results = list(ddg.text(query, max_results=5))
            return [
                {"title": r.get("title", ""), "link": r.get("href", ""),
                 "summary": r.get("body", ""), "source": "DuckDuckGo"}
                for r in results
            ]
    except Exception as e:
        logger.debug(f"DDG search failed: {e}")

    # Tavily fallback
    tavily_key = os.getenv("TAVILY_API_KEY")
    if tavily_key:
        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={"api_key": tavily_key, "query": query, "max_results": 5},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            return [
                {"title": r.get("title", ""), "link": r.get("url", ""),
                 "summary": r.get("content", ""), "source": "Tavily"}
                for r in data.get("results", [])
            ]
        except Exception as e:
            logger.debug(f"Tavily search failed: {e}")

    return []


def _hash_headline(title: str) -> str:
    """Create a stable hash for deduplication."""
    return hashlib.md5(title.lower().strip().encode()).hexdigest()[:12]


def _is_already_seen(headline_hash: str) -> bool:
    """Check if we already processed this headline."""
    existing = mem.get_preference(f"news_seen_{headline_hash}")
    return existing is not None


def _mark_seen(headline_hash: str):
    """Mark a headline as processed."""
    mem.set_preference(f"news_seen_{headline_hash}", str(int(time.time())))


def _gather_news() -> list[dict]:
    """Gather fresh news from all sources."""
    all_items = []

    # RSS feeds
    for feed_url in RSS_FEEDS:
        items = _fetch_rss(feed_url)
        all_items.extend(items)

    # Web search for specific topics
    for topic in SEARCH_TOPICS[:4]:  # Limit to avoid rate limits
        items = _web_search(topic)
        all_items.extend(items)

    # Deduplicate by headline
    seen_hashes = set()
    unique = []
    for item in all_items:
        h = _hash_headline(item["title"])
        if h not in seen_hashes and not _is_already_seen(h):
            seen_hashes.add(h)
            unique.append(item)

    logger.info(f"Gathered {len(all_items)} items, {len(unique)} new unique")
    return unique


def _evaluate_and_draft(items: list[dict]) -> list[dict]:
    """
    Send news items to the LLM to evaluate newsworthiness
    and draft posts for worthy items.
    """
    if not items:
        return []

    # Batch items into groups of 5 for efficiency
    drafts = []
    for i in range(0, len(items), 5):
        batch = items[i:i + 5]
        headlines = "\n".join(
            f"- [{item['source']}] {item['title']}: {item['summary']}"
            for item in batch
        )

        messages = [
            {"role": "system", "content": DRAFTING_PROMPT},
            {"role": "user", "content": (
                f"Evaluate these news items for Chokepoint Analytics. "
                f"For each one worth posting, return a JSON object. "
                f"Return a JSON array of objects (even if just one). "
                f"Empty array [] if none are worth posting.\n\n"
                f"News items:\n{headlines}"
            )},
        ]

        try:
            result = chat_completion(messages)
            content = result.get("content", "")

            # Parse JSON from response
            import json
            # Try to find JSON array in response
            start = content.find("[")
            end = content.rfind("]") + 1
            if start >= 0 and end > start:
                parsed = json.loads(content[start:end])
                for draft in parsed:
                    if draft.get("worth_posting", False):
                        drafts.append(draft)
            else:
                # Try single object
                start = content.find("{")
                end = content.rfind("}") + 1
                if start >= 0 and end > start:
                    draft = json.loads(content[start:end])
                    if draft.get("worth_posting", False):
                        drafts.append(draft)

        except (json.JSONDecodeError, AllProvidersFailedError) as e:
            logger.warning(f"Draft generation failed for batch: {e}")
            continue

    # Mark all items as seen regardless of whether they were drafted
    for item in items:
        _mark_seen(_hash_headline(item["title"]))

    return drafts


def _send_draft_to_telegram(draft: dict):
    """Send a drafted post to Telegram for approval."""
    if not TELEGRAM_BOT_TOKEN or not NEWS_CHAT_ID:
        logger.warning("TELEGRAM_BOT_TOKEN or NEWS_CHAT_ID not set, saving draft as note")
        mem.save_note(
            f"News Draft: {draft.get('topic', 'Untitled')}",
            f"Caption:\n{draft.get('caption', '')}\n\n"
            f"Hashtags: {draft.get('hashtags', '')}\n"
            f"Image: {draft.get('image_prompt', '')}\n"
            f"Sources: {', '.join(draft.get('sources', []))}\n"
            f"Urgency: {draft.get('urgency', 'routine')}",
        )
        return

    import json

    urgency_emoji = {
        "breaking": "🚨",
        "important": "⚠️",
        "routine": "📰",
    }.get(draft.get("urgency", "routine"), "📰")

    text = (
        f"{urgency_emoji} **NEWS DRAFT for Chokepoint Analytics**\n\n"
        f"📰 Topic: {draft.get('topic', 'Untitled')}\n"
        f"🔥 Urgency: {draft.get('urgency', 'routine')}\n\n"
        f"📝 Caption:\n{draft.get('caption', '')}\n"
    )
    if draft.get("hashtags"):
        text += f"\n{draft['hashtags']}"
    if draft.get("sources"):
        text += f"\n\n📎 Sources: {', '.join(draft['sources'])}"
    if draft.get("image_prompt"):
        text += f"\n\n🖼️ Image suggestion: {draft['image_prompt']}"

    callback_approve = json.dumps({
        "action": "approve_post",
        "index": int(time.time()) % 100000,  # Unique-ish index
    })
    callback_reject = json.dumps({
        "action": "reject_post",
        "index": int(time.time()) % 100000,
    })

    keyboard = {
        "inline_keyboard": [[
            {"text": "✅ Approve & Post", "callback_data": callback_approve},
            {"text": "❌ Skip", "callback_data": callback_reject},
        ]]
    }

    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={
                "chat_id": NEWS_CHAT_ID,
                "text": text,
                "parse_mode": "Markdown",
                "reply_markup": keyboard,
            },
            timeout=15,
        )
        resp.raise_for_status()
        logger.info(f"Sent news draft to Telegram: {draft.get('topic')}")
    except Exception as e:
        logger.error(f"Failed to send draft to Telegram: {e}")
        # Save as note as fallback
        mem.save_note(
            f"News Draft (unsent): {draft.get('topic', 'Untitled')}",
            draft.get("caption", ""),
        )


def run_news_check():
    """Run one cycle of news checking."""
    logger.info("Running news check...")

    items = _gather_news()
    if not items:
        logger.info("No new items found.")
        return

    drafts = _evaluate_and_draft(items)
    logger.info(f"Generated {len(drafts)} post drafts from {len(items)} items")

    for draft in drafts:
        _send_draft_to_telegram(draft)


def news_monitor_loop():
    """
    Main loop for the news monitor.
    Runs as a blocking loop in its own process/thread.
    """
    logger.info(f"News monitor starting. Check interval: {CHECK_INTERVAL}s")

    while True:
        try:
            run_news_check()
        except Exception as e:
            logger.exception(f"News check cycle failed: {e}")

        logger.info(f"Next check in {CHECK_INTERVAL}s")
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    news_monitor_loop()
