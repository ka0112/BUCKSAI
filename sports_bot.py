"""
BUCKS Sports Bot
==================
A fourth always-running process (alongside telegram_bot.py, task_worker.py,
and Streamlit) that watches for sports developments and drafts ready-to-post
X.com tweets in your established style - numbered emoji takeaways, crisp
sub-280-character tweets, hashtags, fan-analytical voice, Real Madrid/RCB
bias where relevant.

IMPORTANT - what this does NOT do:
- It does not post to X itself. There's no Twitter/X API integration in
  BUCKS - that's a separate piece of work (X Developer App + OAuth) if you
  want it later. Every draft lands in your Telegram DMs and as a Note for
  you to review and post yourself.
- Live tweets are "periodic live updates", not kick-by-kick commentary.
  This polls every 10-30 minutes, not continuously, so a "live" tweet
  reflects whatever changed since the last poll (could be one goal, could
  be three), not a real-time feed.

Cadence: every 30 minutes normally, every 10 minutes if any tracked match
is currently live (checked at the end of each cycle).

State (which events/topics have already been tweeted about) is stored in
the shared Memory DB under the "sports_bot_state" preference, so it
survives restarts and redeploys the same way everything else in BUCKS does.
"""

import asyncio
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

from memory import Memory
from providers import AllProvidersFailedError, generate_text
from sofascore_client import get_live_events
from sports_watchlist import F1_TOPICS, SEARCH_ONLY_TOPICS, SOFASCORE_WATCH

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bucks.sports_bot")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_ALLOWED_USER_IDS = os.getenv("TELEGRAM_ALLOWED_USER_IDS", "")

NORMAL_INTERVAL_MIN = 30
LIVE_INTERVAL_MIN = 10
STATE_MAX_AGE_HOURS = 36  # stop tracking events/topics older than this

mem = Memory()

SPORTS_PROJECT_NAME = "Sports Tweets"

SPORTS_SYSTEM_PROMPT = (
    "You write sports tweets/threads for a personal X.com sports-analysis page. "
    "Match this exact house style:\n"
    "- Crisp and punchy. Every individual tweet MUST be under 280 characters, no exceptions.\n"
    "- Use structured numbered takeaways with emoji number markers (1\ufe0f\u20e3 2\ufe0f\u20e3 3\ufe0f\u20e3) for threads.\n"
    "- Use relevant emojis throughout, but don't overdo it.\n"
    "- End with 3-6 relevant, authentic hashtags (team names, competition, player names).\n"
    "- For Real Madrid and RCB (Royal Challengers Bengaluru) specifically, write with genuine "
    "fan energy and first-person plural ('we', 'our') - the user supports both clubs. For every "
    "other team, stay neutral and analytical, third person.\n"
    "- Cite specific numbers, player names, and concrete details - never vague filler.\n"
    "- Output ONLY the tweet text (or, for threads, each tweet separated by a line containing "
    "exactly '---'). No preamble, no explanation, no markdown code fences."
)


# --------------------------------------------------------------------------
# State (dedup so the same event/topic doesn't get tweeted every cycle)
# --------------------------------------------------------------------------

def _load_state() -> dict:
    raw = mem.get_preference("sports_bot_state")
    if not raw:
        return {"events": {}, "topics": {}}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("sports_bot_state was corrupt JSON - starting fresh")
        return {"events": {}, "topics": {}}


def _save_state(state: dict):
    mem.set_preference("sports_bot_state", json.dumps(state))


def _prune_state(state: dict):
    """Drop entries older than STATE_MAX_AGE_HOURS so this doesn't grow forever."""
    cutoff = time.time() - STATE_MAX_AGE_HOURS * 3600
    state["events"] = {
        k: v for k, v in state["events"].items()
        if v.get("last_seen", cutoff) >= cutoff
    }
    state["topics"] = {
        k: v for k, v in state["topics"].items()
        if v.get("last_seen", cutoff) >= cutoff
    }


# --------------------------------------------------------------------------
# Delivery: Telegram DM + a saved Note
# --------------------------------------------------------------------------

def _sports_project_id() -> int:
    for p in mem.list_projects():
        if p["name"] == SPORTS_PROJECT_NAME:
            return p["id"]
    return mem.create_project(SPORTS_PROJECT_NAME, "Auto-drafted sports tweets from sports_bot.py")


async def _send_telegram_async(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_ALLOWED_USER_IDS:
        logger.warning("TELEGRAM_BOT_TOKEN or TELEGRAM_ALLOWED_USER_IDS not set - skipping DM")
        return
    chat_id = TELEGRAM_ALLOWED_USER_IDS.split(",")[0].strip()
    if not chat_id:
        return
    from telegram import Bot  # lazy import - only needed here
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    try:
        await bot.send_message(chat_id=chat_id, text=text)
    except Exception as e:
        logger.warning(f"Telegram DM failed: {e}")


def _deliver(title: str, tweets: list[str]):
    body = "\n\n---\n\n".join(tweets)
    message = f"🏟️ {title}\n\n{body}"
    try:
        asyncio.run(_send_telegram_async(message))
    except Exception as e:
        logger.warning(f"Delivery via Telegram failed: {e}")
    try:
        mem.save_note(title=title, content=body, project_id=_sports_project_id())
    except Exception as e:
        logger.warning(f"Saving sports note failed: {e}")
    logger.info(f"Drafted: {title}")


# --------------------------------------------------------------------------
# Tweet drafting
# --------------------------------------------------------------------------

def _text_provider() -> str:
    return mem.get_preference("text_provider", "auto")


def _split_tweets(raw: str) -> list[str]:
    parts = [t.strip() for t in raw.split("---")]
    return [t for t in parts if t]


def _draft_live_update(event: dict, is_priority: bool) -> list[str] | None:
    priority_note = (
        "This is one of the user's home teams (Real Madrid/RCB) - write with fan energy."
        if is_priority else ""
    )
    prompt = (
        f"Live update - write ONE tweet.\n"
        f"Sport: {event['sport']}. Tournament: {event['tournament']}.\n"
        f"{event['home']} {event['home_score']} - {event['away_score']} {event['away']} "
        f"({event['status_description']}).\n"
        f"{priority_note}"
    )
    try:
        raw = generate_text(prompt, system_prompt=SPORTS_SYSTEM_PROMPT, provider=_text_provider())
    except AllProvidersFailedError as e:
        logger.warning(f"Live tweet generation failed: {e}")
        return None
    return _split_tweets(raw)


def _draft_post_match_thread(event: dict, is_priority: bool, extra_context: str = "") -> list[str] | None:
    thread_len = "3-4 tweets" if is_priority else "1-2 tweets"
    priority_note = (
        "This is one of the user's home teams (Real Madrid/RCB) - write with fan energy, "
        "cover key moments, standout performers, and what it means going forward."
        if is_priority else ""
    )
    extra_note = f"Extra context from match reports: {extra_context}" if extra_context else ""
    prompt = (
        f"Match just finished - write a {thread_len} recap thread.\n"
        f"Sport: {event['sport']}. Tournament: {event['tournament']}.\n"
        f"Final score: {event['home']} {event['home_score']} - {event['away_score']} {event['away']}.\n"
        f"{priority_note}\n"
        f"{extra_note}"
    )
    try:
        raw = generate_text(prompt, system_prompt=SPORTS_SYSTEM_PROMPT, provider=_text_provider())
    except AllProvidersFailedError as e:
        logger.warning(f"Post-match thread generation failed: {e}")
        return None
    return _split_tweets(raw)


def _web_search(query: str, max_results: int = 3):
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        logger.warning(f"web_search failed for {query!r}: {e}")
        return []


# --------------------------------------------------------------------------
# Watchlist matching
# --------------------------------------------------------------------------

def _matches_watch(event: dict, config: dict) -> tuple[bool, bool]:
    """Returns (is_tracked, is_priority)."""
    haystacks = [event.get("home", ""), event.get("away", ""), event.get("tournament", "")]
    haystacks = [h.lower() for h in haystacks]

    def any_contains(needles):
        return any(n.lower() in h for n in needles for h in haystacks)

    priority = any_contains(config.get("priority_teams", []))
    tracked = priority or any_contains(config.get("teams", []) + config.get("players", []))
    tracked = tracked or any_contains(config.get("tournaments", []))
    return tracked, priority


# --------------------------------------------------------------------------
# One polling cycle
# --------------------------------------------------------------------------

def _process_sofascore_sport(sport: str, config: dict, state: dict) -> bool:
    """Returns True if any tracked match in this sport is currently live."""
    any_live = False
    events = get_live_events(sport)

    for event in events:
        tracked, priority = _matches_watch(event, config)
        if not tracked:
            continue

        key = f"{sport}:{event['id']}"
        prev = state["events"].get(key)
        score = [event["home_score"], event["away_score"]]
        status = event["status"]

        if status == "inprogress":
            any_live = True
            score_changed = prev is None or prev.get("score") != score
            if score_changed:
                tweets = _draft_live_update(event, priority)
                if tweets:
                    title = f"{event['home']} vs {event['away']} - live update"
                    _deliver(title, tweets)

        elif status == "finished":
            already_recapped = prev is not None and prev.get("status") == "finished"
            if not already_recapped:
                extra = ""
                results = _web_search(f"{event['home']} vs {event['away']} match report")
                if results:
                    extra = " ".join(r.get("body", "") for r in results[:2])[:600]
                tweets = _draft_post_match_thread(event, priority, extra_context=extra)
                if tweets:
                    title = f"{event['home']} {event['home_score']}-{event['away_score']} {event['away']} - recap"
                    _deliver(title, tweets)

        state["events"][key] = {
            "status": status, "score": score, "last_seen": time.time(),
        }

    return any_live


def _process_search_topics(state: dict):
    for topic in SEARCH_ONLY_TOPICS + F1_TOPICS:
        results = _web_search(topic)
        if not results:
            continue
        top_snippet = results[0].get("body", "")
        digest = hashlib.sha256(top_snippet.encode()).hexdigest()[:16]

        prev = state["topics"].get(topic)
        if prev is not None and prev.get("digest") == digest:
            state["topics"][topic]["last_seen"] = time.time()
            continue  # nothing new since last check

        prompt = (
            f"New sports news found for: {topic}\n"
            f"Source snippet: {top_snippet}\n"
            f"Write 1 tweet about this if it's genuinely newsworthy (a result, medal, record, "
            f"major update). If the snippet is too vague or not really news, reply with exactly: "
            f"SKIP"
        )
        try:
            raw = generate_text(prompt, system_prompt=SPORTS_SYSTEM_PROMPT, provider=_text_provider())
        except AllProvidersFailedError as e:
            logger.warning(f"Topic tweet generation failed for {topic!r}: {e}")
            continue

        if raw.strip().upper() != "SKIP":
            _deliver(topic, _split_tweets(raw))

        state["topics"][topic] = {"digest": digest, "last_seen": time.time()}


def run_cycle() -> bool:
    """Runs one full check. Returns True if any tracked match is live right now."""
    state = _load_state()
    any_live = False

    for sport, config in SOFASCORE_WATCH.items():
        try:
            live = _process_sofascore_sport(sport, config, state)
            any_live = any_live or live
        except Exception:
            logger.exception(f"Sofascore cycle failed for sport={sport}")

    try:
        _process_search_topics(state)
    except Exception:
        logger.exception("Search-topics cycle failed")

    _prune_state(state)
    _save_state(state)
    return any_live


def main():
    logger.info("Sports bot started - checking every 30 min (10 min while a tracked match is live)")
    while True:
        try:
            any_live = run_cycle()
        except Exception:
            logger.exception("Sports bot cycle crashed - will retry next interval")
            any_live = False

        interval_min = LIVE_INTERVAL_MIN if any_live else NORMAL_INTERVAL_MIN
        logger.info(f"Cycle done (live={any_live}) - sleeping {interval_min} min")
        time.sleep(interval_min * 60)


if __name__ == "__main__":
    main()
