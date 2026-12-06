"""
BUCKS Sofascore Client
========================
Best-effort access to Sofascore's UNOFFICIAL, undocumented API. Two things
make this fragile in a way nothing else in BUCKS is:

1. Sofascore TLS-fingerprints plain HTTP clients and blocks them - a normal
   `requests.get()` call gets rejected. This uses curl_cffi's Chrome
   impersonation to get through instead.
2. Endpoints here are not documented anywhere official and have been known
   to change or disappear without notice (their old scheduled-events-by-date
   endpoint, for example, has reportedly 404'd for other projects).

Because of that, every function here is written to fail soft: on any
error (network, unexpected JSON shape, blocked request) it logs a warning
and returns an empty result rather than raising. sports_bot.py leans on
web search as the fallback/backbone for anything this can't reliably see -
treat this module as a bonus structured-data source, not the foundation.
"""

import logging

logger = logging.getLogger("bucks.sofascore")

BASE_URL = "https://api.sofascore.com/api/v1"

# Sports Sofascore actually has decent live-score coverage for. Anything
# outside this list (badminton, athletics, wrestling, etc.) isn't attempted
# here - those are tracked via web search instead in sports_bot.py.
SUPPORTED_SPORTS = ["football", "cricket", "tennis", "basketball"]


def _get(path: str) -> dict | None:
    try:
        from curl_cffi import requests as cffi_requests  # lazy import
    except ImportError as e:
        logger.warning(f"curl_cffi not installed: {e}")
        return None

    url = f"{BASE_URL}{path}"
    try:
        res = cffi_requests.get(url, impersonate="chrome", timeout=20)
    except Exception as e:
        logger.warning(f"Sofascore request failed ({path}): {e}")
        return None

    if res.status_code != 200:
        logger.warning(f"Sofascore returned {res.status_code} for {path}")
        return None

    try:
        return res.json()
    except Exception as e:
        logger.warning(f"Sofascore response wasn't valid JSON ({path}): {e}")
        return None


def _normalize_event(raw: dict) -> dict | None:
    """
    Pulls the handful of fields BUCKS actually needs out of Sofascore's
    (much larger) raw event object, defensively. Returns None if the
    shape doesn't match what's expected, rather than raising.
    """
    try:
        return {
            "id": raw["id"],
            "sport": raw.get("tournament", {}).get("category", {}).get("sport", {}).get("slug"),
            "tournament": raw.get("tournament", {}).get("name", ""),
            "home": raw.get("homeTeam", {}).get("name", "?"),
            "away": raw.get("awayTeam", {}).get("name", "?"),
            "home_score": raw.get("homeScore", {}).get("current"),
            "away_score": raw.get("awayScore", {}).get("current"),
            "status": raw.get("status", {}).get("type", "unknown"),  # notstarted / inprogress / finished
            "status_description": raw.get("status", {}).get("description", ""),
            "start_timestamp": raw.get("startTimestamp"),
        }
    except Exception as e:
        logger.warning(f"Couldn't normalize Sofascore event: {e}")
        return None


def get_live_events(sport: str) -> list[dict]:
    """
    Currently-live events for one sport (e.g. "football", "cricket",
    "tennis", "basketball"). Returns [] on any failure - never raises.
    """
    if sport not in SUPPORTED_SPORTS:
        return []

    data = _get(f"/sport/{sport}/events/live")
    if not data:
        return []

    events = data.get("events", [])
    normalized = [_normalize_event(e) for e in events]
    return [e for e in normalized if e is not None]
