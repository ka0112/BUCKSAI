"""
BUCKS v2 - Agent Memory (Long-Term Learning)
===============================================
Persistent memory that lets agents learn and improve over time.

Three types of memory:
─────────────────────────────────────────────────────
1. EPISODIC MEMORY
   - What happened: conversation summaries, decisions made, outcomes
   - "Last time you asked about Iran sanctions, here's what we found..."
   - Auto-summarizes conversations and stores key facts

2. SEMANTIC MEMORY
   - What BUCKS knows: facts, entities, relationships
   - "Chokepoint Analytics covers geopolitics and marketing"
   - "The user prefers hedged language in posts"
   - Builds up a knowledge graph of topics, people, events

3. FEEDBACK MEMORY
   - What works: approved posts, rejected posts, style corrections
   - "Posts about trade wars get approved 90% of the time"
   - "User rejected the last post for being too speculative"
   - Learns from approve/reject patterns to improve future drafts
─────────────────────────────────────────────────────

All stored in Turso/SQLite alongside existing BUCKS data.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

from memory import Memory, _now, _dictify_many, _dictify_one

logger = logging.getLogger("bucks.agent_memory")

# Schema extension for agent memory tables
AGENT_MEMORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodic_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    summary TEXT NOT NULL,
    key_facts TEXT DEFAULT '[]',
    topics TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS semantic_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    subject TEXT NOT NULL,
    fact TEXT NOT NULL,
    confidence REAL DEFAULT 1.0,
    source TEXT DEFAULT 'conversation',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(category, subject, fact)
);

CREATE TABLE IF NOT EXISTS feedback_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    draft_topic TEXT NOT NULL,
    draft_caption TEXT NOT NULL,
    source TEXT DEFAULT 'autopilot',
    action TEXT NOT NULL,
    feedback_text TEXT DEFAULT '',
    agents_used TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entity_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    name TEXT NOT NULL UNIQUE,
    aliases TEXT DEFAULT '[]',
    facts TEXT DEFAULT '[]',
    last_mentioned TEXT NOT NULL,
    mention_count INTEGER DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class AgentMemory:
    """
    Long-term memory system for BUCKS agents.
    Wraps around the existing Memory class and adds agent-specific tables.
    """

    def __init__(self, base_memory: Memory = None):
        self.mem = base_memory or Memory()
        self._init_agent_schema()

    def _init_agent_schema(self):
        """Create agent memory tables if they don't exist."""
        try:
            with self.mem._connect() as conn:
                for statement in AGENT_MEMORY_SCHEMA.split(";"):
                    statement = statement.strip()
                    if statement:
                        conn.execute(statement)
            logger.info("Agent memory tables initialized.")
        except Exception as e:
            logger.warning(f"Agent memory schema init failed (may already exist): {e}")

    # ------------------------------------------------------------------
    # Episodic Memory — conversation summaries and key events
    # ------------------------------------------------------------------

    def save_episode(self, session_id: str, summary: str,
                     key_facts: list[str] = None, topics: list[str] = None):
        """Save a conversation episode summary."""
        with self.mem._connect() as conn:
            conn.execute(
                "INSERT INTO episodic_memory (session_id, summary, key_facts, topics, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, summary,
                 json.dumps(key_facts or []),
                 json.dumps(topics or []),
                 _now()),
            )

    def get_recent_episodes(self, limit: int = 10) -> list[dict]:
        """Get recent conversation episode summaries."""
        with self.mem._connect() as conn:
            cur = conn.execute(
                "SELECT id, session_id, summary, key_facts, topics, created_at "
                "FROM episodic_memory ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            rows = _dictify_many(cur, cur.fetchall())
        for r in rows:
            r["key_facts"] = json.loads(r.get("key_facts", "[]"))
            r["topics"] = json.loads(r.get("topics", "[]"))
        return rows

    def search_episodes(self, query: str, limit: int = 5) -> list[dict]:
        """Search episodic memory for relevant past conversations."""
        query_lower = query.lower()
        with self.mem._connect() as conn:
            cur = conn.execute(
                "SELECT id, session_id, summary, key_facts, topics, created_at "
                "FROM episodic_memory ORDER BY created_at DESC LIMIT 100"
            )
            all_episodes = _dictify_many(cur, cur.fetchall())

        # Simple keyword matching (works without embeddings)
        scored = []
        query_words = set(query_lower.split())
        for ep in all_episodes:
            text = (ep["summary"] + " " + ep.get("key_facts", "") + " " + ep.get("topics", "")).lower()
            # Score by word overlap
            score = sum(1 for w in query_words if w in text)
            if score > 0:
                ep["key_facts"] = json.loads(ep.get("key_facts", "[]"))
                ep["topics"] = json.loads(ep.get("topics", "[]"))
                scored.append((score, ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:limit]]

    # ------------------------------------------------------------------
    # Semantic Memory — facts, knowledge, learned information
    # ------------------------------------------------------------------

    def learn_fact(self, category: str, subject: str, fact: str,
                   confidence: float = 1.0, source: str = "conversation"):
        """Store a learned fact. Updates if same category+subject+fact exists."""
        with self.mem._connect() as conn:
            conn.execute(
                "INSERT INTO semantic_memory (category, subject, fact, confidence, source, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(category, subject, fact) DO UPDATE SET "
                "confidence = excluded.confidence, source = excluded.source, updated_at = excluded.updated_at",
                (category, subject, fact, confidence, source, _now(), _now()),
            )

    def recall_facts(self, category: str = None, subject: str = None,
                     limit: int = 20) -> list[dict]:
        """Recall learned facts, optionally filtered by category or subject."""
        query = "SELECT * FROM semantic_memory WHERE 1=1"
        params = []
        if category:
            query += " AND category = ?"
            params.append(category)
        if subject:
            query += " AND (subject LIKE ? OR fact LIKE ?)"
            params.extend([f"%{subject}%", f"%{subject}%"])
        query += " ORDER BY confidence DESC, updated_at DESC LIMIT ?"
        params.append(limit)

        with self.mem._connect() as conn:
            cur = conn.execute(query, params)
            return _dictify_many(cur, cur.fetchall())

    def get_all_knowledge(self, category: str = None) -> list[dict]:
        """Get all stored knowledge, optionally by category."""
        query = "SELECT * FROM semantic_memory"
        params = []
        if category:
            query += " WHERE category = ?"
            params.append(category)
        query += " ORDER BY category, subject, updated_at DESC"

        with self.mem._connect() as conn:
            cur = conn.execute(query, params)
            return _dictify_many(cur, cur.fetchall())

    # ------------------------------------------------------------------
    # Feedback Memory — learn from approved/rejected posts
    # ------------------------------------------------------------------

    def record_feedback(self, topic: str, caption: str, action: str,
                        feedback_text: str = "", source: str = "autopilot",
                        agents_used: list[str] = None):
        """
        Record feedback on a post draft.
        action: 'approved', 'rejected', 'edited', 'ignored'
        """
        with self.mem._connect() as conn:
            conn.execute(
                "INSERT INTO feedback_memory "
                "(draft_topic, draft_caption, source, action, feedback_text, agents_used, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (topic, caption[:2000], source, action, feedback_text,
                 json.dumps(agents_used or []), _now()),
            )

    def get_feedback_stats(self) -> dict:
        """Get approval/rejection statistics."""
        with self.mem._connect() as conn:
            rows = conn.execute(
                "SELECT action, COUNT(*) as cnt FROM feedback_memory GROUP BY action"
            ).fetchall()
        stats = {r[0]: r[1] for r in rows}
        total = sum(stats.values())
        stats["total"] = total
        if total > 0:
            stats["approval_rate"] = round(
                stats.get("approved", 0) / total * 100, 1
            )
        return stats

    def get_recent_feedback(self, action: str = None, limit: int = 20) -> list[dict]:
        """Get recent feedback entries."""
        query = "SELECT * FROM feedback_memory"
        params = []
        if action:
            query += " WHERE action = ?"
            params.append(action)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self.mem._connect() as conn:
            cur = conn.execute(query, params)
            return _dictify_many(cur, cur.fetchall())

    def get_feedback_patterns(self) -> str:
        """
        Analyze feedback to find patterns in what gets approved vs rejected.
        Returns a summary string agents can use to improve future drafts.
        """
        approved = self.get_recent_feedback(action="approved", limit=50)
        rejected = self.get_recent_feedback(action="rejected", limit=50)

        if not approved and not rejected:
            return "No feedback history yet. Posts will be evaluated as they come."

        lines = []
        stats = self.get_feedback_stats()
        lines.append(f"Overall: {stats.get('approval_rate', 0)}% approval rate "
                     f"({stats.get('approved', 0)} approved, {stats.get('rejected', 0)} rejected)")

        if approved:
            topics = [a["draft_topic"] for a in approved[:10]]
            lines.append(f"Recently approved topics: {', '.join(topics)}")

        if rejected:
            topics = [r["draft_topic"] for r in rejected[:10]]
            feedback = [r["feedback_text"] for r in rejected if r.get("feedback_text")]
            lines.append(f"Recently rejected topics: {', '.join(topics)}")
            if feedback:
                lines.append(f"Rejection reasons: {'; '.join(feedback[:5])}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Entity Memory — people, organizations, events BUCKS tracks
    # ------------------------------------------------------------------

    def track_entity(self, entity_type: str, name: str,
                     aliases: list[str] = None, facts: list[str] = None):
        """Track or update an entity (person, org, event, country)."""
        with self.mem._connect() as conn:
            existing = conn.execute(
                "SELECT id, aliases, facts, mention_count FROM entity_memory WHERE name = ?",
                (name,),
            ).fetchone()

            if existing:
                eid, old_aliases_json, old_facts_json, count = existing
                old_aliases = json.loads(old_aliases_json or "[]")
                old_facts = json.loads(old_facts_json or "[]")

                # Merge aliases and facts
                merged_aliases = list(set(old_aliases + (aliases or [])))
                merged_facts = list(set(old_facts + (facts or [])))

                conn.execute(
                    "UPDATE entity_memory SET aliases = ?, facts = ?, "
                    "last_mentioned = ?, mention_count = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(merged_aliases), json.dumps(merged_facts),
                     _now(), count + 1, _now(), eid),
                )
            else:
                conn.execute(
                    "INSERT INTO entity_memory "
                    "(entity_type, name, aliases, facts, last_mentioned, mention_count, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
                    (entity_type, name, json.dumps(aliases or []),
                     json.dumps(facts or []), _now(), _now(), _now()),
                )

    def get_entity(self, name: str) -> Optional[dict]:
        """Look up an entity by name or alias."""
        with self.mem._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM entity_memory WHERE name = ? OR aliases LIKE ?",
                (name, f'%"{name}"%'),
            )
            row = _dictify_one(cur, cur.fetchone())
        if row:
            row["aliases"] = json.loads(row.get("aliases", "[]"))
            row["facts"] = json.loads(row.get("facts", "[]"))
        return row

    def get_top_entities(self, entity_type: str = None, limit: int = 20) -> list[dict]:
        """Get most-mentioned entities."""
        query = "SELECT * FROM entity_memory"
        params = []
        if entity_type:
            query += " WHERE entity_type = ?"
            params.append(entity_type)
        query += " ORDER BY mention_count DESC LIMIT ?"
        params.append(limit)

        with self.mem._connect() as conn:
            cur = conn.execute(query, params)
            rows = _dictify_many(cur, cur.fetchall())
        for r in rows:
            r["aliases"] = json.loads(r.get("aliases", "[]"))
            r["facts"] = json.loads(r.get("facts", "[]"))
        return rows

    # ------------------------------------------------------------------
    # Conversation summarizer — auto-extract knowledge from conversations
    # ------------------------------------------------------------------

    def summarize_conversation(self, session_id: str, messages: list[dict]) -> dict:
        """
        Auto-summarize a conversation and extract key facts.
        Called at the end of a conversation or periodically.
        Returns the summary dict for the caller to review.
        """
        if not messages or len(messages) < 2:
            return {}

        # Build a compact transcript
        transcript_parts = []
        for msg in messages[-30:]:  # Last 30 messages max
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                transcript_parts.append(f"{role}: {content[:500]}")

        transcript = "\n".join(transcript_parts)

        # Extract key facts with simple heuristics (no LLM needed)
        key_facts = []
        topics = []

        for msg in messages:
            content = msg.get("content", "")
            if not isinstance(content, str):
                continue

            # Extract topics mentioned
            topic_keywords = [
                "geopolitics", "sanctions", "trade war", "tariff", "NATO", "BRICS",
                "Iran", "China", "Russia", "India", "US", "EU", "Middle East",
                "marketing", "Instagram", "Twitter", "content", "post",
                "chokepoint", "analytics",
            ]
            for kw in topic_keywords:
                if kw.lower() in content.lower() and kw not in topics:
                    topics.append(kw)

        # Build summary
        user_messages = [m["content"] for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
        summary = f"User discussed: {', '.join(topics[:5]) if topics else 'general topics'}. "
        if user_messages:
            first_msg = user_messages[0][:200]
            summary += f"Started with: {first_msg}"

        # Save the episode
        self.save_episode(session_id, summary, key_facts, topics)

        return {
            "summary": summary,
            "key_facts": key_facts,
            "topics": topics,
        }

    # ------------------------------------------------------------------
    # Context builder — assemble relevant memory for agent prompts
    # ------------------------------------------------------------------

    def build_memory_context(self, query: str = "", max_tokens: int = 1500) -> str:
        """
        Build a memory context string for injecting into agent prompts.
        Pulls from all memory types and keeps it under max_tokens (approx).
        """
        parts = []
        char_limit = max_tokens * 4  # rough chars-to-tokens

        # 1. Feedback patterns (most actionable)
        patterns = self.get_feedback_patterns()
        if patterns and "No feedback" not in patterns:
            parts.append(f"[POST FEEDBACK]\n{patterns}")

        # 2. Relevant past episodes
        if query:
            episodes = self.search_episodes(query, limit=3)
            if episodes:
                ep_lines = []
                for ep in episodes:
                    ep_lines.append(f"- {ep['created_at'][:10]}: {ep['summary'][:200]}")
                parts.append(f"[PAST CONVERSATIONS]\n" + "\n".join(ep_lines))

        # 3. Key semantic knowledge
        knowledge = self.get_all_knowledge()
        if knowledge:
            # Group by category
            by_cat = {}
            for k in knowledge[:30]:
                cat = k["category"]
                if cat not in by_cat:
                    by_cat[cat] = []
                by_cat[cat].append(f"{k['subject']}: {k['fact']}")

            know_lines = []
            for cat, facts in by_cat.items():
                know_lines.append(f"  {cat}: " + "; ".join(facts[:5]))
            parts.append(f"[KNOWLEDGE]\n" + "\n".join(know_lines))

        # 4. Top entities
        entities = self.get_top_entities(limit=10)
        if entities:
            ent_lines = [f"- {e['name']} ({e['entity_type']}, mentioned {e['mention_count']}x)"
                        for e in entities[:8]]
            parts.append(f"[TRACKED ENTITIES]\n" + "\n".join(ent_lines))

        # Combine and truncate
        result = "\n\n".join(parts)
        if len(result) > char_limit:
            result = result[:char_limit] + "\n... (memory truncated)"

        return result


# --------------------------------------------------------------------------
# Auto-learning hooks — call these from telegram_bot.py and autopilot.py
# --------------------------------------------------------------------------

_agent_memory = None


def get_agent_memory() -> AgentMemory:
    """Get or create the singleton AgentMemory instance."""
    global _agent_memory
    if _agent_memory is None:
        _agent_memory = AgentMemory()
    return _agent_memory


def on_conversation_end(session_id: str, messages: list[dict]):
    """Hook: called when a conversation session ends or after N messages."""
    am = get_agent_memory()
    am.summarize_conversation(session_id, messages)


def on_post_feedback(topic: str, caption: str, action: str,
                     feedback_text: str = "", source: str = "autopilot",
                     agents_used: list[str] = None):
    """Hook: called when user approves/rejects a post draft."""
    am = get_agent_memory()
    am.record_feedback(topic, caption, action, feedback_text, source, agents_used)


def on_entity_mentioned(entity_type: str, name: str,
                        aliases: list[str] = None, facts: list[str] = None):
    """Hook: called when an entity is mentioned in conversation or posts."""
    am = get_agent_memory()
    am.track_entity(entity_type, name, aliases, facts)


def on_fact_learned(category: str, subject: str, fact: str,
                    source: str = "conversation"):
    """Hook: called when a new fact is discovered."""
    am = get_agent_memory()
    am.learn_fact(category, subject, fact, source=source)


if __name__ == "__main__":
    # Smoke test
    logging.basicConfig(level=logging.INFO)
    am = AgentMemory()

    # Test episodic
    am.save_episode("test", "User asked about Iran sanctions", ["Iran", "sanctions"], ["geopolitics"])
    print("Episodes:", am.get_recent_episodes(5))

    # Test semantic
    am.learn_fact("user_preference", "writing_style", "hedged language, attribution-heavy")
    am.learn_fact("domain", "chokepoint_analytics", "Instagram/X page about geopolitics and marketing")
    print("Knowledge:", am.recall_facts(subject="chokepoint"))

    # Test feedback
    am.record_feedback("Iran sanctions", "Post about sanctions...", "approved")
    am.record_feedback("Celebrity gossip", "Some gossip...", "rejected", "Off-topic for Chokepoint")
    print("Feedback stats:", am.get_feedback_stats())
    print("Patterns:", am.get_feedback_patterns())

    # Test entity
    am.track_entity("country", "Iran", ["Islamic Republic"], ["Under US sanctions"])
    am.track_entity("organization", "NATO", ["North Atlantic Treaty Organization"], ["Military alliance"])
    print("Entity:", am.get_entity("Iran"))
    print("Top entities:", am.get_top_entities(limit=5))

    # Test context builder
    print("\n--- MEMORY CONTEXT ---")
    print(am.build_memory_context("Iran sanctions trade"))

    print("\nSmoke test passed.")
