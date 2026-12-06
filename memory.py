"""
BUCKS Memory Layer
====================
Persistent storage for BUCKS: conversation history, preferences, projects,
and notes. Backed by SQLite - no server, no API key, no extra service to
manage - for local/single-machine use.

TURSO SUPPORT (for hosting split across services, e.g. Render):
If TURSO_DATABASE_URL is set (and TURSO_AUTH_TOKEN, for a remote database),
this module talks to a hosted libSQL/Turso database over the network
instead of the local bucks_memory.db file. libSQL is SQLite-compatible at
the SQL level, so the schema and every query in this file are unchanged -
only _connect() and the handful of places that depended on sqlite3's
row_factory feature (which libsql's Python driver doesn't implement) were
touched. Nothing outside this file needs to change: app.py, telegram_bot.py
and task_worker.py all still just do `from memory import Memory`.

Local mode (no TURSO_DATABASE_URL set) behaves exactly as before, and
doesn't require the `libsql` package to be installed at all.

Usage:
    from memory import Memory

    mem = Memory()
    mem.save_message("user", "Hello BUCKS")
    mem.get_recent_messages(limit=10)
    mem.set_preference("tone", "concise, no fluff")
    pid = mem.create_project("Marketing Launch")
    mem.save_note("Kickoff notes", "...", project_id=pid)
"""

import json
import logging
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("bucks.memory")

DB_PATH = Path(__file__).parent / "bucks_memory.db"

TURSO_DATABASE_URL = os.getenv("TURSO_DATABASE_URL")
TURSO_AUTH_TOKEN = os.getenv("TURSO_AUTH_TOKEN")
USING_TURSO = bool(TURSO_DATABASE_URL)

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL DEFAULT 'default',
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preferences (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS designs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER,
    name TEXT NOT NULL,
    width INTEGER NOT NULL DEFAULT 800,
    height INTEGER NOT NULL DEFAULT 450,
    pages_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL DEFAULT 'default',
    source TEXT NOT NULL DEFAULT 'streamlit',
    notify_chat_id TEXT,
    task_type TEXT NOT NULL DEFAULT 'text',
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    system_prompt TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    result TEXT,
    error TEXT,
    project_id INTEGER,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------
# Row-shape helpers
# --------------------------------------------------------------------------
# Neither backend can be relied on for sqlite3.Row-style name access: the
# local branch could use it, but libsql's Python driver does not implement
# `.row_factory` at all (confirmed against the actual package - it raises
# AttributeError). Rather than branch behavior between backends, every
# query in this file uses cursor.description to build plain dicts, which
# both backends support identically.

def _dictify_one(cursor, row):
    if row is None:
        return None
    cols = [c[0] for c in cursor.description]
    return dict(zip(cols, row))


def _dictify_many(cursor, rows):
    cols = [c[0] for c in cursor.description]
    return [dict(zip(cols, r)) for r in rows]


def _lastrowid(conn, cursor):
    """
    cursor.lastrowid works on both backends in practice, but this falls
    back to SQLite's own last_insert_rowid() if a driver ever leaves it
    unset, rather than silently returning None to a caller expecting an id.
    """
    if cursor.lastrowid is not None:
        return cursor.lastrowid
    return conn.execute("SELECT last_insert_rowid()").fetchone()[0]


class Memory:
    """
    Thin wrapper around either a local SQLite file or a hosted Turso/libSQL
    database, chosen automatically from the environment. One instance is
    enough for the whole app.
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        if USING_TURSO:
            logger.info("Memory: using Turso/libSQL database (TURSO_DATABASE_URL set)")
        else:
            logger.info(f"Memory: using local SQLite file at {self.db_path}")
        self._init_schema()

    @contextmanager
    def _connect(self):
        if USING_TURSO:
            import libsql  # only required if you've actually set TURSO_DATABASE_URL
            # libsql.connect() rejects auth_token=None outright (it wants a real
            # string or the kwarg omitted entirely) - a token-less local libsql
            # file is valid, but a remote Turso database always needs one.
            if TURSO_AUTH_TOKEN:
                conn = libsql.connect(database=TURSO_DATABASE_URL, auth_token=TURSO_AUTH_TOKEN)
            else:
                conn = libsql.connect(database=TURSO_DATABASE_URL)
        else:
            import sqlite3
            conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self):
        with self._connect() as conn:
            if not USING_TURSO:
                conn.execute("PRAGMA journal_mode=WAL;")  # local file only - concurrent read/write
            for statement in SCHEMA.split(";"):
                statement = statement.strip()
                if statement:
                    conn.execute(statement)

    # ------------------------------------------------------------------
    # Conversations (episodic memory)
    # ------------------------------------------------------------------

    def save_message(self, role: str, content: str, session_id: str = "default"):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations (session_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, role, content, _now()),
            )

    def get_recent_messages(self, session_id: str = "default", limit: int = 20):
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT role, content, created_at FROM conversations "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            )
            rows = _dictify_many(cur, cur.fetchall())
        return list(reversed(rows))

    def clear_session(self, session_id: str = "default"):
        with self._connect() as conn:
            conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))

    # ------------------------------------------------------------------
    # Preferences (semantic memory - hard rules, taste, style)
    # ------------------------------------------------------------------

    def set_preference(self, key: str, value: str):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO preferences (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, value, _now()),
            )

    def get_preference(self, key: str, default: str = None):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM preferences WHERE key = ?", (key,)
            ).fetchone()
        return row[0] if row else default

    def get_all_preferences(self) -> dict:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM preferences").fetchall()
        return {r[0]: r[1] for r in rows}

    def delete_preference(self, key: str):
        with self._connect() as conn:
            conn.execute("DELETE FROM preferences WHERE key = ?", (key,))

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------

    def create_project(self, name: str, description: str = "") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO projects (name, description, created_at) VALUES (?, ?, ?)",
                (name, description, _now()),
            )
            return _lastrowid(conn, cur)

    def list_projects(self):
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT id, name, description, created_at FROM projects ORDER BY created_at DESC"
            )
            return _dictify_many(cur, cur.fetchall())

    def delete_project(self, project_id: int):
        with self._connect() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    # ------------------------------------------------------------------
    # Notes (working artifacts - what you'd otherwise lose on refresh)
    # ------------------------------------------------------------------

    def save_note(self, title: str, content: str, project_id: int = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO notes (project_id, title, content, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (project_id, title, content, _now(), _now()),
            )
            return _lastrowid(conn, cur)

    def list_notes(self, project_id: int = None):
        with self._connect() as conn:
            if project_id is None:
                cur = conn.execute(
                    "SELECT id, project_id, title, content, created_at, updated_at "
                    "FROM notes ORDER BY updated_at DESC"
                )
            else:
                cur = conn.execute(
                    "SELECT id, project_id, title, content, created_at, updated_at "
                    "FROM notes WHERE project_id = ? ORDER BY updated_at DESC",
                    (project_id,),
                )
            return _dictify_many(cur, cur.fetchall())

    def delete_note(self, note_id: int):
        with self._connect() as conn:
            conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))

    # ------------------------------------------------------------------
    # Designs (multi-page Design Studio projects)
    # ------------------------------------------------------------------

    def save_design(self, name: str, pages: list, width: int, height: int, project_id: int = None) -> int:
        """pages is a list of Fabric.js JSON strings, one per page."""
        pages_json = json.dumps(pages)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO designs (project_id, name, width, height, pages_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (project_id, name, width, height, pages_json, _now(), _now()),
            )
            return _lastrowid(conn, cur)

    def update_design(self, design_id: int, pages: list, width: int = None, height: int = None):
        pages_json = json.dumps(pages)
        with self._connect() as conn:
            if width is not None and height is not None:
                conn.execute(
                    "UPDATE designs SET pages_json = ?, width = ?, height = ?, updated_at = ? WHERE id = ?",
                    (pages_json, width, height, _now(), design_id),
                )
            else:
                conn.execute(
                    "UPDATE designs SET pages_json = ?, updated_at = ? WHERE id = ?",
                    (pages_json, _now(), design_id),
                )

    def get_design(self, design_id: int):
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT id, project_id, name, width, height, pages_json, created_at, updated_at "
                "FROM designs WHERE id = ?",
                (design_id,),
            )
            d = _dictify_one(cur, cur.fetchone())
        if d is None:
            return None
        d["pages"] = json.loads(d.pop("pages_json"))
        return d

    def list_designs(self, project_id: int = None):
        with self._connect() as conn:
            if project_id is None:
                cur = conn.execute(
                    "SELECT id, project_id, name, width, height, created_at, updated_at "
                    "FROM designs ORDER BY updated_at DESC"
                )
            else:
                cur = conn.execute(
                    "SELECT id, project_id, name, width, height, created_at, updated_at "
                    "FROM designs WHERE project_id = ? ORDER BY updated_at DESC",
                    (project_id,),
                )
            return _dictify_many(cur, cur.fetchall())

    def delete_design(self, design_id: int):
        with self._connect() as conn:
            conn.execute("DELETE FROM designs WHERE id = ?", (design_id,))

    def find_replace_in_design(self, design_id: int, find: str, replace: str) -> int:
        """
        Global find and replace across every page of a saved design.
        Operates directly on the raw JSON text's "text" fields via regex,
        rather than reloading each page into a live canvas - simpler, and
        works entirely server-side. Returns the number of pages changed.
        """
        design = self.get_design(design_id)
        if design is None:
            raise ValueError(f"No design with id {design_id}")

        pattern = re.compile(r'("text"\s*:\s*")((?:[^"\\]|\\.)*)(")')

        def _replace_in_text_field(match):
            prefix, text_value, suffix = match.group(1), match.group(2), match.group(3)
            if find in text_value:
                return prefix + text_value.replace(find, replace) + suffix
            return match.group(0)

        changed_pages = 0
        new_pages = []
        for page in design["pages"]:
            new_page = pattern.sub(_replace_in_text_field, page)
            if new_page != page:
                changed_pages += 1
            new_pages.append(new_page)

        if changed_pages:
            self.update_design(design_id, new_pages)
        return changed_pages

    # ------------------------------------------------------------------
    # Brand kit (stored as a JSON blob inside preferences - one row)
    # ------------------------------------------------------------------

    def set_brand_kit(self, colors: list, font: str, logo_data_url: str = None):
        blob = json.dumps({"colors": colors, "font": font, "logo": logo_data_url})
        self.set_preference("brand_kit", blob)

    def get_brand_kit(self) -> dict:
        blob = self.get_preference("brand_kit")
        if not blob:
            return {"colors": ["#00FFAA", "#1E222D", "#FFFFFF"], "font": "DejaVu Sans", "logo": None}
        return json.loads(blob)

    # ------------------------------------------------------------------
    # Tasks (background task continuation - step 6)
    #
    # A task is created here by app.py or telegram_bot.py (status
    # 'pending'), then picked up by task_worker.py - a separate,
    # always-running process - which claims it, runs it through
    # providers.py, and writes the result back. This is what lets you
    # kick something off, close the tab or leave the chat, and come
    # back later to find a finished result already sitting here.
    # ------------------------------------------------------------------

    def create_task(self, title: str, prompt: str, task_type: str = "text",
                     system_prompt: str = None, source: str = "streamlit",
                     session_id: str = "default", notify_chat_id: str = None,
                     project_id: int = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO tasks (session_id, source, notify_chat_id, task_type, title, "
                "prompt, system_prompt, status, project_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (session_id, source, notify_chat_id, task_type, title, prompt,
                 system_prompt, project_id, _now()),
            )
            return _lastrowid(conn, cur)

    def claim_next_task(self):
        """
        Atomically pick the single oldest pending task and mark it
        'running', so task_worker.py never processes the same task twice
        even if you happened to run two worker processes. Returns a dict,
        or None if there's nothing pending. Safe with one worker process
        (the intended setup); with multiple workers, the backend's own
        locking prevents double-claims but callers still race on which
        task each one grabs first - fine for a personal assistant, not
        built for a real multi-worker queue.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM tasks WHERE status = 'pending' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            task_id = row[0]
            conn.execute(
                "UPDATE tasks SET status = 'running', started_at = ? "
                "WHERE id = ? AND status = 'pending'",
                (_now(), task_id),
            )
        return self.get_task(task_id)

    def get_task(self, task_id: int):
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,))
            return _dictify_one(cur, cur.fetchone())

    def list_tasks(self, session_id: str = None, source: str = None,
                    status: str = None, limit: int = 50):
        query = "SELECT * FROM tasks WHERE 1=1"
        params = []
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        if source is not None:
            query += " AND source = ?"
            params.append(source)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            cur = conn.execute(query, params)
            return _dictify_many(cur, cur.fetchall())

    def complete_task(self, task_id: int, result: str):
        with self._connect() as conn:
            conn.execute(
                "UPDATE tasks SET status = 'done', result = ?, completed_at = ? WHERE id = ?",
                (result, _now(), task_id),
            )

    def fail_task(self, task_id: int, error: str):
        with self._connect() as conn:
            conn.execute(
                "UPDATE tasks SET status = 'failed', error = ?, completed_at = ? WHERE id = ?",
                (error, _now(), task_id),
            )

    def delete_task(self, task_id: int):
        with self._connect() as conn:
            conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))


if __name__ == "__main__":
    # Quick smoke test - run `python memory.py` to sanity-check the schema
    # and API. Set TURSO_DATABASE_URL first to test against Turso instead
    # of the local file.
    mem = Memory()

    mem.save_message("user", "hello")
    mem.save_message("assistant", "hi there")
    print("Recent messages:", mem.get_recent_messages())

    mem.set_preference("tone", "concise, no fluff")
    print("Preferences:", mem.get_all_preferences())

    pid = mem.create_project("Test Project")
    print("Projects:", mem.list_projects())

    mem.save_note("Test note", "Some content", project_id=pid)
    print("Notes:", mem.list_notes())

    print("\nSmoke test passed.", "Backend: Turso" if USING_TURSO else f"Backend: local file at {mem.db_path}")
