"""
BUCKS Agent Loop
=================
The core of BUCKS v2: a tool-calling agent that can search the web,
read/save notes, check news, draft posts, and take multi-step actions.

This replaces the old fixed pipeline (regex → forced search → one LLM call)
with a real agent loop where the model decides which tools to use.

The loop:
1. Build messages (system prompt + recent conversation history + user input)
2. Send to LLM with tool definitions
3. If the LLM returns tool_calls, execute them and feed results back
4. Repeat until the LLM returns a plain text response (max 8 iterations)
"""

import json
import logging
import re
from datetime import datetime, timezone

from memory import Memory
from providers import chat_completion, generate_image, AllProvidersFailedError
from agent_memory import get_agent_memory, on_conversation_end, on_fact_learned, on_entity_mentioned

logger = logging.getLogger("bucks.agent")

MAX_TOOL_ITERATIONS = 8
SUMMARIZE_EVERY_N = 10  # Auto-summarize conversation every N messages


# --------------------------------------------------------------------------
# Tool definitions (OpenAI function calling format)
# --------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Use this for news, facts, prices, events, or anything that needs up-to-date data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results to return (default 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "Search your saved notes and knowledge base. Use this to recall information you've saved before.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search term to find in notes"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save important information as a note for future reference. Use this to remember facts, decisions, research findings, or anything worth keeping.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short title for the note"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to save"
                    },
                    "project": {
                        "type": "string",
                        "description": "Optional project name to file under (e.g. 'Chokepoint Analytics', 'Sports Tweets')"
                    }
                },
                "required": ["title", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_projects",
            "description": "List all projects and their notes.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "draft_post",
            "description": "Draft a social media post for Instagram/X about a news story or topic. The draft will be sent to the user for approval via Telegram before posting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "platform": {
                        "type": "string",
                        "enum": ["instagram", "x", "both"],
                        "description": "Which platform(s) to draft for"
                    },
                    "topic": {
                        "type": "string",
                        "description": "The news story or topic to post about"
                    },
                    "caption": {
                        "type": "string",
                        "description": "The post caption/text"
                    },
                    "image_prompt": {
                        "type": "string",
                        "description": "Description for an AI-generated image, OR a search query to find a relevant photo"
                    },
                    "image_source": {
                        "type": "string",
                        "enum": ["generate", "search"],
                        "description": "Whether to AI-generate the image or search for one"
                    },
                    "hashtags": {
                        "type": "string",
                        "description": "Hashtags to include (space-separated)"
                    }
                },
                "required": ["platform", "topic", "caption"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image_tool",
            "description": "Generate an AI image from a text description.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed description of the image to generate"
                    }
                },
                "required": ["prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time in UTC and IST.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_preferences",
            "description": "Get the user's saved preferences and settings.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": (
                "Search your long-term memory for relevant past conversations, learned facts, "
                "entity info, and post feedback patterns. Use this to recall what you've learned "
                "about topics, people, or past decisions before answering."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for in memory"
                    },
                    "memory_type": {
                        "type": "string",
                        "enum": ["episodes", "facts", "entities", "feedback", "all"],
                        "description": "Which memory type to search (default: all)",
                        "default": "all"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": (
                "Store an important fact, preference, or entity in long-term memory. "
                "Use this when the user tells you something important to remember, "
                "or when you discover a key fact during research."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Category: user_preference, domain, event, person, organization, topic",
                    },
                    "subject": {
                        "type": "string",
                        "description": "What/who the fact is about"
                    },
                    "fact": {
                        "type": "string",
                        "description": "The fact to remember"
                    }
                },
                "required": ["category", "subject", "fact"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "team_task",
            "description": (
                "Delegate a complex task to the multi-model AI team. "
                "The team has: Researcher (deep web research), Coder (code generation), "
                "Writer (content/posts), Analyst (strategy/data), Critic (quality review). "
                "Use this for tasks that need multiple perspectives, deep research + writing, "
                "or when the user asks for a team effort. For simple questions, answer directly."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "The task description to send to the team"
                    },
                    "preset": {
                        "type": "string",
                        "description": "Optional preset: 'research' (researcher+analyst+critic), 'write_post' (researcher+writer+critic), 'code' (coder+critic), 'full' (orchestrator decides). Default: full",
                        "enum": ["research", "write_post", "code", "full"],
                        "default": "full"
                    }
                },
                "required": ["task"]
            }
        }
    },
]


# --------------------------------------------------------------------------
# Tool implementations
# --------------------------------------------------------------------------

def _exec_web_search(args: dict) -> str:
    """Execute a web search via DuckDuckGo."""
    query = args.get("query", "")
    max_results = args.get("max_results", 5)
    if not query:
        return "Error: empty search query"

    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        # Try Tavily as fallback if DDG fails
        try:
            return _tavily_search(query, max_results)
        except Exception:
            return f"Web search failed: {e}. Try a different query."

    if not results:
        return f"No results found for: {query}"

    lines = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "")
        body = r.get("body", "")
        href = r.get("href", "")
        lines.append(f"{i}. {title}\n   {body}\n   Source: {href}")
    return "\n\n".join(lines)


def _tavily_search(query: str, max_results: int = 5) -> str:
    """Fallback search via Tavily (1000 free credits/month)."""
    import os
    tavily_key = os.getenv("TAVILY_API_KEY", "")
    if not tavily_key:
        raise Exception("TAVILY_API_KEY not set")

    import requests
    res = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": tavily_key,
            "query": query,
            "max_results": max_results,
            "include_answer": True,
        },
        timeout=30,
    )
    if not res.ok:
        raise Exception(f"Tavily returned {res.status_code}")

    data = res.json()
    lines = []
    if data.get("answer"):
        lines.append(f"Summary: {data['answer']}")
    for i, r in enumerate(data.get("results", []), 1):
        lines.append(f"{i}. {r.get('title', '')}\n   {r.get('content', '')}\n   Source: {r.get('url', '')}")
    return "\n\n".join(lines) if lines else "No results found."


def _exec_search_notes(args: dict, mem: Memory) -> str:
    """Search through saved notes."""
    query = args.get("query", "").lower()
    notes = mem.list_notes()
    if not notes:
        return "No notes saved yet."

    matches = []
    for n in notes:
        if (query in n["title"].lower() or
            query in n["content"].lower()):
            matches.append(n)

    if not matches:
        # Return all notes with just titles if no match
        return "No exact matches. All saved notes:\n" + "\n".join(
            f"- [{n['id']}] {n['title']} (updated {n['updated_at'][:10]})"
            for n in notes[:20]
        )

    lines = []
    for n in matches[:10]:
        content_preview = n["content"][:300]
        lines.append(f"[{n['id']}] {n['title']}\n{content_preview}")
    return "\n\n---\n\n".join(lines)


def _exec_save_note(args: dict, mem: Memory) -> str:
    """Save a note, optionally under a project."""
    title = args.get("title", "Untitled")
    content = args.get("content", "")
    project_name = args.get("project", "")

    project_id = None
    if project_name:
        for p in mem.list_projects():
            if p["name"].lower() == project_name.lower():
                project_id = p["id"]
                break
        if project_id is None:
            project_id = mem.create_project(project_name, f"Auto-created for: {project_name}")

    note_id = mem.save_note(title, content, project_id=project_id)
    return f"Saved note #{note_id}: '{title}'" + (f" under project '{project_name}'" if project_name else "")


def _exec_list_projects(mem: Memory) -> str:
    """List all projects and their recent notes."""
    projects = mem.list_projects()
    if not projects:
        return "No projects yet."

    lines = []
    for p in projects:
        notes = mem.list_notes(project_id=p["id"])
        note_titles = ", ".join(n["title"] for n in notes[:5])
        lines.append(f"📁 {p['name']} ({len(notes)} notes): {note_titles or 'empty'}")
    return "\n".join(lines)


def _exec_draft_post(args: dict, mem: Memory, pending_posts: list) -> str:
    """Draft a social media post and queue it for approval."""
    platform = args.get("platform", "both")
    topic = args.get("topic", "")
    caption = args.get("caption", "")
    image_prompt = args.get("image_prompt", "")
    image_source = args.get("image_source", "generate")
    hashtags = args.get("hashtags", "")

    post = {
        "platform": platform,
        "topic": topic,
        "caption": caption,
        "image_prompt": image_prompt,
        "image_source": image_source,
        "hashtags": hashtags,
        "status": "pending_approval",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    pending_posts.append(post)

    return (
        f"Post drafted for {platform}:\n"
        f"Topic: {topic}\n"
        f"Caption: {caption}\n"
        f"{'Hashtags: ' + hashtags if hashtags else ''}\n"
        f"Image: {'AI-generate' if image_source == 'generate' else 'web search'} - {image_prompt}\n"
        f"Status: Queued for Telegram approval"
    )


def _exec_generate_image_tool(args: dict) -> str:
    """Generate an image and return info about it."""
    prompt = args.get("prompt", "")
    if not prompt:
        return "Error: no image prompt provided"
    try:
        image_bytes = generate_image(prompt)
        return f"Image generated successfully ({len(image_bytes)} bytes). Prompt: {prompt}"
    except AllProvidersFailedError as e:
        return f"Image generation failed: {e}"


def _exec_get_current_time(args: dict) -> str:
    now = datetime.now(timezone.utc)
    # IST = UTC+5:30
    from datetime import timedelta
    ist = now + timedelta(hours=5, minutes=30)
    return f"UTC: {now.strftime('%Y-%m-%d %H:%M:%S')}\nIST: {ist.strftime('%Y-%m-%d %H:%M:%S')}"


def _exec_recall_memory(args: dict) -> str:
    """Search long-term agent memory."""
    query = args.get("query", "")
    memory_type = args.get("memory_type", "all")
    if not query:
        return "Error: empty query"

    am = get_agent_memory()
    parts = []

    if memory_type in ("episodes", "all"):
        episodes = am.search_episodes(query, limit=3)
        if episodes:
            ep_text = "\n".join(
                f"- [{ep['created_at'][:10]}] {ep['summary'][:300]}"
                for ep in episodes
            )
            parts.append(f"Past conversations:\n{ep_text}")

    if memory_type in ("facts", "all"):
        facts = am.recall_facts(subject=query, limit=10)
        if facts:
            fact_text = "\n".join(
                f"- [{f['category']}] {f['subject']}: {f['fact']}"
                for f in facts
            )
            parts.append(f"Known facts:\n{fact_text}")

    if memory_type in ("entities", "all"):
        entity = am.get_entity(query)
        if entity:
            facts_str = "; ".join(entity.get("facts", [])[:5])
            parts.append(
                f"Entity: {entity['name']} ({entity['entity_type']})\n"
                f"  Mentioned {entity['mention_count']}x. Facts: {facts_str}"
            )

    if memory_type in ("feedback", "all"):
        patterns = am.get_feedback_patterns()
        if patterns and "No feedback" not in patterns:
            parts.append(f"Post feedback patterns:\n{patterns}")

    if not parts:
        return f"No memory found for: {query}"

    return "\n\n".join(parts)


def _exec_remember(args: dict) -> str:
    """Store a fact in long-term memory."""
    category = args.get("category", "topic")
    subject = args.get("subject", "")
    fact = args.get("fact", "")
    if not subject or not fact:
        return "Error: need both subject and fact to remember"

    # If it's an entity, use entity tracking
    entity_types = {"person", "organization", "country", "event"}
    if category in entity_types:
        on_entity_mentioned(category, subject, facts=[fact])
        return f"Remembered {category} '{subject}': {fact}"

    # Otherwise store as semantic fact
    on_fact_learned(category, subject, fact, source="user_request")
    return f"Remembered [{category}] {subject}: {fact}"


def _exec_team_task(args: dict) -> str:
    """Delegate a task to the multi-model agent team."""
    task = args.get("task", "")
    preset = args.get("preset", "full")
    if not task:
        return "Error: empty task"

    try:
        from team import team_research, team_write_post, team_code, team_full

        if preset == "research":
            result = team_research(task)
        elif preset == "write_post":
            result = team_write_post(task)
        elif preset == "code":
            result = team_code(task)
        else:
            result = team_full(task)

        agents = ", ".join(result.get("agents_used", []))
        answer = result.get("answer", "No answer produced.")
        return f"[Team used: {agents}]\n\n{answer}"
    except Exception as e:
        logger.exception("Team task failed")
        return f"Team task failed: {e}. Answering directly instead."


def _exec_get_preferences(args: dict, mem: Memory) -> str:
    prefs = mem.get_all_preferences()
    if not prefs:
        return "No preferences set."
    return "\n".join(f"{k}: {v}" for k, v in prefs.items()
                     if not k.startswith("telegram_") and k != "sports_bot_state")


# --------------------------------------------------------------------------
# Tool dispatcher
# --------------------------------------------------------------------------

def execute_tool(name: str, args: dict, mem: Memory, pending_posts: list) -> str:
    """Execute a tool call and return the result as a string."""
    try:
        if name == "web_search":
            return _exec_web_search(args)
        elif name == "search_notes":
            return _exec_search_notes(args, mem)
        elif name == "save_note":
            return _exec_save_note(args, mem)
        elif name == "list_projects":
            return _exec_list_projects(mem)
        elif name == "draft_post":
            return _exec_draft_post(args, mem, pending_posts)
        elif name == "generate_image_tool":
            return _exec_generate_image_tool(args)
        elif name == "get_current_time":
            return _exec_get_current_time(args)
        elif name == "get_preferences":
            return _exec_get_preferences(args, mem)
        elif name == "recall_memory":
            return _exec_recall_memory(args)
        elif name == "remember":
            return _exec_remember(args)
        elif name == "team_task":
            return _exec_team_task(args)
        else:
            return f"Unknown tool: {name}"
    except Exception as e:
        logger.exception(f"Tool {name} raised an exception")
        return f"Tool error ({name}): {e}"


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------

def run_agent(user_message: str, mem: Memory, session_id: str = "default",
              system_prompt: str = None, provider: str = "auto",
              extra_context: str = None) -> tuple[str, list[dict]]:
    """
    Run the agent loop for a single user message.

    Returns:
        (reply_text, pending_posts) - the text reply and any posts queued for approval

    The agent:
    1. Loads recent conversation history from memory
    2. Sends the message + tools to the LLM
    3. If the LLM calls tools, executes them and feeds results back
    4. Repeats until the LLM gives a text response or hits max iterations
    """
    pending_posts = []

    # Build messages with conversation history
    messages = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    # Inject recent conversation history (last 20 messages)
    history = mem.get_recent_messages(session_id=session_id, limit=20)
    for msg in history:
        role = msg["role"]
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": msg["content"]})

    # Add extra context (notes, preferences) if provided
    if extra_context:
        messages.append({
            "role": "system",
            "content": f"Context from your knowledge base:\n{extra_context}"
        })

    # Inject long-term memory context
    try:
        am = get_agent_memory()
        memory_ctx = am.build_memory_context(query=user_message, max_tokens=1000)
        if memory_ctx:
            messages.append({
                "role": "system",
                "content": f"Your long-term memory (learned from past interactions):\n{memory_ctx}"
            })
    except Exception as e:
        logger.debug(f"Agent memory context failed (non-critical): {e}")

    # Add the new user message
    messages.append({"role": "user", "content": user_message})

    # Agent loop
    for iteration in range(MAX_TOOL_ITERATIONS):
        try:
            response = chat_completion(messages, tools=TOOLS, provider=provider)
        except AllProvidersFailedError:
            return ("Every AI provider failed just now — try again in a moment.", pending_posts)

        # Check if the model wants to call tools
        tool_calls = response.get("tool_calls")
        content = response.get("content", "")

        if not tool_calls:
            # No tool calls — we have the final answer
            reply = content.strip() if content else ""

            # Check if the HF fallback embedded a JSON tool call in text
            if reply.startswith('{"tool_call"'):
                try:
                    parsed = json.loads(reply)
                    tc = parsed.get("tool_call", {})
                    name = tc.get("name", "")
                    args = tc.get("arguments", {})
                    if name:
                        result = execute_tool(name, args, mem, pending_posts)
                        messages.append({"role": "assistant", "content": reply})
                        messages.append({"role": "user", "content": f"Tool result ({name}): {result}"})
                        continue
                except json.JSONDecodeError:
                    pass

            return (reply if reply else "I processed that but have nothing to add.", pending_posts)

        # Execute each tool call
        # Add the assistant message with tool calls to history
        messages.append(response)

        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except json.JSONDecodeError:
                args = {}

            tool_id = tc.get("id", f"call_{name}")
            result = execute_tool(name, args, mem, pending_posts)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_id,
                "content": result,
            })

        logger.info(f"Agent iteration {iteration + 1}: executed {len(tool_calls)} tool(s)")

    # Hit max iterations
    return ("I ran out of steps trying to answer that. Here's what I found so far — ask me to continue if needed.", pending_posts)


def maybe_summarize_session(mem: Memory, session_id: str = "default"):
    """Auto-summarize conversation every N messages for long-term memory."""
    try:
        messages = mem.get_recent_messages(session_id=session_id, limit=SUMMARIZE_EVERY_N)
        if len(messages) >= SUMMARIZE_EVERY_N:
            on_conversation_end(session_id, messages)
    except Exception as e:
        logger.debug(f"Auto-summarize failed (non-critical): {e}")


def build_context(mem: Memory) -> str:
    """Build extra context from notes and preferences to inject into the agent."""
    parts = []

    # Relevant preferences
    prefs = mem.get_all_preferences()
    pref_items = {k: v for k, v in prefs.items()
                  if not k.startswith("telegram_") and k != "sports_bot_state"
                  and not k.startswith("news_monitor_")}
    if pref_items:
        parts.append("Your preferences: " + ", ".join(f"{k}={v}" for k, v in pref_items.items()))

    # Recent notes (titles only, to save tokens)
    notes = mem.list_notes()
    if notes:
        note_list = "; ".join(f"'{n['title']}'" for n in notes[:15])
        parts.append(f"You have {len(notes)} saved notes. Recent: {note_list}")

    # Projects
    projects = mem.list_projects()
    if projects:
        proj_list = ", ".join(p["name"] for p in projects)
        parts.append(f"Projects: {proj_list}")

    return "\n".join(parts) if parts else ""
