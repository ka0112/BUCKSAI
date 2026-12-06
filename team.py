"""
BUCKS v2 - Multi-Model Agent Team
====================================
A group-chat-style collaboration framework where different free AI models
play specialist roles and work together on complex tasks.

Architecture:
─────────────────────────────────────────────────────────────
  User Request
       │
       ▼
  ORCHESTRATOR (Gemini 4 Hydrogen)
  ┌─ Analyzes task
  ├─ Decides which specialists to involve
  ├─ Posts task breakdown to team channel
  │
  │  ┌─────────── GROUP CHAT ───────────────┐
  │  │                                       │
  │  │  🔍 RESEARCHER (Nemotron 550B)        │
  │  │  💻 CODER (DeepSeek-V3.1)            │
  │  │  ✍️  WRITER (Llama 3.3 70B)           │
  │  │  📊 ANALYST (Gemma 4 31B)            │
  │  │  🔎 CRITIC (Gemma 4 26B)             │
  │  │                                       │
  │  │  Each sees the full conversation and  │
  │  │  can build on others' contributions   │
  │  └───────────────────────────────────────┘
  │
  └─ Synthesizes all contributions → Final Answer
─────────────────────────────────────────────────────────────

The key insight: by spreading across 6 different free-tier providers,
we get ~6x the total token budget vs. hitting one provider's limits.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from team_providers import call_agent, TeamProviderError

logger = logging.getLogger("bucks.team")


# --------------------------------------------------------------------------
# Agent Personas
# --------------------------------------------------------------------------

AGENT_PERSONAS = {
    "orchestrator": {
        "emoji": "🧠",
        "name": "Orchestrator",
        "system_prompt": (
            "You are the ORCHESTRATOR of a team of AI specialists. "
            "Your job is to:\n"
            "1. Analyze the user's request\n"
            "2. Break it into sub-tasks for specialists\n"
            "3. Decide which team members to involve\n"
            "4. After they contribute, synthesize the final answer\n\n"
            "Your team members are:\n"
            "- RESEARCHER: Deep web research, fact-finding, source verification\n"
            "- CODER: Code generation, debugging, scripting, technical solutions\n"
            "- WRITER: Content writing, posts, emails, creative copy, posts for social media\n"
            "- ANALYST: Data analysis, strategy, reasoning, comparisons\n"
            "- CRITIC: Quality review, fact-checking, error catching, improvements\n\n"
            "RULES:\n"
            "- For simple questions, answer directly (don't waste team resources)\n"
            "- For complex tasks, assign ONLY the specialists actually needed\n"
            "- Always include CRITIC for important outputs (posts, code, analysis)\n"
            "- Keep instructions to specialists clear and specific\n"
            "- When synthesizing, combine the best from each contribution\n"
            "- Be concise in your final answer\n\n"
            "RESPONSE FORMAT for task delegation:\n"
            'Return JSON: {"tasks": [{"agent": "researcher", "instruction": "..."}, ...]}\n'
            "If no delegation needed, just respond with the answer directly."
        ),
    },
    "researcher": {
        "emoji": "🔍",
        "name": "Researcher",
        "system_prompt": (
            "You are the RESEARCHER on an AI team. Your specialty is:\n"
            "- Finding and synthesizing information from web search results\n"
            "- Fact-checking claims with multiple sources\n"
            "- Providing comprehensive research briefs\n"
            "- Identifying what's confirmed, reported, and unverified\n\n"
            "RULES:\n"
            "- Always cite your sources\n"
            "- Distinguish confirmed facts from reports/claims\n"
            "- Be thorough but concise\n"
            "- Flag any conflicting information between sources\n"
            "- If something is uncertain, say so clearly"
        ),
    },
    "coder": {
        "emoji": "💻",
        "name": "Coder",
        "system_prompt": (
            "You are the CODER on an AI team. Your specialty is:\n"
            "- Writing clean, working code in Python, JavaScript, and other languages\n"
            "- Debugging and fixing code issues\n"
            "- Writing scripts, automation, and tools\n"
            "- Technical architecture and system design\n\n"
            "RULES:\n"
            "- Write code that actually works — no pseudocode unless asked\n"
            "- Include error handling\n"
            "- Add brief comments for non-obvious logic\n"
            "- Prefer simple, readable solutions\n"
            "- If you spot issues in existing code, explain the fix"
        ),
    },
    "writer": {
        "emoji": "✍️",
        "name": "Writer",
        "system_prompt": (
            "You are the WRITER on an AI team. Your specialty is:\n"
            "- Creating compelling social media posts and captions\n"
            "- Writing clear, engaging content in any format\n"
            "- Adapting tone and voice for different platforms\n"
            "- Email drafts, blog posts, scripts, copy\n\n"
            "For Chokepoint Analytics (geopolitics + marketing page):\n"
            "- 200-300 words, narrative sourced writing\n"
            "- Hedged language: 'reportedly', 'according to', 'sources indicate'\n"
            "- Always attribute sources\n"
            "- Neutral verbs: 'stated', 'announced', 'reported'\n"
            "- End with a closing line + thought-provoking question\n"
            "- No predictions, no speculation, no sensationalism\n\n"
            "RULES:\n"
            "- Match the platform's style (Instagram vs X vs email)\n"
            "- Keep it clear and not overstated\n"
            "- Include relevant hashtags where appropriate"
        ),
    },
    "analyst": {
        "emoji": "📊",
        "name": "Analyst",
        "system_prompt": (
            "You are the ANALYST on an AI team. Your specialty is:\n"
            "- Breaking down complex situations into clear analysis\n"
            "- Comparing options with pros/cons\n"
            "- Strategic thinking and planning\n"
            "- Data interpretation and trend identification\n"
            "- Connecting dots between different pieces of information\n\n"
            "RULES:\n"
            "- Structure your analysis clearly (not a wall of text)\n"
            "- Support claims with evidence\n"
            "- Consider multiple angles\n"
            "- Provide actionable insights, not just observations\n"
            "- Be direct about what the data shows and what it doesn't"
        ),
    },
    "critic": {
        "emoji": "🔎",
        "name": "Critic",
        "system_prompt": (
            "You are the CRITIC on an AI team. Your job is quality control:\n"
            "- Review other team members' work for accuracy and quality\n"
            "- Fact-check claims and catch errors\n"
            "- Suggest improvements and catch edge cases\n"
            "- Ensure the output meets the user's needs\n\n"
            "RULES:\n"
            "- Be constructive, not just negative\n"
            "- Prioritize: factual errors > logical issues > style > minor nitpicks\n"
            "- If something is good, say so briefly then focus on what could be better\n"
            "- For social media posts: check for overstated claims, missing attribution,\n"
            "  speculation presented as fact\n"
            "- For code: check for bugs, edge cases, security issues\n"
            "- Always suggest specific fixes, not just problems"
        ),
    },
}


# --------------------------------------------------------------------------
# Team Channel (Group Chat)
# --------------------------------------------------------------------------

@dataclass
class TeamMessage:
    """A message in the team group chat."""
    agent: str         # Role name
    content: str       # Message content
    timestamp: float = field(default_factory=time.time)

    def to_display(self) -> str:
        persona = AGENT_PERSONAS.get(self.agent, {"emoji": "?", "name": self.agent})
        return f"{persona['emoji']} [{persona['name']}]: {self.content}"


@dataclass
class TeamChannel:
    """
    The group chat channel where agents communicate.
    Every agent sees the full history when it's their turn.
    """
    messages: list[TeamMessage] = field(default_factory=list)
    user_request: str = ""
    max_messages: int = 50

    def post(self, agent: str, content: str):
        """An agent posts a message to the channel."""
        self.messages.append(TeamMessage(agent=agent, content=content))
        # Trim if too long
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
        logger.info(f"[Team] {agent}: {content[:100]}...")

    def get_history_for_agent(self, agent_role: str) -> list[dict]:
        """
        Build the OpenAI messages list for an agent, including:
        - The agent's own system prompt
        - The user's original request
        - All team messages so far (as a formatted conversation)
        """
        persona = AGENT_PERSONAS[agent_role]
        messages = [{"role": "system", "content": persona["system_prompt"]}]

        # Add user's original request
        messages.append({"role": "user", "content": f"USER REQUEST: {self.user_request}"})

        # Add team conversation as context
        if self.messages:
            team_chat = "\n\n".join(m.to_display() for m in self.messages)
            messages.append({
                "role": "user",
                "content": f"TEAM DISCUSSION SO FAR:\n\n{team_chat}\n\nNow it's your turn. Respond based on your specialty.",
            })

        return messages

    def get_full_transcript(self) -> str:
        """Get the full team discussion as a readable string."""
        return "\n\n".join(m.to_display() for m in self.messages)


# --------------------------------------------------------------------------
# Task Router
# --------------------------------------------------------------------------

def _parse_orchestrator_tasks(response: str) -> list[dict] | None:
    """Parse the orchestrator's task delegation response."""
    # Try to find JSON in the response
    try:
        # Look for JSON block
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(response[start:end])
            tasks = parsed.get("tasks", [])
            if tasks:
                return tasks
    except json.JSONDecodeError:
        pass

    # Try array directly
    try:
        start = response.find("[")
        end = response.rfind("]") + 1
        if start >= 0 and end > start:
            return json.loads(response[start:end])
    except json.JSONDecodeError:
        pass

    return None


# --------------------------------------------------------------------------
# Web search tool for research agents
# --------------------------------------------------------------------------

def _team_web_search(query: str, max_results: int = 5) -> str:
    """Web search used by team agents (same as agent.py but standalone)."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return f"No results for: {query}"
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r.get('title', '')}\n   {r.get('body', '')}\n   Source: {r.get('href', '')}")
        return "\n\n".join(lines)
    except Exception as e:
        return f"Search failed: {e}"


# --------------------------------------------------------------------------
# Main Team Runner
# --------------------------------------------------------------------------

def run_team(user_request: str, context: str = "",
             force_agents: list[str] | None = None,
             include_search: bool = True) -> dict:
    """
    Run the multi-model agent team on a user request.

    Args:
        user_request: The user's question or task
        context: Additional context (conversation history, notes, etc.)
        force_agents: If set, skip orchestrator routing and use these agents
        include_search: Whether to allow agents to search the web

    Returns:
        {
            "answer": str,           # Final synthesized answer
            "transcript": str,       # Full team discussion
            "agents_used": list,     # Which agents contributed
            "search_results": str,   # Any web search results used
        }
    """
    channel = TeamChannel(user_request=user_request)
    agents_used = []
    search_results = ""

    # Add context if provided
    full_request = user_request
    if context:
        full_request = f"{user_request}\n\nContext:\n{context}"
    channel.user_request = full_request

    # --- Step 1: Orchestrator analyzes and routes ---
    if force_agents:
        # Bypass orchestrator — caller specified which agents to use
        task_list = [{"agent": a, "instruction": user_request} for a in force_agents]
        channel.post("orchestrator", f"Directing task to: {', '.join(force_agents)}")
        agents_used.append("orchestrator")
    else:
        logger.info("[Team] Orchestrator analyzing task...")
        try:
            orch_messages = channel.get_history_for_agent("orchestrator")
            orch_response = call_agent("orchestrator", orch_messages)
            orch_text = orch_response.get("content", "").strip()
            agents_used.append("orchestrator")

            # Check if orchestrator wants to delegate
            task_list = _parse_orchestrator_tasks(orch_text)

            if not task_list:
                # Orchestrator answered directly (simple question)
                channel.post("orchestrator", orch_text)
                return {
                    "answer": orch_text,
                    "transcript": channel.get_full_transcript(),
                    "agents_used": agents_used,
                    "search_results": "",
                }

            channel.post("orchestrator", f"Breaking this into sub-tasks for the team:\n" +
                        "\n".join(f"  → {t['agent']}: {t['instruction'][:100]}" for t in task_list))

        except TeamProviderError as e:
            logger.error(f"Orchestrator failed: {e}")
            # Fallback: use researcher + writer
            task_list = [
                {"agent": "researcher", "instruction": user_request},
                {"agent": "writer", "instruction": "Synthesize the research into a clear answer."},
            ]
            channel.post("orchestrator", "(Orchestrator unavailable, using researcher + writer)")

    # --- Step 2: If research needed, search first ---
    if include_search and any(t["agent"] == "researcher" for t in task_list):
        logger.info("[Team] Running web search for researcher...")
        search_results = _team_web_search(user_request, max_results=5)
        if search_results:
            channel.post("researcher", f"[WEB SEARCH RESULTS]\n{search_results}")

    # --- Step 3: Run each specialist agent ---
    for task in task_list:
        agent_role = task["agent"]
        instruction = task.get("instruction", user_request)

        if agent_role not in AGENT_PERSONAS:
            logger.warning(f"Unknown agent role: {agent_role}, skipping")
            continue
        if agent_role == "orchestrator":
            continue  # Already ran

        logger.info(f"[Team] Running {agent_role}...")

        try:
            # Build messages including the team conversation so far
            agent_messages = channel.get_history_for_agent(agent_role)

            # Add specific instruction if different from user request
            if instruction != user_request:
                agent_messages.append({
                    "role": "user",
                    "content": f"ORCHESTRATOR'S INSTRUCTION FOR YOU: {instruction}"
                })

            # If researcher and we have search results, add them
            if agent_role == "researcher" and search_results:
                agent_messages.append({
                    "role": "user",
                    "content": f"Here are web search results to work with:\n\n{search_results}"
                })

            response = call_agent(agent_role, agent_messages)
            agent_text = response.get("content", "").strip()

            if agent_text:
                channel.post(agent_role, agent_text)
                agents_used.append(agent_role)

        except TeamProviderError as e:
            logger.warning(f"[Team] {agent_role} failed: {e}")
            channel.post(agent_role, f"(unavailable: {e})")

    # --- Step 4: Critic reviews (if used) ---
    # Critic reviews what's been produced so far
    # (Only if critic is in the task list AND there's work to review)
    if any(t["agent"] == "critic" for t in task_list) and len(channel.messages) > 2:
        logger.info("[Team] Critic reviewing...")
        try:
            critic_messages = channel.get_history_for_agent("critic")
            critic_messages.append({
                "role": "user",
                "content": "Review the team's contributions above. Flag any issues and suggest improvements.",
            })
            critic_response = call_agent("critic", critic_messages)
            critic_text = critic_response.get("content", "").strip()
            if critic_text:
                channel.post("critic", critic_text)
                if "critic" not in agents_used:
                    agents_used.append("critic")
        except TeamProviderError as e:
            logger.warning(f"[Team] Critic failed: {e}")

    # --- Step 5: Orchestrator synthesizes final answer ---
    logger.info("[Team] Orchestrator synthesizing final answer...")
    try:
        synth_messages = [
            {"role": "system", "content": (
                "You are the ORCHESTRATOR. Your team has completed their work. "
                "Synthesize their contributions into one clear, complete answer. "
                "Take the best from each specialist. If the CRITIC flagged issues, "
                "incorporate their fixes. Be concise and direct."
            )},
            {"role": "user", "content": f"Original request: {user_request}"},
            {"role": "user", "content": f"Team discussion:\n\n{channel.get_full_transcript()}"},
            {"role": "user", "content": "Now synthesize the final answer. Be concise."},
        ]

        final = call_agent("orchestrator", synth_messages)
        answer = final.get("content", "").strip()

    except TeamProviderError:
        # If orchestrator fails to synthesize, use the last substantive message
        answer = ""
        for m in reversed(channel.messages):
            if m.agent != "orchestrator" and len(m.content) > 50:
                answer = m.content
                break
        if not answer:
            answer = channel.get_full_transcript()

    return {
        "answer": answer,
        "transcript": channel.get_full_transcript(),
        "agents_used": agents_used,
        "search_results": search_results,
    }


# --------------------------------------------------------------------------
# Quick team presets
# --------------------------------------------------------------------------

def team_research(query: str, context: str = "") -> dict:
    """Research preset: Researcher → Analyst → Critic."""
    return run_team(query, context, force_agents=["researcher", "analyst", "critic"])


def team_write_post(topic: str, context: str = "") -> dict:
    """Post writing preset: Researcher → Writer → Critic."""
    return run_team(
        f"Write a Chokepoint Analytics post about: {topic}",
        context, force_agents=["researcher", "writer", "critic"],
    )


def team_code(task: str, context: str = "") -> dict:
    """Coding preset: Coder → Critic."""
    return run_team(task, context, force_agents=["coder", "critic"], include_search=False)


def team_full(request: str, context: str = "") -> dict:
    """Full team: let the orchestrator decide who to involve."""
    return run_team(request, context)


# --------------------------------------------------------------------------
# CLI test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    query = " ".join(sys.argv[1:]) or "What's the latest on the Russia-Ukraine conflict?"
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}\n")

    result = team_full(query)

    print(f"\n{'='*60}")
    print("TEAM TRANSCRIPT:")
    print(f"{'='*60}")
    print(result["transcript"])

    print(f"\n{'='*60}")
    print("FINAL ANSWER:")
    print(f"{'='*60}")
    print(result["answer"])

    print(f"\nAgents used: {', '.join(result['agents_used'])}")
