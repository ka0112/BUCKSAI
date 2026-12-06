"""
BUCKS Mind Maps
================
Two-step mind map generation, shared by both app.py (Streamlit) and
telegram_bot.py:

    1. generate_outline(topic)       -> a JSON tree {"title", "children": [...]}
       (call again with feedback= to revise it)
    2. outline_to_text(outline)      -> a readable indented outline for the
       user to review/approve before anything gets rendered
    3. render_mindmap_png(outline)   -> the final PNG, only once the user
       has approved the outline in step 2

Splitting it this way means the (slower, sometimes-wrong) LLM step is
cheap to redo based on feedback, and the (fast, deterministic) rendering
step only ever runs once per approved outline.
"""

import io
import json
import logging

from providers import generate_text

logger = logging.getLogger("bucks.mindmap")

MAX_TITLE_WORDS = 6

SYSTEM_PROMPT = (
    "You produce mind map outlines as STRICT JSON only - no prose, no "
    "markdown code fences, no commentary before or after. "
    'Schema: {"title": "<central topic>", "children": [ {"title": "...", '
    '"children": [ ... ] }, ... ] }. '
    "Use 3-6 top-level branches. Each branch may have up to 4 sub-points. "
    "Go at most 3 levels deep total (root, branch, sub-point). "
    f"Keep every title short - {MAX_TITLE_WORDS} words or fewer."
)


class MindMapError(Exception):
    """Outline generation or parsing failed - caller should show this to the user."""


def _parse_outline_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # The model sometimes wraps the JSON in a sentence despite the
        # instruction not to - fall back to grabbing the outermost braces.
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise MindMapError("The model didn't return anything that looks like JSON.")
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError as e:
            raise MindMapError(f"Couldn't parse the outline as JSON: {e}")

    if not isinstance(data, dict) or "title" not in data:
        raise MindMapError("The outline JSON is missing a 'title' field.")
    data.setdefault("children", [])
    return data


def generate_outline(topic: str, feedback: str = None, previous: dict = None, provider: str = "auto") -> dict:
    """
    Ask the LLM for a mind map outline. Pass `feedback` + `previous` to
    revise an existing outline instead of starting fresh. `provider`
    forwards to providers.generate_text (e.g. "groq", "huggingface").
    """
    if feedback and previous:
        user_prompt = (
            f"Here is the current mind map outline as JSON:\n{json.dumps(previous)}\n\n"
            f"The user asked for this change: {feedback}\n\n"
            "Return the FULL updated outline using the same JSON schema - "
            "not just the changed part."
        )
    else:
        user_prompt = f"Create a mind map outline for: {topic}"

    raw = generate_text(user_prompt, system_prompt=SYSTEM_PROMPT, provider=provider)
    return _parse_outline_json(raw)


def outline_to_text(node: dict, depth: int = 0) -> str:
    """Readable indented outline for the user to approve or ask to change."""
    prefix = "  " * depth
    bullet = "🧠 " if depth == 0 else ("• " if depth == 1 else "- ")
    lines = [f"{prefix}{bullet}{node.get('title', '').strip()}"]
    for child in node.get("children", []) or []:
        lines.append(outline_to_text(child, depth + 1))
    return "\n".join(lines)


def _count_leaves(node: dict) -> int:
    children = node.get("children") or []
    if not children:
        return 1
    return sum(_count_leaves(c) for c in children)


def render_mindmap_png(outline: dict, dpi: int = 150) -> bytes:
    """Render an approved outline as a radial mind map PNG. Returns raw bytes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from math import cos, sin, pi

    positions = {}  # id(node) -> (x, y, depth, title)
    edges = []      # (x1, y1, x2, y2)
    radial_step = 3.4

    def layout(node, depth, angle_start, angle_end, parent_xy=None):
        angle_mid = (angle_start + angle_end) / 2
        radius = depth * radial_step
        x, y = radius * cos(angle_mid), radius * sin(angle_mid)
        positions[id(node)] = (x, y, depth, node.get("title", "").strip())
        if parent_xy is not None:
            edges.append((parent_xy[0], parent_xy[1], x, y))

        children = node.get("children") or []
        if children:
            counts = [_count_leaves(c) for c in children]
            total = sum(counts) or 1
            cursor = angle_start
            for child, count in zip(children, counts):
                span = (angle_end - angle_start) * (count / total)
                layout(child, depth + 1, cursor, cursor + span, (x, y))
                cursor += span

    layout(outline, depth=0, angle_start=0, angle_end=2 * pi)

    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=dpi)
    fig.patch.set_facecolor("#1E222D")
    ax.set_facecolor("#1E222D")
    ax.set_aspect("equal")
    ax.axis("off")

    for x1, y1, x2, y2 in edges:
        ax.plot([x1, x2], [y1, y2], color="#555A6B", linewidth=1.3, zorder=1)

    palette = ["#00FFAA", "#4C9AFF", "#FFAB4C", "#FF6B6B", "#B15CFF"]
    for x, y, depth, title in positions.values():
        color = palette[depth % len(palette)]
        fontsize = max(15 - depth * 2, 8)
        ax.text(
            x, y, title,
            ha="center", va="center", fontsize=fontsize,
            color="#1E222D" if depth == 0 else "#FFFFFF",
            fontweight="bold" if depth <= 1 else "normal",
            bbox=dict(
                boxstyle="round,pad=0.5",
                fc=color,
                ec="none",
                alpha=1.0 if depth == 0 else 0.85,
            ),
            zorder=2,
        )

    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    margin = 2.2
    ax.set_xlim(min(xs) - margin, max(xs) + margin)
    ax.set_ylim(min(ys) - margin, max(ys) + margin)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


if __name__ == "__main__":
    # Quick smoke test - run `python mindmap.py` (needs GROQ_API_KEY or
    # HUGGINGFACE_API_KEY set) to sanity-check outline + render end to end.
    demo_outline = generate_outline("Launching a small coffee shop")
    print(outline_to_text(demo_outline))
    png_bytes = render_mindmap_png(demo_outline)
    with open("mindmap_smoke_test.png", "wb") as f:
        f.write(png_bytes)
    print(f"\nWrote mindmap_smoke_test.png - {len(png_bytes)} bytes")
