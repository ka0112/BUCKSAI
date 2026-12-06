"""
BUCKS v2 - Telegram Bot
========================
Upgraded with:
- Agent loop (tool-calling) instead of fixed pipeline
- Conversation history passed to the model
- Allow-list enforcement (TELEGRAM_ALLOWED_USER_IDS)
- Approve/reject inline keyboards for social media posts
- Instagram auto-posting after approval
- Voice input/output preserved
"""

import asyncio
import json
import logging
import os

from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application, CallbackQueryHandler, CommandHandler,
    ContextTypes, MessageHandler, filters,
)

from agent import build_context, run_agent
from agent_memory import on_post_feedback, get_agent_memory
from instagram import publish_to_instagram
from memory import Memory
from persona import build_system_prompt
from providers import (
    AllProvidersFailedError, TEXT_PROVIDER_CHOICES, IMAGE_PROVIDER_CHOICES,
    generate_image, edit_image, synthesize_speech, transcribe_audio,
)

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bucks.telegram")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
RUN_MODE = os.getenv("RUN_MODE", "webhook").lower()  # default to webhook for Render
WEBHOOK_URL = os.getenv("WEBHOOK_URL")
PORT = int(os.getenv("PORT", "10000"))

# Access control
ALLOWED_USER_IDS: set[int] = set()
_raw = os.getenv("TELEGRAM_ALLOWED_USER_IDS", "")
for _id in _raw.split(","):
    _id = _id.strip()
    if _id.isdigit():
        ALLOWED_USER_IDS.add(int(_id))

VOICE_REPLY_HINT = (
    " Your reply will be read aloud by text-to-speech, so write in plain "
    "spoken sentences - no markdown, no bullet points, no headers, no code blocks."
)

mem = Memory()


# --------------------------------------------------------------------------
# Access control
# --------------------------------------------------------------------------

def _is_allowed(user_id: int) -> bool:
    """Check if a user is in the allow-list. If no IDs configured, block everyone."""
    if not ALLOWED_USER_IDS:
        logger.warning(f"No TELEGRAM_ALLOWED_USER_IDS set - blocking user {user_id}")
        return False
    return user_id in ALLOWED_USER_IDS


async def _check_access(update: Update) -> bool:
    """Returns True if allowed, sends rejection and returns False if not."""
    user_id = update.effective_user.id
    if _is_allowed(user_id):
        return True
    logger.warning(f"Blocked unauthorized user: {user_id} ({update.effective_user.username})")
    await update.message.reply_text(
        "⛔ You're not authorized to use this bot. "
        "If you're the owner, add your Telegram user ID to TELEGRAM_ALLOWED_USER_IDS."
    )
    return False


# --------------------------------------------------------------------------
# Session helpers
# --------------------------------------------------------------------------

def _session_id(chat_id: int) -> str:
    return f"telegram_{chat_id}"


def _voice_reply_enabled(chat_id: int) -> bool:
    return mem.get_preference(f"telegram_voice_reply_{chat_id}", "on") != "off"


# --------------------------------------------------------------------------
# Core: agent-powered reply
# --------------------------------------------------------------------------

async def _handle_input(update: Update, context: ContextTypes.DEFAULT_TYPE,
                        user_text: str, voice_in: bool):
    chat_id = update.effective_chat.id
    session_id = _session_id(chat_id)

    # Save user message
    mem.save_message("user", user_text, session_id=session_id)

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    # Build system prompt with voice hint if needed
    system_prompt = build_system_prompt(mem, extra=VOICE_REPLY_HINT if voice_in else None)

    # Build context from notes/preferences
    extra_context = build_context(mem)

    # Get text provider preference
    provider = mem.get_preference("text_provider", "auto")

    # Run the agent loop
    reply, pending_posts = await asyncio.to_thread(
        run_agent, user_text, mem, session_id, system_prompt, provider, extra_context
    )

    # Save assistant reply
    mem.save_message("assistant", reply, session_id=session_id)

    # Send the text reply
    # Split long messages (Telegram 4096 char limit)
    for chunk in _split_message(reply):
        await update.message.reply_text(chunk)

    # Send voice reply if applicable
    if voice_in and _voice_reply_enabled(chat_id):
        try:
            await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.RECORD_VOICE)
            audio_bytes = await asyncio.to_thread(synthesize_speech, reply[:1000])
            await update.message.reply_voice(voice=audio_bytes)
        except Exception as e:
            logger.warning(f"TTS reply failed: {e}")

    # Send approval requests for any drafted posts
    for i, post in enumerate(pending_posts):
        await _send_post_for_approval(update, context, post, i)

    # Auto-summarize for long-term memory (non-blocking)
    try:
        from agent import maybe_summarize_session
        await asyncio.to_thread(maybe_summarize_session, session_id, mem)
    except Exception:
        logger.debug("Memory auto-summarize failed (non-critical)")


def _split_message(text: str, limit: int = 4000) -> list[str]:
    """Split a long message into chunks that fit Telegram's limit."""
    if len(text) <= limit:
        return [text]
    chunks = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        # Find a good split point
        split_at = text.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = text.rfind(" ", 0, limit)
        if split_at == -1:
            split_at = limit
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip()
    return chunks


# --------------------------------------------------------------------------
# Post approval flow
# --------------------------------------------------------------------------

async def _send_post_for_approval(update: Update, context: ContextTypes.DEFAULT_TYPE,
                                   post: dict, index: int):
    """Send a drafted post with approve/reject buttons."""
    chat_id = update.effective_chat.id

    platform_emoji = {"instagram": "📸", "x": "🐦", "both": "📸🐦"}.get(post["platform"], "📱")

    text = (
        f"{platform_emoji} **Post Draft for {post['platform'].upper()}**\n\n"
        f"📰 Topic: {post['topic']}\n\n"
        f"📝 Caption:\n{post['caption']}\n"
    )
    if post.get("hashtags"):
        text += f"\n{post['hashtags']}"
    if post.get("image_prompt"):
        src = "🎨 AI-generated" if post.get("image_source") == "generate" else "🔍 Web search"
        text += f"\n\n🖼️ Image ({src}): {post['image_prompt']}"

    # Store the post data in callback data
    callback_data = json.dumps({"action": "approve_post", "index": index})
    reject_data = json.dumps({"action": "reject_post", "index": index})

    # Store pending post in context
    if "pending_posts" not in context.chat_data:
        context.chat_data["pending_posts"] = {}
    context.chat_data["pending_posts"][str(index)] = post

    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Approve & Post", callback_data=callback_data),
            InlineKeyboardButton("❌ Reject", callback_data=reject_data),
        ]
    ])

    await context.bot.send_message(
        chat_id=chat_id,
        text=text,
        reply_markup=keyboard,
        parse_mode="Markdown",
    )


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle approve/reject button presses."""
    query = update.callback_query
    await query.answer()

    # Check access
    if not _is_allowed(query.from_user.id):
        await query.edit_message_text("⛔ Unauthorized.")
        return

    try:
        data = json.loads(query.data)
    except json.JSONDecodeError:
        await query.edit_message_text("Error: invalid callback data.")
        return

    action = data.get("action")
    index = str(data.get("index", ""))

    pending = context.chat_data.get("pending_posts", {})
    post = pending.get(index)

    if not post:
        await query.edit_message_text("This post has already been processed.")
        return

    if action == "reject_post":
        # Record feedback for agent learning
        try:
            on_post_feedback(
                post.get("topic", ""),
                post.get("caption", ""),
                "rejected",
            )
        except Exception:
            logger.debug("Memory feedback recording failed (non-critical)")
        del pending[index]
        await query.edit_message_text("❌ Post rejected and discarded.")
        return

    if action == "approve_post":
        await query.edit_message_text("⏳ Approved! Publishing...")

        platform = post.get("platform", "both")
        caption = post.get("caption", "")
        hashtags = post.get("hashtags", "")
        full_caption = f"{caption}\n\n{hashtags}".strip() if hashtags else caption

        # Generate or find image
        image_bytes = None
        image_url = None
        if post.get("image_prompt"):
            if post.get("image_source") == "generate":
                try:
                    image_bytes = await asyncio.to_thread(generate_image, post["image_prompt"])
                except AllProvidersFailedError:
                    await query.edit_message_text("✅ Approved but image generation failed. Post saved as note.")
                    mem.save_note(f"Post: {post['topic']}", full_caption)
                    del pending[index]
                    return
            else:
                # For web search images, we'd need to find and download
                # For now, generate as fallback
                try:
                    image_bytes = await asyncio.to_thread(generate_image, post["image_prompt"])
                except AllProvidersFailedError:
                    image_bytes = None

        results = []

        # Post to Instagram
        if platform in ("instagram", "both"):
            try:
                ig_result = await asyncio.to_thread(
                    publish_to_instagram, full_caption, image_bytes
                )
                results.append(f"📸 Instagram: {ig_result}")
            except Exception as e:
                results.append(f"📸 Instagram failed: {e}")

        # For X: save for manual posting (X API is paid)
        if platform in ("x", "both"):
            mem.save_note(
                f"X Post: {post['topic']}",
                f"{full_caption}\n\n[Manual post to X - API is paid]",
                project_id=_get_project_id("Chokepoint Analytics"),
            )
            results.append("🐦 X: Saved as note for manual posting (X API is paid)")

        # Save the post as a note for records
        mem.save_note(
            f"Posted: {post['topic']}",
            full_caption,
            project_id=_get_project_id("Chokepoint Analytics"),
        )

        # Record feedback for agent learning
        try:
            on_post_feedback(
                post.get("topic", ""),
                full_caption,
                "approved",
            )
        except Exception:
            logger.debug("Memory feedback recording failed (non-critical)")

        result_text = "✅ Post published!\n\n" + "\n".join(results)
        await query.edit_message_text(result_text)

        del pending[index]


def _get_project_id(name: str) -> int:
    """Get or create a project by name."""
    for p in mem.list_projects():
        if p["name"].lower() == name.lower():
            return p["id"]
    return mem.create_project(name, f"Auto-created: {name}")


# --------------------------------------------------------------------------
# Handlers
# --------------------------------------------------------------------------

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return
    await _handle_input(update, context, update.message.text, voice_in=False)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return

    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    voice = update.message.voice or update.message.audio
    tg_file = await voice.get_file()
    audio_bytes = bytes(await tg_file.download_as_bytearray())

    try:
        transcript = await asyncio.to_thread(transcribe_audio, audio_bytes, "voice.ogg")
    except AllProvidersFailedError:
        await update.message.reply_text("Couldn't transcribe that voice note. Try again or send text.")
        return

    transcript = transcript.strip()
    if not transcript:
        await update.message.reply_text("I couldn't make out any speech in that voice note.")
        return

    await update.message.reply_text(f'🎙️ Heard: "{transcript}"')
    await _handle_input(update, context, transcript, voice_in=True)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return

    chat_id = update.effective_chat.id
    caption = (update.message.caption or "").strip()
    if not caption:
        await update.message.reply_text(
            "Got the image! Send it again with a caption describing the edit you want."
        )
        return

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO)
    photo = update.message.photo[-1]
    tg_file = await photo.get_file()
    image_bytes = bytes(await tg_file.download_as_bytearray())

    try:
        result_bytes = await asyncio.to_thread(edit_image, caption, image_bytes)
    except AllProvidersFailedError as e:
        await update.message.reply_text(f"Image editing failed: {e}")
        return

    await update.message.reply_photo(photo=result_bytes, caption=caption)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return
    await update.message.reply_text(
        "⚡ BUCKS v2 here. I'm your Jarvis-type assistant.\n\n"
        "I can:\n"
        "• Search the web and answer questions with current info\n"
        "• Remember things in my notes and recall them later\n"
        "• Draft and post to Instagram (with your approval)\n"
        "• Draft X posts (saved for manual posting)\n"
        "• Generate and edit images\n"
        "• Take voice notes and reply with speech\n"
        "• Track sports scores automatically in the background\n"
        "• Monitor geopolitics/marketing news and suggest posts\n\n"
        "Commands:\n"
        "/reset - clear conversation history\n"
        "/status - check system status\n"
        "/voice on|off - toggle spoken replies\n"
        "/model - view or change AI model\n"
        "/image <desc> - generate an image\n"
        "/news - check latest news now\n"
        "/notes - list your saved notes\n"
        "/memory - view what I've learned over time\n"
    )


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return
    mem.clear_session(session_id=_session_id(update.effective_chat.id))
    await update.message.reply_text("Cleared this chat's conversation history.")


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return

    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    ist = now + timedelta(hours=5, minutes=30)

    text_prov = mem.get_preference("text_provider", "auto")
    img_prov = mem.get_preference("image_provider", "auto")

    ig_token = "✅ Set" if os.getenv("INSTAGRAM_ACCESS_TOKEN") else "❌ Not set"
    google_key = "✅ Set" if os.getenv("GOOGLE_AI_API_KEY") else "❌ Not set"

    notes_count = len(mem.list_notes())
    projects_count = len(mem.list_projects())

    await update.message.reply_text(
        f"🤖 BUCKS v2 Status\n\n"
        f"⏰ {ist.strftime('%Y-%m-%d %H:%M IST')}\n"
        f"🧠 Text model: {text_prov}\n"
        f"🖼️ Image model: {img_prov}\n"
        f"🔑 Google AI: {google_key}\n"
        f"📸 Instagram: {ig_token}\n"
        f"📝 Notes: {notes_count} | Projects: {projects_count}\n"
        f"🏟️ Sports bot: running in background\n"
        f"📰 News monitor: running in background\n"
        f"🧠 Agent memory: active (use /memory for details)"
    )


async def cmd_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return
    chat_id = update.effective_chat.id
    args = context.args
    if not args or args[0].lower() not in ("on", "off"):
        await update.message.reply_text("Usage: /voice on   or   /voice off")
        return
    mem.set_preference(f"telegram_voice_reply_{chat_id}", args[0].lower())
    await update.message.reply_text(f"Spoken voice replies turned {args[0].lower()}.")


_TEXT_PROVIDER_KEYS = {key for key, _label in TEXT_PROVIDER_CHOICES}
_IMAGE_PROVIDER_KEYS = {key for key, _label in IMAGE_PROVIDER_CHOICES}


async def cmd_model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return
    args = context.args
    if not args:
        text_choice = mem.get_preference("text_provider", "auto")
        image_choice = mem.get_preference("image_provider", "auto")
        text_options = ", ".join(k for k, _ in TEXT_PROVIDER_CHOICES)
        image_options = ", ".join(k for k, _ in IMAGE_PROVIDER_CHOICES)
        await update.message.reply_text(
            f"Text: {text_choice}\nImage: {image_choice}\n\n"
            f"/model text <{text_options}>\n"
            f"/model image <{image_options}>"
        )
        return

    kind = args[0].lower()
    if kind not in ("text", "image") or len(args) < 2:
        await update.message.reply_text("Usage: /model text google  or  /model image pollinations")
        return

    choice = args[1].lower()
    valid_keys = _TEXT_PROVIDER_KEYS if kind == "text" else _IMAGE_PROVIDER_KEYS
    if choice not in valid_keys:
        await update.message.reply_text(f"Unknown {kind} model. Options: {', '.join(sorted(valid_keys))}")
        return

    mem.set_preference(f"{kind}_provider", choice)
    await update.message.reply_text(f"{kind.capitalize()} model set to {choice}.")


async def cmd_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _check_access(update):
        return
    prompt = " ".join(context.args).strip()
    if not prompt:
        await update.message.reply_text("Usage: /image a neon-lit cyberpunk city at night")
        return

    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO)
    try:
        image_bytes = await asyncio.to_thread(generate_image, prompt)
    except AllProvidersFailedError:
        await update.message.reply_text("All image providers failed. Try again.")
        return
    await update.message.reply_photo(photo=image_bytes, caption=prompt)


async def cmd_news(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Manually trigger a news check."""
    if not await _check_access(update):
        return
    await update.message.reply_text("🔍 Checking latest news...")
    await _handle_input(
        update, context,
        "Search for the latest breaking geopolitics and international trade/marketing news. "
        "If anything is significant and worth posting on Chokepoint Analytics, draft a post for it.",
        voice_in=False,
    )


async def cmd_notes(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """List saved notes."""
    if not await _check_access(update):
        return
    notes = mem.list_notes()
    if not notes:
        await update.message.reply_text("No notes saved yet.")
        return
    lines = []
    for n in notes[:20]:
        lines.append(f"📝 [{n['id']}] {n['title']} ({n['updated_at'][:10]})")
    await update.message.reply_text("\n".join(lines))


async def cmd_memory(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show agent memory stats and recent learnings."""
    if not await _check_access(update):
        return
    try:
        am = get_agent_memory()

        # Feedback stats
        stats = am.get_feedback_stats()
        total = stats.get("total", 0)
        approved = stats.get("approved", 0)
        rejected = stats.get("rejected", 0)
        rate = stats.get("approval_rate", 0)

        # Knowledge count
        knowledge = am.get_all_knowledge()
        facts_count = len(knowledge)

        # Top entities
        top_ents = am.get_top_entities(limit=5)
        ent_lines = []
        for e in top_ents:
            ent_lines.append(f"  • {e['name']} ({e['entity_type']}) — {e['mention_count']} mentions")

        # Recent episodes
        episodes = am.get_recent_episodes(limit=3)
        ep_lines = []
        for ep in episodes:
            ep_lines.append(f"  • {ep['summary'][:80]}...")

        text = (
            f"🧠 *Agent Memory*\n\n"
            f"📊 *Post Feedback*\n"
            f"  Total: {total} | ✅ {approved} | ❌ {rejected}\n"
            f"  Approval rate: {rate:.0%}\n\n"
            f"📚 *Learned Facts*: {facts_count}\n\n"
        )
        if ent_lines:
            text += "🏷️ *Top Tracked Entities*\n" + "\n".join(ent_lines) + "\n\n"
        if ep_lines:
            text += "💬 *Recent Conversations*\n" + "\n".join(ep_lines) + "\n"

        await update.message.reply_text(text, parse_mode="Markdown")
    except Exception as e:
        logger.exception("Memory stats failed")
        await update.message.reply_text(f"Could not load memory stats: {e}")


async def cmd_team(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Run a task through the multi-model agent team."""
    if not await _check_access(update):
        return
    task_text = " ".join(context.args) if context.args else ""
    if not task_text:
        await update.message.reply_text(
            "🤖 *Multi-Model Agent Team*\n\n"
            "Usage: `/team <task>`\n\n"
            "Presets:\n"
            "• `/team research <query>` — Researcher + Analyst + Critic\n"
            "• `/team write <topic>` — Researcher + Writer + Critic\n"
            "• `/team code <task>` — Coder + Critic\n"
            "• `/team <anything>` — Orchestrator decides who to involve\n\n"
            "The team uses 6 different free AI models spread across providers "
            "for maximum throughput.",
            parse_mode="Markdown",
        )
        return

    await update.message.chat.send_action(ChatAction.TYPING)
    await update.message.reply_text("🧠 Assembling the team...")

    # Detect preset from first word
    first_word = task_text.split()[0].lower() if task_text else ""
    preset = "full"
    actual_task = task_text
    if first_word in ("research", "write", "code"):
        preset = first_word if first_word != "write" else "write_post"
        actual_task = " ".join(task_text.split()[1:]) or task_text

    try:
        from team import team_research, team_write_post, team_code, team_full

        if preset == "research":
            result = team_research(actual_task)
        elif preset == "write_post":
            result = team_write_post(actual_task)
        elif preset == "code":
            result = team_code(actual_task)
        else:
            result = team_full(actual_task)

        agents = ", ".join(result.get("agents_used", []))
        answer = result.get("answer", "No answer produced.")
        header = f"🤖 *Team Result* (agents: {agents})\n\n"
        await _split_message(update.message, header + answer)

    except Exception as e:
        logger.exception("Team task failed")
        await update.message.reply_text(f"Team task failed: {e}\nFalling back to single agent...")
        # Fallback to normal agent
        sys_prompt = build_system_prompt(mem)
        ctx = build_context(mem)
        reply, _ = run_agent(task_text, mem, system_prompt=sys_prompt, extra_context=ctx)
        await _split_message(update.message, reply)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    logger.exception("Unhandled error", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text("Something went wrong — try again.")
        except Exception:
            pass


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def build_app() -> Application:
    if not TELEGRAM_BOT_TOKEN:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is not set. Message @BotFather on Telegram, "
            "create a bot with /newbot, and put the token in your .env file."
        )

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    # Commands
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("voice", cmd_voice))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CommandHandler("image", cmd_image))
    app.add_handler(CommandHandler("news", cmd_news))
    app.add_handler(CommandHandler("notes", cmd_notes))
    app.add_handler(CommandHandler("memory", cmd_memory))
    app.add_handler(CommandHandler("team", cmd_team))

    # Callback queries (approve/reject buttons)
    app.add_handler(CallbackQueryHandler(handle_callback))

    # Messages
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    app.add_error_handler(on_error)
    return app


def main():
    app = build_app()

    if RUN_MODE == "webhook":
        if not WEBHOOK_URL:
            raise SystemExit("RUN_MODE=webhook requires WEBHOOK_URL to also be set.")
        logger.info(f"Starting webhook mode on port {PORT}, URL {WEBHOOK_URL}")
        app.run_webhook(
            listen="0.0.0.0",
            port=PORT,
            webhook_url=f"{WEBHOOK_URL.rstrip('/')}/telegram-webhook",
            url_path="telegram-webhook",
        )
    else:
        logger.info("Starting polling mode")
        app.run_polling()


if __name__ == "__main__":
    main()
