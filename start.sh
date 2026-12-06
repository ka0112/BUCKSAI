#!/usr/bin/env bash
# BUCKS v2 - Launcher
# Runs all services in a single container on Render.
# If any service crashes, kills all and exits (Render will restart).

set -euo pipefail

echo "=== BUCKS v2 starting ==="
echo "RUN_MODE=${RUN_MODE:-webhook}"
echo "PORT=${PORT:-10000}"

# Start sports bot in background
echo "Starting sports bot..."
python sports_bot.py &
SPORTS_PID=$!

# Start news monitor in background (basic RSS + LLM drafts)
echo "Starting news monitor..."
python news_monitor.py &
NEWS_PID=$!

# Start autopilot (team-powered news, trending, content calendar)
echo "Starting autopilot..."
python autopilot.py &
AUTOPILOT_PID=$!

# Give background services a moment to initialize
sleep 2

# Start Telegram bot (main process)
echo "Starting Telegram bot..."
python telegram_bot.py &
BOT_PID=$!

echo "All services running: bot=$BOT_PID sports=$SPORTS_PID news=$NEWS_PID autopilot=$AUTOPILOT_PID"

# If any process exits, kill all and exit
cleanup() {
    echo "Shutting down all services..."
    kill $BOT_PID $SPORTS_PID $NEWS_PID $AUTOPILOT_PID 2>/dev/null || true
    wait
    echo "All services stopped."
}
trap cleanup EXIT

# Wait for any process to exit
wait -n $BOT_PID $SPORTS_PID $NEWS_PID $AUTOPILOT_PID
EXIT_CODE=$?
echo "A service exited with code $EXIT_CODE. Shutting down."
exit $EXIT_CODE
