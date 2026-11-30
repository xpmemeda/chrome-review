#!/bin/sh
# Start (or restart) a shared headless Chrome in tmux session "mcp-shared-chrome".
# Playwright MCP servers of all agents attach to it via --cdp-endpoint instead of
# launching their own browser, so they share one profile (login state) without
# fighting over the profile lock.
set -eu
SESSION=mcp-shared-chrome
PORT=${CDP_PORT:-9222}
CHROME=${CHROME_BIN:-$HOME/.cache/ms-playwright/chromium-1246/chrome-linux64/chrome}
PROFILE=${CHROME_PROFILE:-$HOME/.cache/ms-playwright-mcp/mcp-chrome-4b1f360}
LOG="$HOME/.local/state/shared-chrome/chrome.log"
mkdir -p "$(dirname "$LOG")" "$PROFILE"

if pgrep -f -- "--user-data-dir=$PROFILE" >/dev/null && ! tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "profile $PROFILE is in use by another Chrome; close it first" >&2
    exit 1
fi

tmux kill-session -t "$SESSION" 2>/dev/null || true
sleep 1
# Chrome does not remove the lock when killed; it is safe once no process uses the profile.
pgrep -f -- "--user-data-dir=$PROFILE" >/dev/null || rm -f "$PROFILE/SingletonLock" "$PROFILE/SingletonSocket" "$PROFILE/SingletonCookie"

ARGS="--headless \
--remote-debugging-address=127.0.0.1 \
--remote-debugging-port=$PORT \
--user-data-dir=$PROFILE \
--no-first-run \
--no-default-browser-check \
--disable-dev-shm-usage \
--disable-background-networking \
--disable-background-timer-throttling \
--disable-backgrounding-occluded-windows \
--disable-renderer-backgrounding \
--disable-breakpad \
--disable-component-update \
--disable-default-apps \
--disable-sync \
--disable-popup-blocking \
--disable-hang-monitor \
--disable-search-engine-choice-screen \
--disable-features=Translate,MediaRouter,OptimizationHints,HttpsUpgrades,LocalNetworkAccessChecks \
--disable-blink-features=AutomationControlled \
--password-store=basic \
--use-mock-keychain \
--hide-scrollbars \
--mute-audio \
--enable-unsafe-swiftshader \
about:blank"

tmux new-session -d -s "$SESSION" \
    "while :; do '$CHROME' $ARGS 2>&1 | tee -a '$LOG'; echo 'chrome exited; restarting in 3s'; sleep 3; done"
echo "started tmux session $SESSION; CDP: http://127.0.0.1:$PORT; log: $LOG"
