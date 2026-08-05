#!/usr/bin/env bash
# Installs/reinstalls the LaunchAgent that keeps the web demo running,
# starting at login and restarting automatically if it crashes.
# The plist is rendered from launchagent.plist.template with this checkout's
# absolute path, so it works from any clone location.
set -euo pipefail
LABEL="com.tarunkashyap.mlxdemo"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
TEMPLATE="$HERE/launchagent.plist.template"
DEST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"

if [ ! -x "$ROOT/.venv/bin/python" ]; then
    echo "No virtualenv at $ROOT/.venv - follow the Setup section of README.md first." >&2
    exit 1
fi

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true

# bootout returns before launchd finishes unloading; bootstrapping too soon
# fails with "Bootstrap failed: 5: Input/output error". Wait for it to go.
for _ in $(seq 1 20); do
    launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || break
    sleep 0.25
done

mkdir -p "$HOME/Library/LaunchAgents"
sed "s|__ROOT__|$ROOT|g" "$TEMPLATE" > "$DEST"

for attempt in 1 2 3 4 5; do
    if launchctl bootstrap "$DOMAIN" "$DEST" 2>/dev/null; then
        echo "Installed and started. Check with:"
        echo "  launchctl print $DOMAIN/$LABEL"
        exit 0
    fi
    sleep 1
done

echo "Bootstrap still failing after retries; last error:" >&2
launchctl bootstrap "$DOMAIN" "$DEST"
