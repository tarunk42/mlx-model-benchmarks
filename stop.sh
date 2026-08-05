#!/usr/bin/env bash
# Stops the web demo and removes the LaunchAgent entirely (it will not
# restart at next login until start.sh is run again). Also cleans up any
# stray process not owned by launchd (e.g. one started manually).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

"$ROOT/webdemo/uninstall_launchagent.sh"

if pgrep -f "webdemo/app.py" > /dev/null 2>&1; then
    pkill -f "webdemo/app.py" || true
    echo "Killed stray webdemo/app.py process(es)."
fi

echo "Stopped."
