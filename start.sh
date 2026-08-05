#!/usr/bin/env bash
# Starts the web demo persistently via the LaunchAgent (survives reboot,
# auto-restarts on crash). Safe to re-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

"$ROOT/webdemo/install_launchagent.sh"

sleep 2
if curl -s -o /dev/null -w "" http://127.0.0.1:5050/ 2>/dev/null; then
    echo "Demo is up: http://127.0.0.1:5050"
else
    echo "Started, but not responding yet — check webdemo/webdemo.log"
fi
