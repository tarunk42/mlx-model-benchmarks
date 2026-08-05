#!/usr/bin/env bash
# Stops and removes the LaunchAgent installed by install_launchagent.sh.
set -euo pipefail
UID_N="$(id -u)"
launchctl bootout "gui/$UID_N/com.tarunkashyap.mlxdemo" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/com.tarunkashyap.mlxdemo.plist"
echo "Uninstalled."
