#!/usr/bin/env bash
set -uo pipefail

readonly TRIGGER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly TRIGGER_TOOLS="trigger.sh install-trigger.sh"
readonly TRIGGER_CRON_TAG="# speech-bench-mobile-weekly"
readonly TRIGGER_TOOL="trigger.sh"
readonly TRIGGER_HOME_VARIABLE="MOBILE_HOME"

desktop_tools_dir() {
  if [ -f "$TRIGGER_DIR/install.sh" ]; then echo "$TRIGGER_DIR"; else echo "$TRIGGER_DIR/../desktop-weekly"; fi
}

BENCH_HOME="${MOBILE_HOME:-$HOME/speech-bench-mobile}"
. "$(desktop_tools_dir)/install.sh"
CRON_TAG="$TRIGGER_CRON_TAG"
SCHEDULED_TOOL="$TRIGGER_TOOL"
HOME_VARIABLE="$TRIGGER_HOME_VARIABLE"

usage() {
  cat <<USAGE >&2
usage: install-trigger.sh [--bench-home DIR] [--weekday 0-6] [--hour H] [--minute M] [--no-cron]
Sets a machine up to trigger the phone benchmark the way install.sh sets one up for the desktop benchmark: copies the
tools to <bench home>/tools (default ~/speech-bench-mobile, or MOBILE_HOME), seeds <bench home>/config.env when it is
missing, and installs a crontab line that runs trigger.sh on the given weekday (0 = Sunday) at the given machine-local
time (default Sunday 18:00), or starts scheduler.sh on a host without cron. The desktop benchmark's own crontab line
on the same machine is kept.
USAGE
}

copy_extra_tools() {
  local tool
  for tool in $TRIGGER_TOOLS; do cp "$TRIGGER_DIR/$tool" "$BENCH_HOME/tools/"; done
}

main "$@"
