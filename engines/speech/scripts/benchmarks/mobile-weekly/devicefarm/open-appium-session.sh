#!/usr/bin/env bash
set -euo pipefail

readonly SERVER_URL="${APPIUM_SERVER_URL:-http://127.0.0.1:4723/wd/hub}"
readonly CURL_TOOL="${CURL:-curl}"
readonly PLATFORM_NAME="iOS"
readonly AUTOMATION_NAME="XCUITest"
readonly AGENT_PORT=8100
readonly IDLE_SECONDS=7200
readonly READY_ATTEMPTS="${APPIUM_READY_ATTEMPTS:-60}"
readonly READY_WAIT_SECONDS="${APPIUM_READY_WAIT_SECONDS:-1}"

UDID="" APP="" AGENT_BUILD=""

usage() {
  cat <<USAGE >&2
usage: open-appium-session.sh --udid UDID [--app FILE] [--agent-build DIR]
  Waits for the Appium server at APPIUM_SERVER_URL (default: $SERVER_URL), opens a session on the phone
  without starting an app and prints the session's URL, which ios-exec.sh takes as IOS_BENCH_APPIUM_SESSION_URL.
  --app          the app to install when the phone does not have it
  --agent-build  derived data directory of a prebuilt WebDriverAgent
USAGE
  exit 2
}

set_option() {
  case "$1" in
    --udid) UDID="$2" ;;
    --app) APP="$2" ;;
    --agent-build) AGENT_BUILD="$2" ;;
    *) usage ;;
  esac
}

parse_arguments() {
  while [ $# -gt 0 ]; do
    [ $# -ge 2 ] || usage
    set_option "$1" "$2"
    shift 2
  done
  [ -n "$UDID" ] || usage
}

server_is_ready() { "$CURL_TOOL" -sS -f "$SERVER_URL/status" > /dev/null 2>&1; }

wait_for_server() {
  local attempt
  for (( attempt = 0; attempt < READY_ATTEMPTS; attempt++ )); do
    if server_is_ready; then return 0; fi
    sleep "$READY_WAIT_SECONDS"
  done
  echo "open-appium-session.sh: no Appium server answers at $SERVER_URL" >&2
  return 1
}

session_request() {
  jq -cn --arg platform "$PLATFORM_NAME" --arg automation "$AUTOMATION_NAME" --arg udid "$UDID" --arg app "$APP" \
    --arg agent "$AGENT_BUILD" --argjson port "$AGENT_PORT" --argjson idle "$IDLE_SECONDS" \
    '{capabilities: {alwaysMatch: ({platformName: $platform, "appium:automationName": $automation, "appium:udid": $udid,
        "appium:wdaLocalPort": $port, "appium:newCommandTimeout": $idle, "appium:noReset": true, "appium:autoLaunch": false}
      + (if $app == "" then {} else {"appium:app": $app} end)
      + (if $agent == "" then {} else {"appium:usePrebuiltWDA": true, "appium:derivedDataPath": $agent} end))}}'
}

open_session() {
  session_request | "$CURL_TOOL" -sS -X POST -H "Content-Type: application/json" --data-binary @- "$SERVER_URL/session"
}

main() {
  parse_arguments "$@"
  wait_for_server
  local answer session
  answer="$(open_session)"
  session="$(jq -r '.value.sessionId // empty' <<< "$answer" 2> /dev/null || true)"
  [ -n "$session" ] || { echo "open-appium-session.sh: the server opened no session: $answer" >&2; return 1; }
  echo "$SERVER_URL/session/$session"
}

main "$@"
