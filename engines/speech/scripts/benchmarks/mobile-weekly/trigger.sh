#!/usr/bin/env bash
set -uo pipefail

readonly MOBILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly DEFAULT_GITHUB_REPO="tetherto/qvac-fabric"
readonly DEFAULT_WORKFLOW="speech-benchmark-mobile.yml"
readonly RESULTS_ARTIFACT="speech-bench-mobile-results"
readonly RUN_TITLE_PREFIX="speech-benchmark-mobile"
readonly RUN_LIST_LIMIT=50
readonly RUN_LOOKUP_ATTEMPTS=30
readonly RUN_LOOKUP_SECONDS="${RUN_LOOKUP_SECONDS:-10}"
readonly RUN_WATCH_SECONDS="${RUN_WATCH_SECONDS:-60}"
readonly ALL="all"
readonly INCOMING_RUN_PREFIX=".incoming-"
readonly RETIRED_RUN_PREFIX=".retired-"

weekly_tools_dir() {
  if [ -f "$MOBILE_DIR/weekly.sh" ]; then echo "$MOBILE_DIR"; else echo "$MOBILE_DIR/../desktop-weekly"; fi
}

MOBILE_HOME="${MOBILE_HOME:-$HOME/speech-bench-mobile}"
export BENCH_HOME="$MOBILE_HOME"
export CONFIG_FILE="${CONFIG_FILE:-$MOBILE_HOME/config.env}"
. "$(weekly_tools_dir)/weekly.sh"

DEVICES="$ALL"
FAMILIES_REQUEST="$ALL"
DOWNLOADS_DIR=""

trigger_usage() {
  cat <<USAGE >&2
usage: trigger.sh [--devices a,b|all] [--families a,b|all] [--quick] [--ref BRANCH] [--label NAME] [--no-mail]
  Starts the Device Farm benchmark workflow, waits for it, and saves each phone's results and report
  under \$MOBILE_HOME/<phone>/runs/<date>[-NAME] on this machine (MOBILE_HOME defaults to ~/speech-bench-mobile).
  A run directory of that name from an earlier attempt is replaced as a whole.
  One trigger runs at a time for a MOBILE_HOME; a second one stops at once. install-trigger.sh schedules it weekly.
  --ref  the branch or tag to benchmark; the workflow of that ref runs (default: ENGINE_BRANCH)
USAGE
}

parse_trigger_arguments() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --devices) DEVICES="$2"; shift 2 ;;
      --families) FAMILIES_REQUEST="$2"; shift 2 ;;
      --quick) QUICK=1; shift ;;
      --ref) FABRIC_REF="$2"; shift 2 ;;
      --label) valid_label "$2" || { trigger_usage; exit 2; }; LABEL="$2"; shift 2 ;;
      --no-mail) MAIL=0; shift ;;
      -h|--help) trigger_usage; exit 0 ;;
      *) trigger_usage; exit 2 ;;
    esac
  done
}

load_trigger_config() {
  load_config
  setup_path
  GITHUB_REPO="${GITHUB_REPO:-$DEFAULT_GITHUB_REPO}"
  WORKFLOW="${WORKFLOW:-$DEFAULT_WORKFLOW}"
  FABRIC_REF="${FABRIC_REF:-$ENGINE_BRANCH}"
}

trigger_fail() { log "FAILED: $1"; exit 1; }

new_request_id() { echo "$(hostname -s)-$(date -u +%Y%m%dT%H%M%SZ)-$$"; }

quick_flag() { if [ "$QUICK" = 1 ]; then echo true; else echo false; fi; }

dispatch_workflow() {
  gh workflow run "$WORKFLOW" --repo "$GITHUB_REPO" --ref "$FABRIC_REF" -f devices="$DEVICES" \
    -f families="$FAMILIES_REQUEST" -f quick="$(quick_flag)" -f request_id="$1"
}

run_title() { echo "$RUN_TITLE_PREFIX $1"; }

lookup_run() {
  gh run list --repo "$GITHUB_REPO" --workflow "$WORKFLOW" --limit "$RUN_LIST_LIMIT" --json databaseId,displayTitle,headBranch |
    jq -r --arg title "$(run_title "$1")" --arg ref "$FABRIC_REF" \
      'map(select(.displayTitle == $title and .headBranch == $ref)) | first | .databaseId // empty'
}

find_run() {
  local request="$1" attempt run=""
  for (( attempt = 0; attempt < RUN_LOOKUP_ATTEMPTS; attempt++ )); do
    run="$(lookup_run "$request")"
    if [ -n "$run" ]; then echo "$run"; return 0; fi
    sleep "$RUN_LOOKUP_SECONDS"
  done
  return 1
}

wait_for_run() {
  gh run watch "$1" --repo "$GITHUB_REPO" --interval "$RUN_WATCH_SECONDS" --exit-status > /dev/null 2>&1
}

download_results() {
  gh run download "$1" --repo "$GITHUB_REPO" --name "$RESULTS_ARTIFACT" --dir "$2"
}

run_record_field() { jq -r --arg key "$2" '.[$key] // empty' "$1/run.json"; }

replace_run_dir() {
  local source="$1" incoming="$RUNS_DIR/$INCOMING_RUN_PREFIX$RUN_NAME" retired="$RUNS_DIR/$RETIRED_RUN_PREFIX$RUN_NAME"
  mkdir -p "$RUNS_DIR"
  rm -rf "$incoming" "$retired"
  cp -R "$source" "$incoming" || return 1
  if [ -e "$RUN_DIR" ]; then mv "$RUN_DIR" "$retired" || return 1; fi
  mv "$incoming" "$RUN_DIR" || return 1
  rm -rf "$retired"
}

install_results() {
  replace_run_dir "$1" || trigger_fail "could not install the results of $MACHINE_NAME into $RUN_DIR"
  FAMILIES_JSON="$RUN_DIR/families.json"
  STARTED="$(run_record_field "$RUN_DIR" started)"
  BACKENDS="$(run_record_field "$RUN_DIR" backends)"
  FAMILIES="$(run_record_field "$RUN_DIR" families)"
  SKIP_FAMILIES="$(run_record_field "$RUN_DIR" skipped_cells)"
}

adopt_machine() {
  BENCH_HOME="$MOBILE_HOME/$1"
  MACHINE_NAME="$1"
  RUNS_DIR="$BENCH_HOME/runs"
  RUN_NAME="$(compute_run_name)"
  RUN_DIR="$RUNS_DIR/$RUN_NAME"
}

report_machine() {
  local machine="$1" source="$2"
  adopt_machine "$machine"
  install_results "$source"
  build_report
  write_narrative
  compose_mail_body > "$RUN_DIR/mail-body.md"
  mail_report "$(summary_subject)" "$RUN_DIR/mail-body.md"
  touch "$RUN_DIR/DONE"
  prune_old_runs
  log "saved $machine to $RUN_DIR: $(jq -r '"\(.run.status) (\(.counts.ok)/\(.counts.expected) ok)"' "$RUN_DIR/summary.json")"
}

report_machines() {
  local downloads="$1" source
  for source in "$downloads"/*/; do
    [ -f "$source/run.json" ] || continue
    ( report_machine "$(basename "$source")" "${source%/}" )
  done
}

clean_up_trigger() {
  if [ -n "$DOWNLOADS_DIR" ]; then rm -rf "$DOWNLOADS_DIR"; fi
  release_locks
}

hold_trigger_home() {
  mkdir -p "$MOBILE_HOME"
  take_run_lock || trigger_fail "another trigger.sh run holds $(run_lock_dir) ($(run_lock_holder))"
  trap clean_up_trigger EXIT
}

main() {
  parse_trigger_arguments "$@"
  load_trigger_config
  hold_trigger_home
  keep_awake
  local request run downloads
  request="$(new_request_id)"
  DOWNLOADS_DIR="$(mktemp -d)"
  downloads="$DOWNLOADS_DIR"
  log "dispatch $WORKFLOW on $GITHUB_REPO@$FABRIC_REF devices=$DEVICES families=$FAMILIES_REQUEST request=$request"
  dispatch_workflow "$request" || trigger_fail "could not start the workflow"
  run="$(find_run "$request")" || trigger_fail "the workflow run for $request did not appear"
  log "watching run $run"
  wait_for_run "$run" || log "run $run did not finish cleanly; collecting what it produced"
  download_results "$run" "$downloads" || trigger_fail "run $run has no $RESULTS_ARTIFACT artifact"
  report_machines "$downloads"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
