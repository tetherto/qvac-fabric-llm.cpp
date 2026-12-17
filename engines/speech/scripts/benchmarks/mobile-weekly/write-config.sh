#!/usr/bin/env bash
set -euo pipefail

readonly NAME_PATTERN='^[A-Za-z_][A-Za-z0-9_]*$'
readonly CONFIG_MODE=600

OUT=""

usage() {
  cat <<USAGE >&2
usage: write-config.sh --out FILE NAME=VALUE...
  Writes a config.env that the bench tools source. Every value is quoted for the shell, so a branch name,
  a path or an identity is read back exactly as given, whatever characters it holds.
USAGE
}

fail_usage() { usage; exit 2; }

assignment_name() { printf '%s' "${1%%=*}"; }

assignment_value() { printf '%s' "${1#*=}"; }

require_assignment() {
  case "$1" in *=*) ;; *) fail_usage ;; esac
  [[ "$(assignment_name "$1")" =~ $NAME_PATTERN ]] || fail_usage
}

require_assignments() {
  local assignment
  for assignment in "$@"; do require_assignment "$assignment"; done
}

print_assignments() {
  local assignment
  for assignment in "$@"; do printf '%s=%q\n' "$(assignment_name "$assignment")" "$(assignment_value "$assignment")"; done
}

main() {
  [ "${1:-}" = "--out" ] && [ $# -ge 3 ] || fail_usage
  OUT="$2"
  shift 2
  require_assignments "$@"
  mkdir -p "$(dirname "$OUT")"
  ( umask 077; print_assignments "$@" > "$OUT" )
  chmod "$CONFIG_MODE" "$OUT"
}

main "$@"
