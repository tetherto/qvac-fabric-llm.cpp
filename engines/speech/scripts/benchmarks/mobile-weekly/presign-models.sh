#!/usr/bin/env bash
set -euo pipefail

readonly REGISTRY_PREFIX="qvac_models_compiled/ggml"
readonly REGISTRY_KEY_PATTERN='^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)+$'
readonly PARENT_SEGMENT=".."
readonly DEFAULT_REGION="eu-central-1"
readonly DEFAULT_EXPIRES_SECONDS=7200
readonly AWS_TOOL="${AWS:-aws}"
readonly WORKFLOW_WARNING_PREFIX="::warning::"

FAMILIES="" FAMILIES_JSON="" BUCKET="" OUT="" REGION="$DEFAULT_REGION" EXPIRES_SECONDS="$DEFAULT_EXPIRES_SECONDS"

usage() {
  cat <<USAGE >&2
usage: presign-models.sh --families a,b --families-json FILE --bucket NAME --out FILE [--region NAME] [--expires-seconds N]
  Writes a JSON object that maps every registry file the families provision to a time-limited download URL.
  A file the bucket lacks gets a warning and no URL, so only the families that need it fail on the test host.
  --region           region of the bucket (default: $DEFAULT_REGION)
  --expires-seconds  lifetime of each URL (default: $DEFAULT_EXPIRES_SECONDS); a URL also ends with the session that signed it
USAGE
  exit 2
}

set_option() {
  case "$1" in
    --families) FAMILIES="$2" ;;
    --families-json) FAMILIES_JSON="$2" ;;
    --bucket) BUCKET="$2" ;;
    --out) OUT="$2" ;;
    --region) REGION="$2" ;;
    --expires-seconds) EXPIRES_SECONDS="$2" ;;
    *) usage ;;
  esac
}

parse_arguments() {
  while [ $# -gt 0 ]; do
    [ $# -ge 2 ] || usage
    set_option "$1" "$2"
    shift 2
  done
  [ -n "$FAMILIES" ] && [ -f "$FAMILIES_JSON" ] && [ -n "$BUCKET" ] && [ -n "$OUT" ] || usage
}

presign_fail() { echo "presign-models.sh: $1" >&2; exit 1; }

require_seconds() {
  [[ "$EXPIRES_SECONDS" =~ ^[0-9]+$ ]] || presign_fail "--expires-seconds '$EXPIRES_SECONDS' is not a number of seconds"
}

family_names() { echo "$FAMILIES" | tr ',' '\n' | sed '/^$/d'; }

require_known_family() {
  jq -e --arg f "$1" '.[$f].provision | type == "array"' "$FAMILIES_JSON" > /dev/null || presign_fail "families.json has no family named $1"
}

require_known_families() {
  local family
  for family in $(family_names); do require_known_family "$family"; done
}

registry_keys() {
  jq -r --arg families "$FAMILIES" \
    '[($families | split(",")[] | select(. != "")) as $f | .[$f].provision[] | .registry // empty] | unique | .[]' "$FAMILIES_JSON"
}

is_registry_key() {
  [[ "$1" =~ $REGISTRY_KEY_PATTERN ]] || return 1
  case "/$1/" in */"$PARENT_SEGMENT"/*) return 1 ;; esac
}

require_registry_keys() {
  local key
  for key in $(registry_keys); do is_registry_key "$key" || presign_fail "not a registry key: $key"; done
}

bucket_object() { printf '%s/%s' "$REGISTRY_PREFIX" "$1"; }

object_exists() {
  "$AWS_TOOL" s3api head-object --region "$REGION" --bucket "$BUCKET" --key "$1" > /dev/null 2>&1
}

presigned_url() {
  "$AWS_TOOL" s3 presign "s3://$BUCKET/$1" --region "$REGION" --expires-in "$EXPIRES_SECONDS"
}

warning_prefix() { if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "$WORKFLOW_WARNING_PREFIX"; else echo "presign-models.sh: "; fi; }

warn_missing() { echo "$(warning_prefix)$1 is not in the model bucket" >&2; }

print_url_entry() {
  local key="$1" object
  object="$(bucket_object "$key")"
  if ! object_exists "$object"; then warn_missing "$object"; return 0; fi
  jq -n --arg key "$key" --arg url "$(presigned_url "$object")" '{($key): $url}'
}

print_url_entries() {
  local key
  for key in $(registry_keys); do print_url_entry "$key"; done
}

main() {
  parse_arguments "$@"
  require_seconds
  require_known_families
  require_registry_keys
  print_url_entries | jq -s 'add // {}' > "$OUT"
  echo "presigned $(jq 'length' "$OUT") of $(registry_keys | grep -c .) registry file(s)" >&2
}

main "$@"
