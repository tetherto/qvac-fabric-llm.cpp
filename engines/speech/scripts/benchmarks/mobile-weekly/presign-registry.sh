#!/usr/bin/env bash
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../desktop-weekly/lib.sh"

readonly DEFAULT_URL_LIFETIME_SECONDS=7200
readonly DEFAULT_BUCKET_REGION="eu-central-1"

usage() {
  echo "usage: MODEL_S3_BUCKET=<bucket> presign-registry.sh <families>   (prints a JSON object: registry key to a time-limited download URL)" >&2
}

registry_keys_of() {
  jq -r --arg f "$1" '.[$f].provision[] | .registry // empty' "$FAMILIES_JSON"
}

registry_keys() {
  local family
  for family in $(split_list "$1"); do registry_keys_of "$family"; done | sort -u
}

object_exists() {
  aws s3api head-object --region "$BUCKET_REGION" --bucket "$MODEL_S3_BUCKET" --key "$1" > /dev/null 2>&1
}

presigned_url() {
  aws s3 presign "s3://$MODEL_S3_BUCKET/$1" --region "$BUCKET_REGION" --expires-in "$URL_LIFETIME_SECONDS"
}

print_entry() {
  local key="$1" object="$REGISTRY_PREFIX/$1"
  if object_exists "$object"; then jq -n --arg key "$key" --arg url "$(presigned_url "$object")" '{($key): $url}'
  else echo "presign-registry.sh: $object is not in the model bucket" >&2; fi
}

print_entries() {
  local key
  for key in $(registry_keys "$1"); do print_entry "$key"; done
}

main() {
  [ $# -eq 1 ] && [ -n "${MODEL_S3_BUCKET:-}" ] || { usage; exit 2; }
  load_config
  URL_LIFETIME_SECONDS="${URL_LIFETIME_SECONDS:-$DEFAULT_URL_LIFETIME_SECONDS}"
  BUCKET_REGION="${MODEL_S3_REGION:-$DEFAULT_BUCKET_REGION}"
  print_entries "$1" | jq -s 'add // {}'
}

main "$@"
