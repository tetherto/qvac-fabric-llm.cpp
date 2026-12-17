#!/usr/bin/env bash
set -euo pipefail

readonly PROGRAMS_DIR_NAME="Frameworks"
readonly AD_HOC_IDENTITY="-"
readonly EMBEDDED_PROFILE_NAME="embedded.mobileprovision"
readonly ARCHIVE_APP_DIR="Payload"
readonly SIGNED_ARCHIVE_NAME="signed.ipa"
readonly PLIST_BUDDY="${PLIST_BUDDY:-/usr/libexec/PlistBuddy}"
readonly XCRUN_TOOL="${XCRUN:-xcrun}"
readonly SECURITY_TOOL="${SECURITY:-security}"

usage() {
  echo "usage: $0 --app <.app directory> [--sign-identity <codesign identity> --provisioning-profile <.mobileprovision>]" >&2
  echo "       $0 --archive <.ipa> [signing arguments]" >&2
  echo "  Signs the app and the programs it embeds, in place; --archive signs the app inside an .ipa again." >&2
  echo "  Without signing arguments the signature is ad hoc. Builds nothing and runs nothing from the app." >&2
  exit 2
}

APP="" ARCHIVE="" SIGN_IDENTITY="${IOS_SIGN_IDENTITY:-}" PROVISIONING_PROFILE="${IOS_PROVISIONING_PROFILE:-}"

set_option() {
  case "$1" in
    --app) APP="$2" ;;
    --archive) ARCHIVE="$2" ;;
    --sign-identity) SIGN_IDENTITY="$2" ;;
    --provisioning-profile) PROVISIONING_PROFILE="$2" ;;
    *) usage ;;
  esac
}

parse_arguments() {
  while [ $# -gt 0 ]; do
    [ $# -ge 2 ] || usage
    set_option "$1" "$2"
    shift 2
  done
}

require_one_subject() {
  if [ -n "$APP" ] && [ -z "$ARCHIVE" ]; then [ -d "$APP" ] || { echo "no app at $APP" >&2; exit 2; }
  elif [ -z "$APP" ] && [ -n "$ARCHIVE" ]; then [ -f "$ARCHIVE" ] || { echo "no archive at $ARCHIVE" >&2; exit 2; }
  else usage; fi
}

require_complete_signing_material() {
  if [ -n "$SIGN_IDENTITY" ] && [ ! -f "$PROVISIONING_PROFILE" ]; then
    echo "--sign-identity needs --provisioning-profile <existing .mobileprovision>" >&2; exit 2
  fi
  if [ -z "$SIGN_IDENTITY" ] && [ -n "$PROVISIONING_PROFILE" ]; then
    echo "--provisioning-profile needs --sign-identity" >&2; exit 2
  fi
}

sign_code() { "$XCRUN_TOOL" codesign --force --timestamp=none --sign "${SIGN_IDENTITY:-$AD_HOC_IDENTITY}" "$@"; }

sign_programs() {
  local program
  for program in "$1/$PROGRAMS_DIR_NAME"/*; do
    if [ -e "$program" ]; then sign_code "$program"; fi
  done
}

write_profile_entitlements() {
  local profile="$1/provisioning-profile.plist"
  "$SECURITY_TOOL" cms -D -i "$PROVISIONING_PROFILE" > "$profile"
  "$PLIST_BUDDY" -x -c "Print :Entitlements" "$profile" > "$1/entitlements.plist"
}

sign_app_with_profile() {
  local app="$1" work
  work="$(mktemp -d)"
  cp "$PROVISIONING_PROFILE" "$app/$EMBEDDED_PROFILE_NAME"
  write_profile_entitlements "$work"
  sign_code --entitlements "$work/entitlements.plist" "$app"
  rm -rf "$work"
}

sign_app() {
  sign_programs "$1"
  if [ -n "$SIGN_IDENTITY" ]; then sign_app_with_profile "$1"; else sign_code "$1"; fi
}

archived_app() { find "$1/$ARCHIVE_APP_DIR" -mindepth 1 -maxdepth 1 -type d -name '*.app' | head -n 1; }

absolute_file() { printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }

sign_archive() {
  local archive work app
  archive="$(absolute_file "$1")"
  work="$(mktemp -d)"
  unzip -q "$archive" -d "$work"
  app="$(archived_app "$work")"
  [ -n "$app" ] || { echo "$1 holds no app under $ARCHIVE_APP_DIR" >&2; exit 1; }
  sign_app "$app"
  (cd "$work" && zip -qry "$SIGNED_ARCHIVE_NAME" "$ARCHIVE_APP_DIR")
  mv "$work/$SIGNED_ARCHIVE_NAME" "$archive"
  rm -rf "$work"
}

main() {
  parse_arguments "$@"
  require_one_subject
  require_complete_signing_material
  if [ -n "$APP" ]; then sign_app "$APP"; else sign_archive "$ARCHIVE"; fi
}

main "$@"
