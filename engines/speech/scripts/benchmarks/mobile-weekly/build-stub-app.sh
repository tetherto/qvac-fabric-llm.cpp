#!/usr/bin/env bash
set -euo pipefail

readonly PACKAGE_NAME="io.tether.speechbench.host"
readonly MIN_SDK=29
readonly KEY_ALIAS="speechbench"
readonly KEY_PASSWORD="speechbench"
readonly KEY_VALIDITY_DAYS=30
readonly KEY_SUBJECT="CN=speech-bench"
readonly ALIGNMENT=4

usage() {
  echo "usage: build-stub-app.sh --out FILE.apk   (a code-free app Device Farm installs before the bench; needs ANDROID_HOME and a JDK)" >&2
}

parse_arguments() {
  OUT=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --out) OUT="$2"; shift 2 ;;
      *) usage; exit 2 ;;
    esac
  done
  [ -n "$OUT" ] || { usage; exit 2; }
}

sdk_dir() {
  local dir="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
  [ -d "$dir" ] || { echo "set ANDROID_HOME to an Android SDK" >&2; exit 1; }
  echo "$dir"
}

newest_child() { ls -1 "$1" | sort -V | tail -n 1; }

build_tool() { echo "$(sdk_dir)/build-tools/$(newest_child "$(sdk_dir)/build-tools")/$1"; }

platform_jar() { echo "$(sdk_dir)/platforms/$(newest_child "$(sdk_dir)/platforms")/android.jar"; }

write_manifest() {
  cat > "$1" <<XML
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="$PACKAGE_NAME" android:versionCode="1" android:versionName="1.0">
  <uses-sdk android:minSdkVersion="$MIN_SDK"/>
  <application android:label="Speech Bench Host" android:hasCode="false"/>
</manifest>
XML
}

create_signing_key() {
  keytool -genkeypair -keystore "$1" -storepass "$KEY_PASSWORD" -keypass "$KEY_PASSWORD" -alias "$KEY_ALIAS" -keyalg RSA \
    -keysize 2048 -validity "$KEY_VALIDITY_DAYS" -dname "$KEY_SUBJECT" > /dev/null 2>&1
}

sign_package() {
  "$(build_tool apksigner)" sign --ks "$1" --ks-pass "pass:$KEY_PASSWORD" --key-pass "pass:$KEY_PASSWORD" \
    --ks-key-alias "$KEY_ALIAS" --out "$3" "$2"
}

main() {
  parse_arguments "$@"
  local work
  work="$(mktemp -d)"
  trap "rm -rf '$work'" EXIT
  write_manifest "$work/AndroidManifest.xml"
  "$(build_tool aapt2)" link -o "$work/unsigned.apk" --manifest "$work/AndroidManifest.xml" -I "$(platform_jar)"
  "$(build_tool zipalign)" -f "$ALIGNMENT" "$work/unsigned.apk" "$work/aligned.apk"
  create_signing_key "$work/key.jks"
  mkdir -p "$(dirname "$OUT")"
  sign_package "$work/key.jks" "$work/aligned.apk" "$OUT"
  rm -f "$OUT.idsig"
}

main "$@"
