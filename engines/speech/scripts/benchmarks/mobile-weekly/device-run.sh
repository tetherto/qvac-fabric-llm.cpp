#!/system/bin/sh
readonly MEMORY_POLL_SECONDS=0.2
readonly NANOSECONDS_PER_MILLISECOND=1000000
readonly MILLISECONDS_PER_SECOND=1000

peak_resident_kib() {
  grep VmHWM "/proc/$1/status" 2>/dev/null | tr -dc 0-9
}

watch_peak_memory() {
  local pid="$1" record="$2" sample=""
  while kill -0 "$pid" 2>/dev/null; do
    sample="$(peak_resident_kib "$pid")"
    if [ -n "$sample" ]; then echo "$sample" > "$record"; fi
    sleep "$MEMORY_POLL_SECONDS"
  done
}

recorded_peak_kib() {
  local peak=""
  [ -f "$1" ] && peak="$(cat "$1")"
  echo "${peak:-0}"
}

clock_reading() { date '+%s %N'; }

seconds_of() { echo "${1% *}"; }

nanoseconds_of() { echo "${1#* }" | sed 's/^0*\([0-9]\)/\1/'; }

elapsed_milliseconds() {
  local seconds=$(( $(seconds_of "$2") - $(seconds_of "$1") ))
  local nanoseconds=$(( $(nanoseconds_of "$2") - $(nanoseconds_of "$1") ))
  echo $(( seconds * MILLISECONDS_PER_SECOND + nanoseconds / NANOSECONDS_PER_MILLISECOND ))
}

report_measurements() {
  echo "Maximum resident set size (kbytes): $3" >&2
  echo "Remote wall clock (ms): $(elapsed_milliseconds "$1" "$2")" >&2
}

main() {
  local started finished code record="${TMPDIR:-/data/local/tmp}/speech-bench-peak.$$"
  started="$(clock_reading)"
  "$@" &
  local pid=$!
  watch_peak_memory "$pid" "$record" &
  local watcher=$!
  wait "$pid"
  code=$?
  finished="$(clock_reading)"
  wait "$watcher"
  report_measurements "$started" "$finished" "$(recorded_peak_kib "$record")"
  rm -f "$record"
  exit "$code"
}

main "$@"
