#!/system/bin/sh
readonly ACCOUNTING_TOOL="toybox"
readonly ACCOUNTING_FIRST_LABEL="Real time (s): "
readonly PEAK_MEMORY_LABEL="Max RSS (KiB): "
readonly NANOSECONDS_PER_MILLISECOND=1000000
readonly MILLISECONDS_PER_SECOND=1000

run_with_accounting() {
  local record="$1"
  shift
  "$ACCOUNTING_TOOL" time -v sh -c '"$@" 2>&3' sh "$@" 3>&2 2> "$record"
}

print_tool_complaints() { sed "/^$ACCOUNTING_FIRST_LABEL/,\$d" "$1" >&2; }

reaped_peak_kib() { sed -n "s/^$PEAK_MEMORY_LABEL//p" "$1" | tail -n 1 | tr -dc 0-9; }

clock_reading() { date '+%s %N'; }

seconds_of() { echo "${1% *}"; }

nanoseconds_of() { echo "${1#* }" | sed 's/^0*\([0-9]\)/\1/'; }

elapsed_milliseconds() {
  local seconds=$(( $(seconds_of "$2") - $(seconds_of "$1") ))
  local nanoseconds=$(( $(nanoseconds_of "$2") - $(nanoseconds_of "$1") ))
  echo $(( seconds * MILLISECONDS_PER_SECOND + nanoseconds / NANOSECONDS_PER_MILLISECOND ))
}

report_peak_memory() {
  local peak
  peak="$(reaped_peak_kib "$1")"
  if [ -n "$peak" ]; then echo "Maximum resident set size (kbytes): $peak" >&2; fi
}

report_measurements() {
  report_peak_memory "$3"
  echo "Remote wall clock (ms): $(elapsed_milliseconds "$1" "$2")" >&2
}

main() {
  local started finished code record="${TMPDIR:-/data/local/tmp}/speech-bench-accounting.$$"
  started="$(clock_reading)"
  run_with_accounting "$record" "$@"
  code=$?
  finished="$(clock_reading)"
  print_tool_complaints "$record"
  report_measurements "$started" "$finished" "$record"
  rm -f "$record"
  exit "$code"
}

main "$@"
