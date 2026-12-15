# Terminal event protocol

`qvac-conversation-cli --events-json` keeps the existing model, device, generation,
text input, WAV input, and playback flags, and replaces terminal stdout with one
JSON object per line. Native diagnostics and errors remain on stderr. Without
this flag, the ordinary human-readable terminal application is unchanged.

The CLI dispatches JSON output on a separate writer thread. Pending microphone
levels, partial transcripts, and playback progress are coalesced to their latest
snapshot, so a stalled reader does not block microphone processing. Finalized
transcripts, assistant text, and other ordered events remain FIFO. The pending
queue is bounded to 256 events; exceeding that ordered backlog stops the session
with an explicit error instead of growing memory without a limit.
Stdout pipe writes are nonblocking and interruptible during shutdown. The writer
allows 200 ms to drain pending output, then abandons undelivered bytes if the
reader remains stalled. Cancellation can therefore leave a partial final event;
frontends must not require that event before observing process exit.

The native human-readable display escapes terminal control characters in model
text, transcripts, device names, and errors. JSON events retain their original
text values for programmatic consumers.

External frontends can launch the same executable with `--control-stdin` and an
open stdin pipe. Writing `stop\n`, or closing that pipe, signals cancellation to
warmup, recognition, generation, synthesis, microphone capture, and playback.
The process emits `stopped` and returns 130, matching Ctrl+C. Model loading or
backend work already in progress may finish before cancellation returns. Only
`stop` is currently defined; unknown commands are ignored. Commands are bounded
to 128 bytes and may be fragmented across pipe writes. CRLF is accepted.

## Events

| Type | Fields | Meaning |
| --- | --- | --- |
| `state` | `state`, `message`, `turn`, `microphone_active` | Current activity and whether native capture is active; duplicate state/message/turn/capture tuples are suppressed. |
| `input_level` | `level` | Real captured microphone RMS multiplied by 8 and clamped to 0–1, published approximately every 50–60 ms while capturing, then zeroed when capture ends. |
| `transcript` | `text`, `turn` | Completed user transcription or supplied text turn. |
| `transcript_partial` | `text`, `turn` | Provisional live transcription. Replace the previous hypothesis for this turn; an empty value clears it. A final `transcript` replaces and seals the same user row. |
| `assistant_text` | `text`, `turn` | One additional spoken-text segment; append segments with a separating space. |
| `assistant_progress` | `turn`, `spoken_chars`, `speaking_chars` | Playback progress as cumulative UTF-8 **byte** offsets into the joined assistant text. Text before `spoken_chars` belongs to completed playback segments; text between the two offsets belongs to the currently playing segment. Remaining text is generated but unplayed. |
| `assistant_heard` | `turn`, `spoken_chars`, `speaking_chars` | Optional later ASR-confirmed prefix for an interrupted/failed reply. Both offsets are equal; update only the matching finished assistant row, monotonically, without reopening playback. |
| `turn_end` | `turn`, `duration_ms`, `history_messages`, `cancelled`, `interrupted`, `output_limited` | Completion statistics for one turn; speech interruption cancels that response without stopping the session. |
| `turn_timing` | `turn` and available millisecond fields below | Timing estimates for a turn in duplex microphone mode, emitted before `turn_end`. |
| `notice` | `message`, optional `actionable` | Recoverable notice. Discarded oversized input and recoverable speech synthesis failures set `actionable: true` for display. |
| `devices` | `capture`, `playback` | Device enumeration result; each entry has `index`, `name`, and `isDefault`. |
| `help` | `text`, `turn` | Human-readable usage text encoded as JSON. |

`state` values are `loading`, `warming`, `listening`, `transcribing`, `thinking`,
`answering`, `speaking`, `idle`, `stopped`, and `error`. State messages may be
empty. Turn IDs start at 1; session startup and session-wide errors use 0.

`turn_end` additionally carries `speech_failed: true` and `speech_error` on a
recoverable synthesis failure, and `synthesis_retries` when retries occurred.
These do not imply process exit or user cancellation. A later `assistant_heard`
can refine that turn after the next microphone transcript is finalized. Normal
completed replies reject late refinement. Private reasoning never creates text
events; `assistant_text` remains the single public answer.

`turn_timing` can contain the following fields. Stages without a measurement
are omitted.

- `speech_end_to_endpoint_ms` and `speech_end_to_asr_ready_ms` start at the
  last frame classified as speech. `endpoint_to_asr_ready_ms` measures the
  wait from capture completion until the ASR worker finishes the final transcript.
- `asr_ready_to_reply_start_ms`, `reply_start_to_first_text_ms` and
  `reply_start_to_first_pcm_ms` cover host planning, first emitted reply text,
  and the first synthesized PCM callback.
- `speech_end_to_estimated_playback_ms` uses the first nonzero PCM submitted
  to the device and its estimated buffer delay.
- `interruption_to_last_submission_ms` and `interruption_to_stop_ms` start
  at the first confirmed speech frame of the barge-in candidate. They end at
  the last submitted nonzero PCM and the return of the playback stop call,
  respectively. Neither measures the last audible sound in the room.

`listening` is emitted after model warmup and microphone priming. The microphone
stays open across turns and replies by default; actual levels continue during
transcription, thinking, and playback. `microphone_active` is authoritative, so
file/text input never appears to have an open microphone. The renderer must not
open a second microphone stream to draw its activity indicator.

Live hypotheses may revise earlier words and are display-only until the final
transcript arrives. Consumers must replace them rather than append them or send
each hypothesis to the language model. A cleared hypothesis must not leave an
empty message. Ignore partials arriving after that turn's final transcript.

Speech progress follows native playback consumption, independently of generation
and synthesis. It advances by speech segment, rather than estimating word timing.
The offsets count UTF-8 bytes, including the single spaces joining segments;
JavaScript consumers must translate them to string indices without splitting a
code point. Do not mark queued text spoken when receiving `turn_end`, especially
after interruption or with `--no-playback`. Clear any current-segment highlight
at the end of a turn, preserving the last completed boundary. Events from ended
turns or retired sessions must not advance a later reply.

After sustained new user speech during a reply, queued playback is cleared and
the active generation/synthesis turn is cancelled. A `notice` and `listening`
state announce the interruption, followed by `turn_end` with `cancelled: true`
and `interrupted: true`. The next utterance retains its initial audio and uses
the same loaded models and bounded history. Previously generated but unplayed
assistant text is represented in model history as an interrupted response,
rather than a completed answer. Global `stop`/EOF remains a separate permanent
session cancellation. `--no-interruption` selects the half-duplex fallback.

`--events-json --list-devices` emits one `devices` object and exits without
loading models. `--events-json --help` likewise emits one `help` object.
Configuration errors emit an `error` state and return 1. Consumers should accept
new event types/fields, use UTF-8 stream decoding across arbitrary byte chunks,
and keep bounded diagnostic and conversation buffers.

## Checks

`conversation-events` tests JSON escaping, UTF-8 preservation, state
deduplication, clamped finite microphone levels, device records, thread-safe
complete event lines, normal terminal-mode isolation, and fragmented/bounded
stop commands. Setting `CONVERSATION_TEST_MICROPHONE=1` for
`conversation-audio` additionally opens the real microphone and verifies that
the first level follows readiness before cancelling capture.

Renderer state tests cover provisional replacement/finalization, empty clears,
Unicode byte offsets, native progress boundaries, interruption, stale events,
session isolation, and bounded hypotheses. `npm run test:e2e:live` in `desktop/`
checks those display states in a hidden Electron window without loading models
or opening audio devices.
