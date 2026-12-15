# Conversation engine

A local, modular voice bot: microphone audio → utterance detection → TranscribePsy EU
(Parakeet engine) or Whisper ASR → a local GGUF language model → Supertonic,
Pocket, Parler, Chatterbox, CosyVoice3, or Audio8 TTS → speaker output. BotPsy,
Qwen4 35B A3B, Qwen3.5 2B, Qwen3 4B Instruct, and compatible custom GGUF language models use
the same native backend.
The terminal application is `qvac-conversation-cli`.

The application loads and warms all three models, then primes and calibrates
the microphone before announcing `Ready. Listening now`. Input received during
priming and speech-onset detection is retained so the first word is preserved.
Warmup produces no audible reply and does not enter conversation history. A turn
ends after 1500 ms of silence, allowing short breathing pauses within a sentence.
Microphone capture stays open while the assistant responds. Start speaking to
interrupt playback and generation, then finish your new turn normally. Press
Ctrl+C to cancel the whole session and exit.

## Build

For the clean terminal view, Node.js can render the native event stream without
external npm dependencies. Use a settings JSON with your executable and model
paths; additional native CLI arguments can follow the log path:

```sh
node engines/speech/conversation/terminal/main.cjs /path/settings.json /path/terminal.log
```

This view shows loading and warm-up messages until the microphone is ready,
updates provisional input on one row, and streams assistant text. Native
diagnostics remain in the specified log. The native executable alone retains
its ordinary text interface and `--events-json` interface.
Choose a new log path for each session: existing files are refused before native
launch. See the [terminal guide](terminal/README.md) for configuration and tests.

The separate experimental Electron app lives outside Fabric, in the sibling
`speech-to-speech-exploration/conversation-desktop` folder. External frontends
consume the same native event interface; they are not required to run this engine.

The engine now lives in the Fabric monorepo. ASR, LLM, and TTS share its in-tree
ggml; a separate speech repository or pinned LLM snapshot is not required.

```sh
cmake -S . -B build/conversation -DCMAKE_BUILD_TYPE=Release \
  -DFABRIC_BUILD_SPEECH=ON -DSPEECH_BUILD_CONVERSATION=ON \
  -DSPEECH_BUILD_AUDIOGEN=OFF -DSPEECH_BUILD_EXECUTABLES=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build build/conversation --config Release
ctest --test-dir build/conversation -C Release --output-on-failure
```

Standalone configuration with `-S engines/speech/conversation` also uses the
enclosing Fabric checkout by default. For a different layout, pass
`-DCONVERSATION_LLM_SOURCE_DIR=/path/to/qvac-fabric-llm.cpp`.
`CONVERSATION_GGML_SOURCE_DIR` optionally supplies a compatible QVAC ggml source
tree. `CONVERSATION_USE_SYSTEM_GGML=ON` instead consumes an installed ggml package.
The repository umbrella build can also enable this engine with
`-DFABRIC_BUILD_SPEECH=ON -DSPEECH_BUILD_CONVERSATION=ON`; it is opt-in and
requires `BUILD_LLAMA=ON` when adapters are enabled.
The executable reuses the repository's vendored miniaudio for microphone capture,
audio decoding, WAV recording, and playback; no Python runtime is needed.
`CONVERSATION_CLI_OUTPUT_NAME` can select a different executable basename for a
side-by-side build while another session is using the regular binary. Set the
settings JSON's `executable` to the desired binary when using the clean view.

Model-free pipeline and terminal tests can be built separately:

```sh
cmake -S engines/speech/conversation -B build/conversation-tests \
  -DCONVERSATION_BUILD_ADAPTERS=OFF -DCONVERSATION_BUILD_EXECUTABLES=OFF
cmake --build build/conversation-tests --config Release
ctest --test-dir build/conversation-tests -C Release --output-on-failure
```

The [conversation CPU workflow](../../../.github/workflows/speech-conversation-ci.yml)
builds the CLI and adapters without downloading models, then runs CTest's
`conversation-unit` label and `node --test engines/speech/conversation/terminal/tests/*.test.cjs`.
The production build remains opt-in.

## Run

Provide local language-model GGUF, ASR, and TTS weights. Model paths are explicit;
the application does not download weights automatically. A Supertonic
GGUF with embedded voice styles can use its default voice without extra files.

The BotPsy checkpoint used for local validation is pinned to a model repository
revision. Download it with PowerShell and verify the file before running:

```powershell
Invoke-WebRequest -Uri 'https://huggingface.co/qvac/BotPsy-0.8B-GGUFs/resolve/17bb36aa29c58fcde8e321aaaad3f2f7372aa655/botpsy-0.8b-q4_k_m-imat.gguf' -OutFile 'botpsy-0.8b-q4_k_m-imat.gguf'
Get-FileHash -Algorithm SHA256 'botpsy-0.8b-q4_k_m-imat.gguf'
```

Expected SHA256:
`482db2dfdbc8ab7db3d3216fd8ef071d7381dd8547aff9933bc03312839d4d83`.

```sh
qvac-conversation-cli --llm-model /models/botpsy-0.8b-q4_k_m-imat.gguf \
  --asr-model /models/transcribepsy-250m-eu.gguf \
  --tts-model /models/supertonic3-q8_0.gguf
```

On Windows, use the generated `.exe` path. For multi-configuration generators,
look in the `Release` directory. `--help` lists all available flags and their
defaults; `--list-devices` lists available devices without loading models.
Native model and backend diagnostics are quiet by default; use `--verbose` when
investigating a loading or hardware problem.

### Switching language models

Set `--llm-model` to the chosen GGUF and restart the session to load it.
`--temperature`, `--top-p`, `--top-k`, and `--repeat-penalty` set sampling explicitly.
The clean view also accepts a JSON configuration with these model and sampling
values; `config/llm-models.json` records the tested model profiles.

The [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) profile
(`qwen4-35b-a3b`) uses the split Unsloth UD-IQ1_M GGUF. Download both
files from the [pinned GGUF revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_M)
into the same directory and pass the first shard to `--llm-model`. For the
terminal profile's default path, place both files in
`speech-to-speech-exploration/models/qwen4` under the workspace.
Together the shards take about 22.3 GB of disk space. The runtime reads
the large per-layer embedding table on demand. The voice adapter uses the
Qwen4 text chat format and defaults to immediate answers. Use
`--temperature 1.0 --top-p 0.95 --top-k 20 --repeat-penalty 1.0` to
match the profile when running the native CLI directly.

### Desktop tool calls on macOS

Add `--desktop-tools` with a tool-capable model to let the assistant open
Calculator, Calendar, or Notes. Say “Please open Calculator” after the
microphone is ready. The model requests the action, the host opens the application,
and the model receives the launch result before giving a spoken response.
The same flag can be passed to the clean terminal view after the log path.

### Registering tools

An application can supply its own tools in `LanguageModelConfig::tools`
before calling `make_language_model`. Each `ConversationTool` declares a name,
description, JSON object schema, and callback. The active Jinja template must
support both tool definitions and tool calls. Fabric uses the shared llama.cpp
chat parser for the model's format and validates arguments before dispatch. The
callback runs synchronously on the generation thread and receives the turn's
cancellation signal. The host owns permission checks and domain-specific validation.

The supported schema is a closed object with up to 16 named properties and
six required names. Properties support `string`, `boolean`, `integer` (JSON
integer syntax), `number`, and `null`, with optional `enum` and `description`.
The root accepts `properties`, `required`, `description`, and
`additionalProperties: false` (the default for conversation tools).
Unsupported schema keywords or types are rejected at registration.

Fabric runs one call per model response and allows up to 12 call attempts per
user turn. Each result is returned with its call ID. Repeating the same tool
and arguments within a turn returns an error. Set `read_only` for tools that
can safely run again and may need to read updated data.
Argument schema failures can be corrected by the model. A malformed,
incomplete, oversized, or unknown call gets one recovery reply with tools
disabled. Tool-enabled model output is limited to 20 KiB and callback results to 24 KiB.
Tool markup is kept out of speech.
`--max-tokens` limits spoken text across the turn, including tool preambles
and recovery. `LanguageModelConfig::tool_max_tokens` reserves extra generation
tokens when tools are offered. `--reasoning` has a separate private budget on
templates that support bounded reasoning.

```cpp
config.tools.push_back({
    "lookup_order",
    "Look up the status of an order by ID.",
    R"({"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]})",
    [&](std::string_view arguments_json, qvac::conversation::Cancellation & cancellation) {
        return order_service.lookup(arguments_json, cancellation);
    },
});
```

#### CLI example tools

Pass `--tool-workspace /path/to/folder` with a tool-capable model to let it list and read
supported text files in that folder and save Markdown, HTML, or text documents
there. Listings are paginated. Pass the returned `next_page` as `after` to
`list_files` to continue. To authorize replacing one filename for the session,
pass `--tool-replace-document NAME`. On macOS, opening a document hands a
private temporary copy to its default application.
The model can use several tools in one turn. For a long document or several
input files, allow more context, for example `--context 12288`.

The smaller Qwen profile uses [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
through its text generation route. The pinned Unsloth Q4_K_M export is
1,280,835,840 bytes and belongs at
`speech-to-speech-exploration/models/qwen3.5/Qwen3.5-2B-Q4_K_M.gguf` under the
workspace. The catalog records its download URL, exact size, and SHA256:

```powershell
Invoke-WebRequest -Uri 'https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf' -OutFile 'Qwen3.5-2B-Q4_K_M.gguf'
Get-FileHash -Algorithm SHA256 'Qwen3.5-2B-Q4_K_M.gguf'
```

Expected SHA256:
`aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`.
Its sampling preset applies temperature 1.0, top-p 1.0, top-k 20, and repetition
penalty 1.0 using the controls supported by this engine. Presence penalty is not
currently exposed. The voice pipeline requests immediate answers without spoken
reasoning. No vision projector is required for conversation.

The 4B Qwen profile uses [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
an Apache-2.0 non-thinking model. The tested Unsloth Q4_K_M export is 2,497,281,120
bytes. Download it separately to the catalog's local path, or choose its location
as a custom model:

```powershell
Invoke-WebRequest -Uri 'https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf' -OutFile 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
Get-FileHash -Algorithm SHA256 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
```

Expected SHA256:
`3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`.
Its recommended sampling profile is temperature 0.7, top-p 0.8, and top-k 20.
The larger model requires more memory and can respond more slowly on a CPU.

The equivalent terminal configuration remains explicit:

```sh
qvac-conversation-cli --llm-model /models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --llm-name "Qwen3 4B Instruct" --temperature 0.7 --top-p 0.8 --top-k 20 \
  --asr-model /models/transcribepsy-250m-eu.gguf --tts-model /models/supertonic3-q8_0.gguf

qvac-conversation-cli --llm-model /models/Qwen3.5-2B-Q4_K_M.gguf \
  --llm-name "Qwen3.5 2B" --temperature 1.0 --top-p 1.0 --top-k 20 --repeat-penalty 1.0 \
  --asr-model /models/transcribepsy-250m-eu.gguf --tts-model /models/supertonic3-q8_0.gguf
```

`--llm-name` is optional and controls the model identity supplied in host context.
Without it, recognizable filenames provide the family name; arbitrary filenames
use a generic local-model identity. Pass any decoder-only GGUF supported by
Fabric to `--llm-model`. Conversation uses llama.cpp's shared Jinja renderer
and output parser, with ChatML as the fallback for missing template metadata.
Use `--chat-template-file /path/to/template.jinja` to supply a template for the
model, or set `chatTemplateFile` in terminal settings. Existing named
`--chat-template` overrides also work for text chat.
The optional `conversation-qwen-models` test uses `CONVERSATION_TEST_QWEN` for the
local weights path. Setting `CONVERSATION_TEST_QWEN_CASE=topic-change` focuses on
an interrupted explanation followed by a new activity, including rejection of a
draft still pursuing the old subject.

```sh
qvac-conversation-cli --list-devices
qvac-conversation-cli --llm-model /models/botpsy.gguf \
  --asr-model /models/transcribepsy-250m-eu.gguf --tts-model /models/supertonic.gguf \
  --capture-device 0 --playback-device 1 --threads 4 \
  --system-prompt "You are a concise, friendly assistant. Answer in English."
```

The default recognizer is `parakeet`, with the full 25-language TranscribePsy EU
Q8_0 checkpoint as the recommended model and the local launcher's default.
This is the full EU model with embedded CAFE adapters and language gate, rather
than the separate eight-language EU-sub model. See the
[full-EU preparation instructions](../parakeet/docs/models.md#transcribepsy).
Model paths remain explicit when invoking the executable directly.
ASR language defaults to `auto`, enabling the EU language gate. Set `--language en`
for the known-English trunk or `--language other` for the non-English adapter route.
Use `--asr whisper --asr-model /models/whisper.bin` to select Whisper. Whisper additionally accepts
`--vad-model /models/silero.bin` for ASR-side VAD filtering. Live microphone turn
boundaries can additionally use `--speech-vad-model /models/silero.bin`, a
streaming Silero speech/noise classifier that works with either ASR engine.
It is loaded and warmed before microphone readiness. Both speech probability
and calibrated energy must pass before speech is accepted:
`--vad-threshold` caps the calibrated RMS threshold, `--silence-ms` changes the
closing silence, and `--min-speech-ms` rejects brief noises. Calibration adapts
sensitivity to the microphone noise floor. Use `--fixed-vad-threshold` to apply
the configured threshold directly. Quiet initial speech is tested below the old
fixed 0.012 threshold, and captured closing silence is trimmed before recognition.
The local terminal configuration defaults select the bundled Silero 6.2
test model. For other installations, supply a compatible Silero GGML model path.
Omitting the classifier selects energy-only detection and emits a notice.

Both ASR adapters reject utterances below `--asr-min-rms 0.001` before decoding,
including file input, to avoid sending silence into ASR. This guard checks active
20 ms frames rather than averaging speech together with leading/trailing silence;
lower it for quieter speech or set it to `0` to disable it.
It is independent of microphone turn detection and optional Silero filtering.

## Speech interruption

### Letting the assistant interject

The `--assistant-interruption` flag enables conversational initiative during live
microphone input. It is off by default. The selected model can add its own perspective, ask a
useful question, share an observation, disagree, or offer a correction while you
speak. Enabling the flag grants permission for the whole session; a spoken
invitation or factual mistake is not a prerequisite. Asking for corrections
is one possible preference, rather than the definition of the feature.
Explicit live commands such as "interrupt while I'm speaking" or "I'll keep
talking until you interrupt me" request a demonstration. The application handles
these commands with a brief capability acknowledgement during speech, without
requiring a factual correction or an unrelated suggestion. Current requests to
remain silent, quoted discussion, and a general conditional preference to correct
mistakes do not request an immediate demonstration. Unsolicited contributions
continue to depend on the model's judgment.
The ordinary user-barge-in setting remains independent.

User conditions take precedence over general initiative. A direct request such
as "interrupt me when you realize I am saying something wrong" selects a
corrections-only preference, retained through the conversation until a later
instruction changes it. It does not request an immediate acknowledgement while
the user speaks. A later invitation to contribute whenever useful can restore
general initiative. A current request to finish first keeps the assistant quiet
for that live turn.

Corrections-only checks exclude the perspective fallback and acknowledgements;
the timing judge receives the retained user condition and requires a concrete,
completed error. Drafts saying they will wait, or guessing how an unfinished
claim will end, are rejected. Instruction-only and continuation-only chunks do
not invoke correction generation. A proposed correction must address material
in the current statement, rather than introducing an unrelated claim.
Before drafting, an independent current-claim-only `ERROR`/`WAIT` check requires
a clear material error; broadly correct explanations, colloquial shorthand, and
minor omissions should keep listening. This check sees no candidate correction
or earlier factual claims to endorse.
In corrections-only mode, a correction that merely
repeats a complete claim already present in the user's speech is also rejected;
matching normalizes simple number and arithmetic wording without evaluating
whether an equation is true. Final freshness validation repeats the content and
unfinished-statement guards, so a previously prepared draft cannot bypass them
when newer speech arrives. Factual correctness still depends on the selected
model's knowledge and judgment.
The deterministic spoken-preference parser recognizes English commands; other
languages still depend on the model interpreting the retained user instructions.

The optional Qwen model case `CONVERSATION_TEST_QWEN_CASE=conditional-interruption`
replays conditional instructions, incomplete statements, and complete correct and
incorrect arithmetic claims. It checks silence for the non-error cases and a
substantive correction for the explicit error, rather than counting any spoken
acknowledgement as success.
The `conditional-endpoints` case runs the six reported acoustic chunks through
endpoint planning and the real pipeline, including silent history retention, a
valid lava correction, and an explicit question that restores ordinary replying.

In general-initiative mode, the draft path can offer a direct correction before trying a perspective. Its
timing check accepts corrections as well as questions and opinions. Incomplete
predicate endings wait for more ASR context; an explicit self-repair skips the
correction draft without disabling other contributions. Drafts that leak task
instructions or introduce unsupported percentages are rejected before playback.

Checks require a consistent prefix across successive live ASR hypotheses and at
least 32 stable UTF-8 bytes. They run no more often than every two seconds, and
accepted interjections have a ten-second cooldown. The model sees the latest
draft alongside the stable portion. Capitalization and ordinary sentence
punctuation changes do not invalidate the checked words. Changes to words or
numeric punctuation still invalidate an in-flight proposal. Long captures use a
recent window within the model's input budget rather than disabling all checks
when the full transcript grows beyond it. Source alignment has a 64 KiB safety
limit. If speech grows during inference, the model can reassess the prepared
contribution against the latest context, including a revealed punchline or an
answered question. Ordinary words such as "actually" and quoted passages do not
disable interjections. After a semantic refresh, append-only transcript growth
can remain eligible for delivery, so continuous ASR updates do not require the
speaker to pause. Rewrites of the validated transcript still invalidate it.
The model evaluates the refreshed snapshot; later appended speech may arrive
before playback and has not necessarily been assessed semantically.
The same language-model instance handles checks serially while listening,
with no additional model weights or concurrent calls on its context.
Capture continues during decision inference. If a silence-based capture endpoint
occurs while a contribution is being prepared, the partial draft is discarded. The
complete final transcript is then checked against the same spoken preference.
Under a corrections-only instruction, correct or incomplete statements and
continuation announcements are retained in bounded history without a spoken
acknowledgement. A clear question or handoff permits an ordinary answer; a valid
error permits a concise correction. Silence detection alone is not a handoff.
For an assistant-forced endpoint, formatting-only final ASR changes can reuse
the checked draft after policy validation. Changed words or numbers discard it;
the system keeps listening unless the final speech warrants a new correction or
explicitly asks for a reply. A request to change topics cannot inherit a draft
about the previous subject. Fresh user speech during endpoint review cancels
only that private check, retaining the heard words without interrupting capture.
Diagnostics distinguish `vad_endpoint` and `forced_endpoint` and report whether
the action is `KEEP_LISTENING`, a checked contribution, or an ordinary answer.

An accepted interjection closes the current capture turn, finalizes its transcript,
and uses the ordinary speech pipeline to deliver the prepared text. Both
the user transcript and contribution stay in conversation history. A continuation
guard lets the user hear the interjection before their existing speech can count
as a new interruption. Its release windows start when nonzero PCM reaches the
playback callback, rather than when the application decides to interject.
Continued speech and quiet gaps during ASR finalization and synthesis do not
exhaust this protection. Once playback begins, it releases after 250 ms of quiet
or three seconds; subsequent speech can interrupt the assistant when user barge-in is
enabled. A response ending without audio also clears the guard for the next turn.

This mode applies to microphone sessions. Supplied text and WAV input retain
their existing turn-based behavior. Model decisions can choose to keep listening;
the feature targets brief, useful contributions rather than a response to every
partial transcript. Recoverable decision-inference errors disable further checks
for that session while ordinary conversation continues.
Interjections are experimental and use the selected model's conversational judgment and
learned knowledge. BotPsy 0.8B can miss or endorse incorrect claims;
the option does not make it a reliable fact-checker. Live checks use bounded
fast decoding. BotPsy's [published guidance](https://huggingface.co/qvac/BotPsy-0.8B-GGUFs#usage)
recommends thinking mode; longer private reasoning adds latency and is not the
default for these live checks. Active host capabilities
are supplied explicitly to the normal reply prompt. Known false denials of the
enabled speech-interjection capability are repaired before speech and history.
Enabling interjections also prints bounded decision diagnostics to stderr,
including gate metadata, model WAIT decisions, changed-context declines, natural
endpoints, and accepted interjections. `--verbose` adds per-update ASR metadata.

The optional `conversation-interjection-short-session-models` regression uses
`CONVERSATION_TEST_LLM`, `CONVERSATION_TEST_ASR`, and `CONVERSATION_TEST_TTS` model
paths. It feeds short utterances at real-time speed and requires a conversational
contribution's first TTS samples before the speaker finishes, with both an older
capability-denial history and the current acknowledgement. The reported Bitcoin
utterance is also replayed as a model-quality diagnostic, without asserting
that the current 0.8B model reliably identifies its factual error.
The broader typed Bitcoin quality case currently fails with the tested BotPsy Q4 weights:
the model can introduce an unrelated year or assertion, which its own relevance
check accepts. That strict quality check remains failing rather than being
relaxed to count any spoken response as success.
`conversation-interjection-continuous-session-models` uses the same model paths
to replay the reported "I'll keep talking" paragraph at real-time speed. It
requires a contextual spoken response before the utterance ends. Watcher unit
tests also inject multiple ASR updates during semantic validation, so success
does not depend on inference fitting between transcript revisions.
`conversation-interjection-sustained-session-models` replays the reported long
arithmetic transcript with its preceding hearing check. It requires a specific
correct arithmetic contribution and audio before the speaker finishes; a generic
hearing or capability acknowledgement does not pass.

### Live transcripts and user interruption

Microphone input publishes live transcript hypotheses while the user speaks,
including with `--no-interruption`. In the native terminal, each hypothesis
updates the same preview line, and the final transcript replaces it when turn
detection finds the endpoint. Redirected output logs each update on its own line.
The LLM waits for that final transcript before answering. File and supplied-text
input retain their existing one-shot behavior. Preview decoding runs on a bounded
worker queue, so capture and noise/echo detection continue during ASR inference.
Batch-only recognizers preview up to the first 15 seconds and decode the full
captured utterance at the endpoint.
If both ASR turn slots are occupied, capture drops the new utterance as a whole
at its endpoint and asks the user to repeat it. This preserves accepted turn IDs
and keeps the session available after the recognizer catches up. Priming replay
preserves each onset and endpoint, including multiple short utterances.

TranscribePsy EU uses Parakeet's native incremental decoder. Conversation defaults
to the model's chunk geometry, 500 ms of right lookahead, and a 3000 ms automatic
language probe. These are configurable using `--asr-stream-chunk-ms`,
`--asr-stream-lookahead-ms`, and `--asr-stream-language-gate-ms`; zero chunk or gate
selects the engine default. Chunk sizes must be supported by the selected model.
The shorter conversation probe preserves automatic language selection; the
standalone Parakeet engine retains its existing 20-second default probe.
Recognizers without native incremental decoding, including Whisper, provide
throttled previews by retranscribing the growing bounded utterance. Final and
preview inference share one worker and never run concurrently on the recognizer.
Native streams receive a final full-utterance transcription pass after their
streaming context is released. This can correct provisional wording or language
routing before the transcript reaches the LLM. Audio retained for this pass is
bounded by the configured utterance limit.

The JSON event interface distinguishes completed speech, the current speech
segment, and generated text. Progress comes from audio consumed by the playback
device, with a conservative hardware-buffer allowance, using sentence or clause
boundaries rather than estimated word timings. Interruptions leave queued text
pending; `--no-playback` never marks generated text as spoken.
`transcript_partial` and `assistant_progress` expose these updates; ordinary terminal mode prints
`You (live):` previews before the final `You:` transcript.
The workspace launcher `speech-to-speech-exploration/start-conversation.ps1
-Terminal` provides a clean view instead: provisional input updates on the same
row, final input appears once, and assistant text streams under `Assistant:`.
Loading and warm-up status remain visible until the first microphone-ready
message, then routine state messages stay hidden for the rest of the session.
Diagnostics and events are saved to a fresh `logs/conversation/terminal-<timestamp>-<id>.log` inside the
exploration folder. Add `-Diagnostics` for the original native terminal output.
Redirected clean output omits provisional input and terminal escape sequences.

Interruption is enabled by default in microphone sessions. Sustained new speech
stops queued playback, cancels the current LLM/TTS request, and remains buffered
for the next utterance. The same model instances and session continue. History
retains the interrupted user request and assistant text already emitted to the
terminal or API callbacks. A short system-only note marks that response as interrupted and
notes that playback may have stopped before the displayed text. The note guides
the next request, then clears after a completed reply
or history reset. Internal interruption status is never stored as an assistant
answer for the model to imitate. Interruption status remains available in
the turn's terminal event.

With the speech/noise classifier enabled, interruption requires consecutive
speech-confirmed frames rather than loudness alone. Rejected noise is neither
an interruption nor a new ASR turn. `--speech-vad-threshold 0.6` controls neural
confidence; `--interruption-speech-ms 200` controls onset confirmation. Initial
PCM remains in preroll while the classifier fills its first 32 ms window.
Neural onset can take longer for quiet speech, so `--speech-preroll-ms 1500`
retains up to 1.5 seconds before approval; this is a history buffer, not an added
listening delay. Quiet-speech tests verify the initial spoken PCM survives both
startup and interruption. Energy-only detection retains the existing 500 ms.
Increasing confidence or duration trades responsiveness for noise rejection.
Silero is a speech detector, not a dedicated cough recognizer: speech-like
coughs or other vocal sounds can still cause false interruptions.

On macOS, microphone conversations with interruption enabled use Core Audio
voice processing for the default input and output devices. It cancels speaker
echo before speech detection while keeping the microphone open during replies.
Explicit device selection, unavailable voice processing, and other platforms
use playback-reference correlation to reduce self-triggering. Complex
reverberation or loud speakers can still cause false interruptions.
`--no-interruption` restores turn-by-turn capture while keeping startup
calibration. File and text input modes work without a microphone.

The JSON event interface reports microphone activity during responses and
identifies interrupted turns. Configure interruption with `--no-interruption`
and calibration with `--fixed-vad-threshold` and `--vad-threshold`.

### Compare interruption and response timing

Use the same models, devices and prompts for each run. Start with the default
settings and `--events-json`. Repeat with `--playback-barge-in-ms 400`. Ask
for a long reply, say a brief “uh-huh” during playback, then try “actually,
switch to the second topic” during another reply. The experimental gate
requires additional voiced audio after playback begins and allows pauses
shorter than 120 ms within the candidate. The original speech gate still
applies before playback. Check short commands such as “stop” too. The gate
uses acoustic duration and can ignore a short intentional interruption.
`--playback-barge-in-ms 0` selects the default behavior.

To compare response latency separately, repeat with `--asr-fast-final` and
compare `endpoint_to_asr_ready_ms` and the final transcript. It skips the
batch pass if the native streaming final matches its last nonempty hypothesis.
The batch pass still handles revised or empty native results and batch-only
recognizers. Include short commands, exact names, and several input languages
when comparing transcript quality. See [the event fields](app/events.md#events).

For a paired ASR benchmark, set `CONVERSATION_TEST_ASR` to your streaming
model and run `test-conversation-live-recognition-models --benchmark first.wav
second.wav ...`. Set `CONVERSATION_TEST_ASR_LANGUAGE_GATE_MS` to the same
value as in the conversation CLI (3000 for the standard live profile).
The runner streams each WAV at real-time speed in both modes, alternates the
mode order, and reports endpoint latency, whether batch inference ran, and
whether the final transcripts matched. Use the same audio, including the
same trailing pause, for comparable results.

To replay the same overlap through both gates, build the conversation tests
and run the capture test executable in replay mode:

```sh
test-conversation-duplex-capture --replay mic.wav playback.wav silero.bin
```

Use two equal-duration WAVs with a common start. The microphone track should
contain the sound the mic actually received. The playback track is the clean
assistant output, including any leading or trailing silence. Use one overlap
scenario per clip. The command reports the first interrupt on the WAV timeline,
or that the assistant continued. Omit the Silero path to compare with energy
detection only. Replay uses a fixed input threshold and the software echo
reference path. Use a live mic and speakers to check the device and room.

### AmphionLive barge-in

A learned interruption can retain speech shorter than the ordinary onset
threshold. Capture holds finished overlap audio while the score is pending
within the learned gate's quiet window. Encoder backlog clears stale work
and uses duration-based detection for that overlap.

The experimental detector uses the released AmphionLive 1.0 1.7B yield weights
and Nemotron 3.5 ASR streaming encoder. It scores continuous 16 kHz audio on
the encoder's two-frame operating point and uses the learned null vector in
place of AmphionLive's Thinker state throughout playback. The upstream stack
uses this vector during active text generation and switches to its Thinker
state when only playback remains. QVAC's ASR, text LLM, and TTS still own the
conversation. Use this mode to test acoustic yielding across languages.

Obtain `heads.safetensors` from the published 1.7B checkpoint at
`12944596d746d842ad263c8604055da16349c7a7`. Convert it with the repo's GGUF
Python package and `safetensors`. Convert NVIDIA's `.nemo` archive with the
[Fabric Nemotron converter](../parakeet/docs/models.md#nemotron-35-asr-conversion).
The NVIDIA ASR GGUF from Hugging Face has a different layout.

```sh
python engines/speech/conversation/convert-amphionlive-yield-to-gguf.py heads.safetensors yield-1.7b.f16.gguf
qvac-conversation-cli --llm-model llm.gguf --asr-model asr.gguf --tts-model tts.gguf \
  --speech-vad-model silero.bin --amphionlive-encoder-model fabric-nemotron.q8_0.gguf \
  --amphionlive-yield-model yield-1.7b.f16.gguf --events-json
```

`--amphionlive-backend` selects the encoder and yield head backend. It
defaults to `cpu`. `--amphionlive-yield-threshold` defaults to the upstream
0.005 probability threshold. Add `--playback-barge-in-ms 400` to combine the
learned decision with a duration fallback. With the default duration of zero,
the learned decision controls yielding during playback.

Use the following runner to compare legacy detection, the duration gate, and
the learned decision on synchronized microphone and playback WAVs:

```sh
test-conversation-duplex-capture --replay-amphionlive mic.wav playback.wav \
  fabric-nemotron.q8_0.gguf yield-1.7b.f16.gguf silero.bin
```

The AmphionLive checkpoint is Apache 2.0 with inherited upstream notices.
The NVIDIA encoder uses OpenMDW 1.1. Preserve notices and license texts if
redistributing converted weights.

## TTS choices and voice controls

| Engine | Required files | Voice and control settings |
| --- | --- | --- |
| Supertonic (default) | `--tts-model` GGUF | `--voice` selects a baked voice; `--voice-json` supplies an external style. `--pace slow`, `moderate`, or `fast` sets static pace. `--tts-steps` and `--tts-stream-chunk` control synthesis. |
| Pocket | `--tts-model` FlowLM, `--pocket-mimi`, `--pocket-frontend` | `--voice` names a prepared voice file; `--reference-audio` supplies cloning audio where supported by the weights. `--tts-max-tokens` bounds generation. Pace/emotion controls are unavailable. |
| Parler | `--tts-model` GGUF | `--description` describes the voice. `--voice-controls` enables validated per-segment pace/emotion descriptions. `--tts-max-frames` bounds generation. |
| Chatterbox | `--tts-model` T3 GGUF and matching `--chatterbox-s3gen` GGUF | `--reference-audio` clones a voice from a mono WAV of at least five seconds. No reference transcript is needed. Turbo speaks English; Multilingual uses `--tts-language`. `--tts-steps` sets S3Gen CFM steps. |
| CosyVoice3 | `--cosyvoice-model-dir` with component GGUFs and text frontend; optional `--tts-model` LM override | `--reference-audio` clones a voice; `--reference-text` selects zero-shot conditioning with the recording's exact transcript. Leave the transcript empty for cross-lingual timbre conditioning. |
| Audio8 | `--tts-model` LM GGUF and `--audio8-codec-decoder` GGUF | Cloning additionally requires `--audio8-codec-encoder`, `--reference-audio`, and its exact `--reference-text`. Without a recording it uses the model's own voice. `--tts-max-frames` bounds generation. |

```sh
qvac-conversation-cli --llm-model /models/botpsy.gguf \
  --asr-model /models/whisper.bin --tts parler \
  --tts-model /models/parler-mini.gguf --voice-controls \
  --description "A calm female voice speaking clearly in a quiet room."
```

With voice controls enabled, the persistent prompt asks the language model to prefix each
spoken sentence with `[pace=1.0 emotion=neutral]`. The engine validates pace
between 0.5 and 2.0 and emotion against `neutral`, `happy`, `sad`, `calm`, and
`excited`, then removes the prefix before synthesis. Parler receives a native
text description reflecting the selected pace and emotion. These descriptions
express intent rather than a guaranteed numerical speaking rate. Unsupported
controls are rejected instead of silently applied to another TTS engine.

### Reply and speech languages

`--reply-language` controls the LLM's answer text. Its default, `speech`, follows
`--tts-language`, so selecting `pt` also supplies a Portuguese reply policy to
the LLM for the whole session, including follow-up turns. Choose `auto` to follow the latest user's language, or set
an explicit code such as `pt`, `pt-BR`, `en`, or `es` independently of TTS. Explicit
user requests to change language remain allowed. Restart the session to apply
a changed configuration policy.

The equivalent terminal flags are `--tts-language pt --reply-language speech`,
or `--reply-language auto` for automatic matching. A reply-language setting does
not add languages to a TTS model: Chatterbox Turbo is English-only; use the
matching Multilingual T3 and S3Gen files for Portuguese. Recognition language
remains separate and may stay `auto` with TranscribePsy EU.

The optional `conversation-reply-language-models` test replays a dialogue using
the selected LLM without loading ASR or TTS. Set `CONVERSATION_TEST_LLM` and
`CONVERSATION_TEST_REPLY_FIXTURE` to a UTF-8 fixture containing a language code,
a line of common vocabulary markers, and one user message per subsequent line.
It checks those markers across replies rather than requiring exact sampled
wording. `CONVERSATION_TEST_REPLY_POLICY` can override the default `speech` policy.

### Select local synthesis models

Set `--tts` to the synthesis engine and provide its component paths from the
table above. Each model is loaded at session startup; changing an engine requires
compatible weights, not a filename change alone.

Parler Mini accepts `parler-mini-v1-q8_0.gguf` and a natural-language voice
description through `--description`. Supertonic 3 accepts `supertonic3-q8_0.gguf`;
omit `--voice` and `--voice-json` to use its embedded default voice.
Parler and Supertonic do not clone reference
recordings. Parler controls its voice through a description; Supertonic accepts
its embedded voice names or a compatible `--voice-json` style file.

Parler's factory caption names Jon, one of the English Mini/Large model's trained
speakers, instead of leaving speaker identity unspecified. Keeping
the same named speaker and caption improves consistency across separate
sentences, but does not guarantee identical timbre. Other Parler checkpoints,
such as Indic, need names and descriptions appropriate to that checkpoint.

Parler uses `--tts-stream-chunk 0` by default: each semantic segment is fully
synthesized before playback. This avoids gaps inside a sentence when CPU
inference cannot keep up with playback; it does not make inference faster.
Positive values enable incremental audio every N decoder frames (about 86 frames
per second of audio). Next-segment synthesis still overlaps current playback.

### TTS acceleration and speed

GPU acceleration requires both a build containing the backend and a request to
use it. The CPU-only build with `--tts-gpu-layers 0` runs TTS on CPU, including
when `--tts-backend auto` is selected. For a Vulkan-capable build, pass
`--tts-backend vulkan --tts-gpu-layers 1`; the LLM and ASR settings remain separate.

Native backend diagnostics establish which device actually runs inference;
use `--verbose` to inspect placement. Backend availability and speed depend on
the machine and build.

From the Fabric repository root, build that optional executable with:

```sh
cmake -S engines/speech/conversation -B ../speech-to-speech-exploration/runtimes/fabric-conversation-vulkan \
  -DGGML_VULKAN=ON -DCONVERSATION_CLI_OUTPUT_NAME=qvac-conversation-cli-vulkan
cmake --build ../speech-to-speech-exploration/runtimes/fabric-conversation-vulkan --config Release
```

The unified Fabric build places executables under the build directory's `bin/`.
The local `speech-to-speech-exploration/build-conversation.ps1` helper builds from
the monorepo root and copies the CLI into its canonical `runtimes/conversation-vulkan`
folder for local launcher discovery. Use a separate build directory when
switching between standalone and monorepo-root configuration.

On this workspace's Radeon RX 7600 XT driver, current cooperative-matrix kernels
caused a native driver crash. The local build helper uses
`-DGGML_VULKAN_DISABLE_COOPMAT=ON`; this retains Vulkan GPU inference. The same
setting can be passed to manual builds on affected drivers. The helper's
`-EnableVulkanCooperativeMatrices` switch opts back in after a driver update.

Real-time factor (RTF) is synthesis wall time divided by generated audio duration:
below 1 means generation is faster than playback. The optional model harness
reports RTF, first-audio latency, and audio duration. `CONVERSATION_TEST_TTS_TEXT`,
`CONVERSATION_TEST_TTS_DESCRIPTION`, `CONVERSATION_TEST_TTS_THREADS`,
`CONVERSATION_TEST_TTS_MAX_FRAMES`, and `CONVERSATION_TEST_TTS_CHUNK` control the
diagnostic workload. `CONVERSATION_TEST_TTS_BACKEND` and
`CONVERSATION_TEST_TTS_GPU_LAYERS` select the compute backend; optional
`CONVERSATION_TEST_TTS_ASR_MODEL` transcribes generated PCM for inspection.

### Clone a voice

Select Chatterbox, CosyVoice3, or Audio8 with `--tts`, provide the model assets,
and pass a clean local WAV through `--reference-audio`. Audio8 also needs the
recording's exact transcript through `--reference-text`; CosyVoice3 accepts it
for zero-shot conditioning. Model files and reference recordings remain local.

Pocket uses a prepared voice from its matching native bundle: `flow-lm.gguf`,
`mimi.gguf`, `frontend.json`, and `voice.gguf`. Pass their paths through
`--tts-model`, `--pocket-mimi`, `--pocket-frontend`, and `--voice` respectively.
Changing the engine alone does not convert another engine's model.
The standard released Pocket weights cannot clone microphone recordings;
the terminal's reference-audio option requires separate encoder-enabled weights.

Use a single speaker with minimal background noise or music. For CosyVoice3,
5–15 seconds is recommended (the engine accepts 0.5–30 seconds). Its model
directory must include the LLM, flow, HiFT, vocab/merges frontend, and default
voice assets; reference cloning also requires S3 speech-tokenizer and CAM++
speaker-encoder GGUFs. See the [CosyVoice3 asset guide](../tts/docs/cosyvoice3.md).
For Audio8, enter what the recording actually says; an inaccurate transcript
degrades the clone. Chatterbox and CosyVoice3 prepare their reference conditioning
when the synthesizer loads, before microphone readiness.
Audio8 reads the recording once at startup, but its current native API encodes
the reference again for each spoken segment, which adds synthesis latency.

For a microphone conversation, replace the TTS portion of your usual command:

```sh
qvac-conversation-cli --llm-model /models/botpsy.gguf \
  --asr-model /models/transcribepsy-250m-eu.gguf --tts chatterbox \
  --tts-model /models/chatterbox-t3.gguf --chatterbox-s3gen /models/chatterbox-s3gen.gguf \
  --reference-audio /voices/speaker.wav

qvac-conversation-cli --llm-model /models/botpsy.gguf \
  --asr-model /models/transcribepsy-250m-eu.gguf --tts cosyvoice \
  --cosyvoice-model-dir /models/cosyvoice3 --reference-audio /voices/speaker.wav \
  --reference-text "The exact words spoken in the reference recording."

qvac-conversation-cli --llm-model /models/botpsy.gguf \
  --asr-model /models/transcribepsy-250m-eu.gguf --tts audio8 \
  --tts-model /models/audio8-lm.gguf --audio8-codec-decoder /models/audio8-decoder.gguf \
  --audio8-codec-encoder /models/audio8-encoder.gguf --reference-audio /voices/speaker.wav \
  --reference-text "The exact words spoken in the reference recording."
```

The new engines use their native callbacks for playback and support
request cancellation when the user interrupts. Chatterbox supports progressive
audio with a positive `--tts-stream-chunk`; zero keeps full semantic segments.
Audio8 streams progressively. CosyVoice3 currently renders each sentence in full
before delivering its audio, even when chunk callbacks are enabled; sentence
lookahead still overlaps synthesis with playback. They do not support the Parler
`--voice-controls` protocol or static `--pace`. Leave `--tts-steps` at zero for
CosyVoice3 and Audio8. Model sizes and synthesis speed vary; selecting a cloning
engine does not guarantee real-time performance on every device. See the native
[Chatterbox](../tts/docs/chatterbox.md), [CosyVoice3](../tts/docs/cosyvoice3.md), and
[Audio8](../tts/docs/audio8.md) guides for supported weights and conversion.

The optional `conversation-voice-cloning-models` test checks audible PCM,
callback cancellation, and subsequent request reuse with real local weights.
Set `CONVERSATION_TEST_CLONE_ENGINE` to `chatterbox`, `cosyvoice`, or `audio8`,
`CONVERSATION_TEST_CLONE_MODELS` to the workspace TTS models directory (using
the fixture filenames documented in the test source), and
`CONVERSATION_TEST_CLONE_WAV` to `engines/speech/tts/test/reference-audio/jfk.wav`.
Without these variables it skips; the model-free cloning option and delivery
tests always run.
The same harness accepts `pocket` to test the matching prepared-voice bundle in
the models directory's `pocket` subfolder; no reference WAV is needed in that mode.
It also accepts `supertonic` and `parler` to check the local Supertonic 3 Q8 and
Parler Mini Q8 defaults, including cancellation and reuse without reference audio.

Zero GPU layers select CPU by default. ASR and TTS backend selection defaults to
`auto` when layers are enabled. For compatible accelerator builds, use
`--llm-gpu-layers N` (`-1` offloads all layers), `--asr-backend NAME`,
`--asr-gpu-layers N`, `--tts-backend NAME`, and `--tts-gpu-layers N`.
`--backends-dir DIR` points to runtime-loaded ggml backends. Available hardware
and validated coverage depend on the selected model engine.

## Assistant context and conversation style

The selected model is told that it is the language-model step in QVAC Conversation: the
application transcribes speech before passing text to it, and synthesizes its
reply afterward. Runtime context identifies the configured recognition and
synthesis components, the actual input mode, and playback/interruption settings.
Only model basenames enter this context, not private
directory paths. The model can acknowledge that a spoken message reached the
assistant while remaining accurate about receiving text rather than raw audio.

The default style is warm and brief: ordinary questions use one or two short
sentences, and microphone checks receive a short confirmation without an
unsolicited introduction or pipeline explanation. Host facts are background
information rather than a first-person reply script. Explicit requests for
detail still receive explanatory paragraphs and examples. `--system-prompt`
customizes this style; application context remains
present. Library integrations can supply `PipelineConfig::runtime_context` and
inspect `effective_system_prompt(config)` before constructing a pipeline.
Host facts and the style remain in the system message when history is trimmed
or cleared. For a long new turn, if the first generated sentence exactly repeats
the previous complete answer and that answer is also a literal system-prompt
example, the pipeline retries once with that example removed from a temporary
system message. It publishes no text or speech from the discarded attempt.
History, the latest user input, and saved settings are preserved; the second
attempt is delivered normally, so this recovery does not guarantee factual
accuracy or eliminate every possible repetition.

`config/defaults.json` is the shared source for native and clean-terminal defaults.
CMake embeds it in the native build; the Node.js configuration loads the same
file. `--repeat-penalty` and `--repeat-last-n` configure the recent-output token
penalty used to discourage repetition during longer replies. Reply limits are
safety caps, not instructions to make every answer that long. Model-generated
end-of-answer tokens can still end a response early.
Saved factory prompts from earlier versions migrate to this style while
custom prompts, response limits, and audio settings stay intact.
Real BotPsy regressions cover the reported hearing phrase and paraphrases,
ordinary greetings, contextual feedback, explicitly detailed explanations, and
an actual pipeline sequence that interrupts Bitcoin and asks about blockchain
twice. The interruption tests check model-visible history as well as generated
answers. A file-input smoke test can transcribe a hearing check from a WAV file
without opening a microphone session.

## Streaming, state, and limits

### Recoverable speech failures

`--tts-retries N` sets a per-segment retry limit from 0 to 3 (default 1).
A failed segment is retried only when
it emitted no PCM. Already synthesized segments are not regenerated. If some
PCM was emitted or retries are exhausted, valid queued audio drains, the turn
is marked `failed`, and the microphone conversation remains available. User
interruption or shutdown takes precedence over a concurrent synthesis failure.
Model errors, invalid PCM, and output-device/callback errors still propagate.
There is no forced preemption of an inference kernel already running.

Failed turns retain the generated answer and the actual playback prefix. The
next prompt explains that a request to continue should resume only the unheard
remainder. Successful speech does not trigger another LLM request; continuation
requires the next user input. `TurnResult` exposes `speech_failed`, `speech_error`,
and `synthesis_retries`; terminal events expose the outcome.

### Conservative word feedback

`--playback-feedback word` enables optional refinement in live microphone
sessions. `segment` remains the default. The host retains a bounded copy of
only the partial speech segment's played PCM, resamples it to 16 kHz, and asks
the existing recognizer to transcribe it after the next user transcript finishes.
The same ASR worker serializes both jobs. Active or resumed microphone speech
takes priority and can skip or cancel reference recognition. No second model
or recognizer instance is loaded, and capture continues while work is queued.

Only matching source words can advance the heard prefix. The last recognized
word is always withheld because ASR can complete a cut-off word. Audio under
400 ms, silence, invalid samples, divergent recognition, and missing retained
prefixes leave segment feedback unchanged. This is conservative ASR confirmation,
not forced-alignment timestamps or a guarantee about every word the listener heard.
The rolling PCM window is capped at 30 seconds plus at most one frozen snapshot;
main takes that snapshot immediately after playback stops. Queued/unplayed PCM
and headless synthesis are never credited as heard. Refinement updates model
history and publishes the corrected prefix through an `assistant_heard` event.

### Bounded private reasoning

`--reasoning` enables a hidden reasoning phase on a thinking-capable GGUF.
`--reasoning-tokens N` limits that phase to 1–512 tokens (default 64), independently
of the final answer's `--max-tokens` ceiling. Both native and clean-terminal
defaults leave reasoning off. The model must support thinking in its active
generation template; Qwen3.5 2B is tested, while Qwen3 4B Instruct rejects the
option clearly. Historical thinking cleanup in a non-thinking template does
not qualify as support.

When the private limit is reached, the adapter closes the reasoning span and
allows the final answer its separate budget. Private tokens and delimiters do
not reach terminal output, TTS, or conversation history. Cancellation stops the phase
before an answer is published. Thinking adds time before first speech; it does
not create a separate written answer or a second spoken response. Existing
private interjection judgments keep their own bounded total token budget.

Optional real-model checks are `conversation-speech-recovery-models`,
`conversation-word-feedback-models`, and `conversation-private-reasoning-models`.
Their sources document the model-path environment variables; unset paths skip
these checks with exit code 77. Model-free tests cover failure/retry boundaries,
reference-ASR priority, stale refinement rejection, budgets, and cancellation.

Speech synthesis receives a sanitized copy of each reply segment. Unicode 17
emoji sequences, skin tones, flag decorations, and emoji presentation markers
are omitted from that copy; ordinary multilingual text remains intact. Decorated
keycap digits retain their base and decorative arithmetic operators map to ASCII
operators. Markdown bold asterisk runs (including combined bold/italic runs and
delimiters split across speech segments) are stripped from the TTS copy. Single
multiplication asterisks and numeric power expressions remain intact.
Emoji-only and bold-marker-only segments skip TTS, while their original text remains in
the transcript and conversation history. Playback progress retains offsets into
that original text. The same filter covers ordinary replies and interjections.
Tables are pinned to Unicode data with the license in `src/unicode-emoji.LICENSE`;
`scripts/generate_emoji_ranges.py` verifies the source hash when regenerating them.

Inference prioritizes continuous speech over generating the rest of an answer
far ahead. Once a complete segment is ready, the LLM yields at its next token
callback while TTS computes. Generation resumes while the synthesizer delivers
prepared PCM, with at most one completed segment waiting ahead. The next segment
can still be synthesized while current audio plays; playback is not serialized
with generation. This cooperative scheduling also avoids flooding a shared GPU
with later LLM work. An already running inference step finishes before yielding.
Cancellation and inference failures release waiting stages.

Text remains visible as segments are produced, but long answers may now appear
closer to the spoken progress. This prioritization does not make a slow model
faster or guarantee uninterrupted speech when generation cannot keep up.

The optional `conversation-playback-priority-models` regression uses
`CONVERSATION_TEST_PLAYBACK_LLM` for a Qwen GGUF and
`CONVERSATION_TEST_PLAYBACK_MODELS` for the local TTS models directory. It warms
the models, runs real GPU inference, and paces PCM delivery without opening the
speakers. Its trace checks that speech arrives before the LLM finishes the reply
and that next-segment synthesis still overlaps current playback.

Microphone ASR publishes partial transcripts during bounded utterances and
finalizes them at the turn boundary. LLM token callbacks produce sentence-sized TTS
requests, and model-native TTS PCM callbacks feed a bounded playback buffer.
LLM generation, TTS synthesis, and playback run as separate stages. Generated
text is published without waiting for its speech; pending text is bounded by
the configured reply byte limit. A synthesis worker prepares upcoming speech
while current audio plays, through a two-second PCM queue and 100 ms delivery
blocks. Playback adds its own bounded two-second buffer. Text and audio callbacks
remain serialized on the calling thread. Full buffers apply backpressure.
Cancellation discards queued output and waits for active inference before the next turn.
The synthesis worker is reused across turns, including interruption recovery,
so model caches remain on one thread. Its Supertonic caches are released on that
thread when the pipeline closes.

Complete sentences are emitted as soon as available. Longer text prefers clause
punctuation after a 240-byte soft target and falls back to a space at the hard
segment limit. Supertonic synthesizes each selected segment intact by default,
preserving continuation intonation for clauses instead of splitting again every
50 characters. `--tts-stream-chunk 0` selects this behavior; a positive value
explicitly enables internal chunks measured in Unicode code points, not LLM
tokens. `--segment-chars` sets the outer hard limit. Speech remains incremental
across segments; individual engines may buffer a complete segment internally.
If synthesis cannot keep up with playback on the selected hardware, gaps can
still occur.

Supertonic also generates silence inside its PCM around each sentence. Preparing
the next sentence ahead of time does not remove that padding. Conversation now
trims only the outer quiet regions of each complete Supertonic audio chunk,
retaining 80 ms before speech and 120 ms afterward by default. Retained speech
samples and pauses inside the chunk stay unchanged. The detector uses 10 ms RMS
windows and adapts its threshold downward for quieter voices; margins protect
initial and final quiet phonemes. This processing does not add silence where a
model already has a shorter boundary.

`--tts-leading-silence-ms`, `--tts-trailing-silence-ms`, and `--tts-silence-rms`
control the margins and RMS ceiling (default approximately 0.003162, or -50 dBFS).
`--no-tts-trim-silence` restores the native Supertonic audio exactly.
These controls apply to the Supertonic adapter;
Pocket and Parler output is unchanged.

The real Supertonic regression concatenates two prepared sentences and measures
their boundary using 10 ms RMS windows. The access/record example followed by
“Everyone can verify it” contained 940.6 ms of quiet audio before processing and
200 ms afterward. The test also verifies that processed audio is a contiguous,
unchanged slice of the native output, including internal pauses, and that
disabling trimming restores the native PCM exactly. Optional
`CONVERSATION_TEST_SPEECH_EDGE_DIR` saves before/after WAV artifacts.

The speech-continuity regression checks generation/synthesis overlap, bounded
queue backpressure, interruption with queued output, callback thread affinity,
and error recovery. With the local Supertonic 3 Q8 model, the sentence “This
process ensures that all participants have access to an accurate record of
every transaction made on the network.” produced one audio chunk with the new
default, versus two with the previous 50-code-point setting. Measured synthesis
times were 825 ms and 1052 ms respectively; these are local measurements, not
cross-device latency guarantees. Real-model interruption/follow-up tests also passed.

An additional regression uses real Supertonic with simulated realtime playback:
the next sentence began synthesis at 7301 ms while the current sentence played
until 9547 ms. Its scripted input text was delivered immediately. The test
asserts overlap rather than those machine-specific timings. A streaming Silero
test rejects loud random/tonal noise without interruption or a new ASR turn,
then confirms interruption on real spoken input.

Default limits are 120 seconds per utterance, 768 reply tokens, 4096 LLM context
tokens, 12 retained history messages, 16384 history bytes, 2048 input bytes,
4096 output bytes, and 640 bytes per synthesis segment. The system prompt remains in history as
old completed turns are removed. Each LLM turn clears and rebuilds its KV state
from bounded history. This bounds session state; it does not prevent model
hallucinations or guarantee instruction following. Loaded model weights and
each selected engine's working memory still need to fit the device.

The utterance limit is a storage safety bound, not a turn-ending timeout. If a
microphone turn fills that buffer, capture continues until the closing silence;
the entire oversized turn is discarded with a terminal notice and listening
continues. No truncated transcript is submitted to the language model. Configure
`--max-utterance-ms` for a different bound or `--silence-ms` for a different pause.

Although flags use names such as `--history-chars`, character limits count UTF-8
bytes, with truncation preserving complete code points. History must fit the
effective system prompt (application context plus style) and one maximum input
and reply. Native CLI preflight checks this exact byte budget before loading
models. Smaller LLM contexts may require
lower history/input/output limits. Model contexts that cannot fit the prompt and
reply reservation fail explicitly.

No speaker diarization is currently attached to the single-user terminal flow.
The recognition interface permits adding an attributed recognizer later.

## File input, recording, and repeatable runs

`--input-wav` reads one audio file, converts it to mono 16 kHz, and rejects input
longer than the configured utterance limit. `--text` skips ASR model loading.
`--no-playback` runs without opening audio devices. `--output-wav` records the
generated audio as a mono float WAV; across repeated turns it concatenates speech
without inserting conversation pauses. The output path is created or overwritten.

```sh
qvac-conversation-cli --llm-model /models/botpsy.gguf \
  --tts-model /models/supertonic.gguf --text "Say hello in one short sentence." \
  --no-playback --output-wav hello.wav

qvac-conversation-cli --llm-model /models/botpsy.gguf \
  --asr-model /models/transcribepsy-250m-eu.gguf --tts-model /models/supertonic.gguf \
  --input-wav question.wav --no-playback --output-wav answer.wav

qvac-conversation-cli --llm-model /models/botpsy.gguf \
  --tts-model /models/supertonic.gguf --text "Reply with one short greeting." \
  --turns 100 --max-tokens 32 --no-playback
```

Text/file input defaults to one turn. `--turns N` repeats the same input in the
same session for bounded-state testing; microphone mode defaults to unlimited
turns. The terminal reports elapsed turn time and retained message count.
Exit status is 0 on success, 1 on a configuration/runtime error, and 130 after
Ctrl+C. Cancellation propagates to recognition, LLM decoding, synthesis, and
playback; work already executing inside a backend may finish before it exits.

## Library integration

`include/conversation/pipeline.h` defines `Recognizer`, `LanguageModel`,
`Synthesizer`, `Cancellation`, and `Pipeline`. The adapters factory header is
`include/conversation/adapters.h`. Call `Pipeline::run_audio` with mono 16 kHz
float PCM, or `run_text` with a transcript. A nonzero
`PipelineConfig::max_utterance_samples` sets an exact sample
limit; zero retains the legacy seconds-based limit. CLI millisecond limits use
the same integer sample count for WAV decoding and pipeline validation.
`TurnCallbacks` exposes transcription,
clean speech segments, and output PCM with its sample rate. Audio pointers are
valid only during the callback; returning false stops downstream audio delivery.
A pipeline has one turn-owning caller; another thread can signal cancellation.
`InterjectionEvaluator` shares that caller's language model for decision checks.
Live callers can use `draft()` to prepare a private sentence, then validate it
once with `still_applies()` against a fresh ASR snapshot before allowing speech.
Drafts are not accepted decisions. `evaluate()` combines drafting and validation
for callers that already have a fixed snapshot. The terminal uses the split path
to avoid grading an obsolete snapshot and then grading the same proposal again.
`Pipeline::run_interjection()` sends an already prepared contribution through the
normal speech callbacks and history without generating it a second time.

Interrupted turns retain the assistant text already emitted through `on_text`,
including when playback is interrupted after generation finishes. Text still
queued inside the pipeline is excluded. The terminal host also retains a
separate playback outcome after audio drains or stops: `completed`, `interrupted`,
`failed`, `stopped`, or `not_played` (including successful `--no-playback` synthesis). The next model prompt
includes host records identifying each retained assistant message, its fully
played `heard_prefix`, and any `partial_segment` that began playing. Generated
text remains intact in the assistant message. Progress uses UTF-8 byte boundaries
and completed speech segments measured by device playback, not estimated word
timings. Optional word feedback can advance a conservative prefix inside a partial
segment. The model is told that remaining words are unconfirmed; normal playback
completion does not imply an exhaustive answer.
Playback records count against the history budget and leave with their messages
when history is trimmed or cleared. Nothing adds a spoken interruption marker.

Library callers report playback with `Pipeline::record_speech_outcome(result,
outcome)` after their output drains or stops. `SpeechOutcome` carries a status,
`spoken_chars` (the fully played prefix), and `speaking_chars` (the end of the
segment that began playing). Offsets refer to the original `TurnResult::reply`;
duplicate and stale reports are ignored. Callers without playback feedback retain
the generic interruption note. Model-free tests cover partial and completed
playback, interruption before first audio, shutdown during playback, UTF-8
boundaries, headless output, and history budgets. The optional Qwen regression
`CONVERSATION_TEST_QWEN_CASE=playback-outcome` checks whether the model distinguishes
a generated parcel code from one already spoken.

The language-model repetition sampler accepts the prompt tokens before
generation so its configured repetition window includes conversation context.
Audio transcriptions drop ASR `<unk>` placeholders before display and generation;
intentionally typed text is preserved.

The [terminal event protocol](app/events.md) exposes the same behavior to visual
frontends and other tools. `--events-json` emits NDJSON with microphone levels,
states, transcripts, reply segments, and turn metrics. `--control-stdin` accepts
`stop` to cancel a session. Both flags are optional; ordinary terminal output
and all model/device/configuration arguments remain independently usable.

## Local validation

Validated on Windows x64 with GNU C++ 14.2, CPU execution, and four threads per
component. All thirteen native CTest cases passed, including real-model adapter
checks with both ASR engines and the digital-silence regression. Real-model checks used BotPsy
0.8B Q4_K_M and Supertonic 3 Q8_0 unless another model is named below. Timings
exclude model loading and describe this machine rather than a latency guarantee.

| Check | Result |
| --- | --- |
| Text greeting → BotPsy → Supertonic WAV | 463 ms |
| Greeting WAV → Whisper tiny → BotPsy → Supertonic WAV | 1058 ms |
| Greeting WAV → Parakeet TDT Q8 → BotPsy → Supertonic WAV | 1083 ms |
| BotPsy → Parler mini Q8 with voice controls → speech | 4208 ms |
| BotPsy greeting → default Jabra speaker playback | 1857 ms including playback |
| Greeting WAV → Whisper tiny with Silero v6.2 → BotPsy → Supertonic WAV | 1175 ms |

Native adapter model tests also exercised repeated model reuse, callback
cancellation, context eviction, and recognition of the JFK fixture word
"country" with both ASR adapters. Default Jabra microphone initialization
succeeded, and Ctrl+C exited a session waiting for speech. Pocket's adapter has
not been validated with real weights. This validation does not establish
long-session instruction adherence or hallucination rates.

The assistant-context regressions run the actual BotPsy 0.8B weights against
hearing acknowledgement, the ASR/BotPsy/TTS roles, warm responses, requested
detail, a concrete example, interrupted topic changes, and screen/file access
limits. Raising the reply budget alone still produced hearing denials with the
old prompt. The shared host context corrected these cases; a recent-token
penalty of 1.1 over 64 tokens removed repeated long sentences observed with a
penalty of 1.0. The final thirteen-case run also exercised the real-model duplex
interruption regression without opening microphone or playback devices.
These focused checks do not guarantee that this small model will always obey
requested length, avoid factual errors, or follow every instruction.

A same-process soak completed 300 of 300 full Whisper → BotPsy → Supertonic turns
with exit status 0 in 189.428 seconds. Median turn latency was 625 ms, p95 was
648 ms, and the maximum was 703 ms. Retained history peaked at 11 messages.
Peak working set was 1538.02 MiB, final working set was 1457.09 MiB, and final
private memory was 2654.87 MiB. Comparing average memory over turns 20–69 against
the last 50 turns showed changes of −0.16 MiB working set and −0.21 MiB private
memory, with no growth observed in that run. The input was the same greeting
WAV each turn; this tests resource stability rather than conversation quality.
The machine-local summary is `build-conversation/soak-300.summary.json` outside
the repository.

The default ASR was subsequently changed to the full TranscribePsy-250M-EU Q8_0
model, converted with the repository converter from source revision
`e01f1fe758d3516172fddc2c2bb04baeb648a1bd`. The checkpoint, adapters, and gate
were verified against the source repository's SHA256SUMS before conversion.
Automatic language routing passed repeated JFK recognition (expected word
"country"), French recognition (expected word "linguistiques"), cancellation,
and the silence regression. All eleven CTest cases passed with real full-EU
recognition enabled. The full greeting pipeline completed in 1052 ms and the
French audio pipeline in 1250 ms; both produced speech successfully. Earlier
Whisper timings and the 300-turn soak above remain specific to that configuration.
A subsequent full-EU run completed 100 repeated greeting audio turns in one
process with exit status 0, retaining at most 11 history messages.

Startup/turn-end regressions cover silent model warmup, primed microphone
readiness on the Jabra input, 25 seconds of uninterrupted speech, one-second
breathing pauses, and waiting for silence after buffer overflow without returning
truncated audio. A 33-second WAV also passed the full default TranscribePsy EU →
BotPsy → Supertonic pipeline, with the complete three-part transcript retained.

The interruption regressions exercise the same capture processor with retained
speech during priming, quiet first speech below the old fixed threshold, delayed
and scaled playback echo, and user speech over louder playback. A real-model
test warms full-EU automatic recognition, BotPsy, and Supertonic, interrupts an
active reply, recognizes the preserved next utterance, and produces the next
reply with the same instances and bounded history. Jabra capture/playback checks
verify queued audio is flushed and the device resumes for a later reply.

For the current workspace, a local convenience launcher outside the repository
is available at `speech-to-speech-exploration/start-conversation.ps1`. Use
`-Terminal` for the clean terminal interface with saved model, voice, and tuning
settings; native CLI arguments are forwarded. Its companion
`build-conversation.ps1` builds the current Fabric monorepo. Build caches,
executables, logs, and saved configuration stay inside that exploration folder.

```powershell
& D:/TetherDev/win/speech-to-speech-exploration/start-conversation.ps1 -Terminal
& D:/TetherDev/win/speech-to-speech-exploration/start-conversation.ps1 -Terminal --help
& D:/TetherDev/win/speech-to-speech-exploration/start-conversation.ps1 -Terminal --text 'Say hello briefly.'
```

On another machine, use the build and explicit model-path commands above.
