# Clean terminal interface

This optional Node.js frontend renders the native conversation engine's JSON
events. It uses only Node built-ins; no npm packages or Electron installation
are required. The C++ executable can also run directly without Node.

From the Fabric repository root:

```sh
node engines/speech/conversation/terminal/main.cjs settings.json terminal.log
```

Supply an executable and local models in `settings.json`, for example:

```json
{
  "executable": "/path/to/qvac-conversation-cli",
  "asrModel": "/models/transcribepsy-250m-eu.gguf",
  "llmProfile": "custom",
  "customLlmModel": "/models/language-model.gguf",
  "tts": "supertonic",
  "ttsModel": "/models/supertonic3-q8_0.gguf",
  "speechVadModel": "/models/silero-v6.2.0-ggml.bin"
}
```

Other fields use the conversation defaults. `config.cjs` validates saved settings
and maps them to native CLI arguments; extra native arguments can follow the
log path. The same settings format can be consumed by external frontends.
For a custom profile, `customLlmModel` supplies the model path unless an explicit
`llmModel` is also present; that explicit path takes precedence.

Loading and warm-up status remain visible until the microphone-ready message.
Then provisional input updates on one row, finalized input appears once, and
assistant text streams below it. Native diagnostics and events go to the log.
Control characters in displayed text are escaped so model output cannot send
terminal commands. Normal line breaks and Unicode text remain readable.
Live previews clip complete grapheme clusters by terminal display width so wide
CJK characters remain on one row without separating combining marks.
Logs are created exclusively: choose a new log path for each session. Existing
files, including settings, models, and previous logs, are never overwritten.
The log must open successfully before native inference starts. A later log
write failure requests native shutdown and returns a failure status.
Ctrl+C requests a graceful stop through the native control pipe.

Run the terminal tests from the Fabric root:

```sh
node --test engines/speech/conversation/terminal/tests/*.test.cjs
```
