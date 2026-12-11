# Run llama-tts on an iPhone

The app runs the same CLI as macOS from its Documents directory. It accepts all
`llama-tts` arguments, saves the output WAV and writes `llama-tts.log` with the
CLI timings, process wall time and memory footprint, including the neural
memory counters provided by the OS.

Configure a signed arm64 build from the repository root. Set `TEAM` to your
Apple development team and `BUNDLE` to a benchmark bundle ID provisioned for
your device.

```sh
cmake -S tools/tts/ios -B build-tts-ios -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 \
  -DLLAMA_TTS_IOS_TEAM="$TEAM" -DLLAMA_TTS_IOS_BUNDLE_ID="$BUNDLE"
xcodebuild -project build-tts-ios/llama-tts-ios.xcodeproj -target llama-tts-ios \
  -configuration Release -sdk iphoneos -allowProvisioningUpdates build
```

Select a device from `xcrun devicectl list devices` and install the app.
Use `-h` as a smoke test and fetch the log to confirm that the CLI printed its
help. For initial launches, iOS may require trusting the developer in
Settings > General > VPN & Device Management.

```sh
xcrun devicectl device install app --device "$DEVICE" \
  build-tts-ios/Release-iphoneos/llama-tts-ios.app
xcrun devicectl device process launch --device "$DEVICE" --console \
  --terminate-existing "$BUNDLE" -- -h
xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$BUNDLE" --source Documents/llama-tts.log --destination ./tts-help.log
```

Stage the Qwen3-TTS Base GGUF and matching projector under `Documents`. Set
`TALKER`, `PROJECTOR` and `REFERENCE` to filenames in the current directory.
`REFERENCE` is a short speaker reference WAV.

```sh
for file in "$TALKER" "$PROJECTOR" "$REFERENCE"; do
  xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
    --domain-identifier "$BUNDLE" --source "$file" --destination "Documents/$file"
done

xcrun devicectl device process launch --device "$DEVICE" --console \
  --terminate-existing "$BUNDLE" -- -m "$TALKER" -mm "$PROJECTOR" \
  --tts-speaker-file "$REFERENCE" --tts-lang en \
  -p "The lighthouse keeper climbed the stairs and looked out over the ocean." \
  --seed 42 --temp 0 -n 96 -c 1024 -b 128 -ub 128 \
  -ngl 99 --verbosity 3 --output ios-metal.wav

xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$BUNDLE" --source Documents/llama-tts.log --destination ./ios-metal.log
xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$BUNDLE" --source Documents/ios-metal.wav --destination ./ios-metal.wav
```

For a CPU run use `--device none -ngl 0 --no-mmproj-offload` and name the output
`ios-cpu.wav`. The next run replaces `llama-tts.log`.

For Core ML, configure with `-DMTMD_QWEN3TTS_COREML=ON` and use the
compiled code predictor for the exact projector GGUF. Copy its
`.mlmodelc` directory to Documents. For the Metal launch command, add this
option before the bundle ID, use `--verbosity 4` and write to a separate WAV.

```sh
--environment-variables '{"MTMD_QWEN3TTS_COREML_MODEL":"code-predictor.mlmodelc"}'
```

Check the log for a successful Core ML code prediction and use the Core ML
template in Instruments to verify Neural Engine execution.
