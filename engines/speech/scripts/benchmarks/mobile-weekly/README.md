# Weekly speech benchmark on phones

The phone lane of the weekly speech benchmark. A phone is a remote target of the desktop tools in
`../desktop-weekly`: the same `families.json`, the same `run-family.sh` driver, the same `summary.json`, report and
dashboards. Only two things differ. The engines are cross-built for the phone, and each benchmark command runs on
the phone instead of on the machine that drives the run.

Two ways to reach a phone are supported:

| phone | how it is driven | entry point |
|---|---|---|
| Android phone attached with adb | that machine builds, runs and reports | `../desktop-weekly/weekly.sh` with `TARGET=android` |
| iPhone or iOS simulator on a Mac | that Mac builds, runs and reports | `../desktop-weekly/weekly.sh` with `TARGET=ios` |
| AWS Device Farm, Android and iOS | a GitHub workflow builds a bundle and runs it on Device Farm; a lab machine starts it and keeps the results | `trigger.sh` and `.github/workflows/speech-benchmark-mobile.yml` |

Android runs on CPU and on OpenCL (the Adreno GPU). iOS runs on CPU and Metal through a host app, because an
iPhone cannot run a command-line binary. See "What is verified" for what has run where.

## How a cell runs on the phone

`run-family.sh` already times commands through GNU time. For a phone, `BENCH_TIME_COMMAND` points at
`android-exec.sh`, which stands in for it:

1. every argument that names an existing file or directory is pushed to the same path under
   `/data/local/tmp/speech-bench/host/` and rewritten to that path;
2. arguments under `$TMPDIR` are outputs: their directories are created on the phone and pulled back afterwards;
3. the command runs through `device-run.sh` on the phone, which reports the wall clock and the peak resident
   memory it measured there, so adb transfer time is not part of any number;
4. the exit code of the command is returned.

On iOS `ios-exec.sh` does the same through `SpeechBenchHost.app`. `build-ios.sh` links every bench program as a
loadable bundle inside that app; the wrapper copies the inputs into the app's container, launches the app with one
program and its arguments, and reads back its output, exit code, wall clock and peak memory. The peak is the whole
app process, about 110 MB above a bare program.

TTS intelligibility is scored on the driving machine with a host build of `whisper-cli`, from the audio pulled
back from the phone.

Between cells the tools wait until the phone reports a nominal thermal state (up to `DEVICE_COOL_WAIT_MINUTES`),
sample the phone's load where the system exposes it (Android), and remove the pushed model files so storage does
not fill up.

## Which models run

Every family in `families.json` without a `platform` restriction is a candidate, the same list as on the desktop
machines. A family is skipped on a phone when its model files are larger than `DEVICE_MODEL_MEMORY_PERCENT`
(default 50) of the phone's memory; the log names each skipped family and both sizes. `devices.json` can also list
`skip_families` for a phone, which keeps files that can never fit from being downloaded at all. An entry of the
form `family:backend` leaves out one cell. On the Galaxy S25 the 160 s clips of the Parakeet and Nemotron families
and multilingual Chatterbox run on the CPU only: on OpenCL each asks for a single GPU buffer above the 1 GiB the
Adreno driver allows.

## A phone attached with adb

Add to the bench home's `config.env` (see `../desktop-weekly/config.example.env`):

```sh
TARGET=android
MACHINE_NAME=galaxy-s25
ANDROID_SERIAL=<adb serial>
ANDROID_NDK_ROOT=/path/to/ndk/29.0.14206865
ANDROID_OPENCL_DIR=/path/to/opencl-android
```

`build-opencl-android.sh --out /path/to/opencl-android` writes the OpenCL headers and the link stub once. Then
`weekly.sh --quick --no-mail` is the smoke run and `weekly.sh` the full one. The run locks the phone
(`/tmp/phone-bench-<serial>.lock`), not the host GPU, and takes that lock before it first contacts the phone: a
second run against the same phone waits instead of restarting the app the first one is measuring.

## An iPhone or a simulator on a Mac

```sh
TARGET=ios
MACHINE_NAME=iphone-17
IOS_PLATFORM=device                # or simulator
IOS_BENCH_DEVICE=<devicectl device id, or a simulator udid>
IOS_SIGN_IDENTITY=<signing identity>            # device only
IOS_PROVISIONING_PROFILE=/path/to/profile.mobileprovision
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
```

Backends are `cpu,metal`. The simulator runs the CPU backend; Metal needs a real phone. The device transport
(`xcrun devicectl`) and signing are written but have not run against a physical iPhone yet.

## Device Farm

```
lab machine                      GitHub Actions                              Device Farm
trigger.sh  -- gh workflow run -->  plan    shards per phone
                                    bundle  one per platform: build, pack the bundle
                                    bench   one job per shard  -- schedule -->  test host: run-bundle.sh
                                                                               cells on the phone
                                    collect merge shards       <-- artifacts --
trigger.sh  <-- gh run download --  results artifact
saves <phone>/runs/<date>, writes summary.json and report.md, mails when configured
```

- `plan-shards.sh` turns the requested phones and families into shards. A shard holds consecutive families whose
  minutes add up to at most `shard_minutes` (default 60), so one Device Farm run stays inside its time limit. A
  family counts the minutes measured on that phone (`family_minutes` in `devices.json`: both backends, cooling and
  file copies included), or its `timeout_minutes` when the phone has no measurement. A phone that has not been
  measured yet can name another one in `minutes_like` and is packed with that phone's minutes.
- `make-bundle.sh` cross-builds the selected families and packs a self-contained bench home: the benchmark
  binaries per backend, the speech tree with the tools, a static `whisper-cli` and `jq` for the test host. The
  Android bundle is built on Linux; the iOS one on macOS, with the app as an `.ipa` next to it.
- The workflow gives the shard's registry model files time-limited download URLs from the model bucket
  (`registry-urls.json` in the package). Hugging Face files are fetched by their pinned URL and checked against
  their pinned sha256 on the test host.
- `presign-models.sh` gives each of those registry files its URL; a file the bucket lacks gets a warning and only
  the families that need it fail. On the test host a download is retried only after a transient failure and never
  past the shard's time budget, so a refused URL costs one request, not the shard.
- `devicefarm/android-test-spec.yml` and `devicefarm/ios-test-spec.yml` run `run-bundle.sh` on the test host. It
  provisions the models, runs the shard and leaves `speech-bench-results.tar.gz` in the Device Farm artifacts.
  Cells that would start after the time budget are reported with status `budget` instead of being cut off by
  Device Farm.
- `collect-results.sh` merges the shard archives into one result tree per phone. It reads the plan, so a shard
  that returned no archive keeps its cells in the report with status `incomplete` and is listed under
  `missing_shards` in `run.json`; a phone none of whose shards returned still gets a report.
- `trigger.sh` starts the workflow, waits, downloads the result tree and writes the report on the machine that
  started it: `~/speech-bench-mobile/<phone>/runs/<date>/` has the same layout as a desktop run directory.

Device Farm needs an app for every run. On Android `build-stub-app.sh` builds a code-free one and the benchmark
does not use it: the test host runs the programs over adb.

### An iPhone on Device Farm

The app is the benchmark on iOS, so the workflow uploads `SpeechBenchHost` itself. Three things differ from a
cabled iPhone:

- One app holds the programs of every backend. Device Farm installs a single app per run, so
  `build-ios.sh --merge-backends "cpu metal"` packs each backend's programs as `<backend>-<program>` and
  `ios-exec.sh` asks for the set of the backend it is running (`IOS_BENCH_PROGRAM_SET`).
- The test host is a Mac without `devicectl` access to the phone. The `devicefarm` transport of `ios-exec.sh`
  copies files through the app's Documents folder with `pymobiledevice3` and starts the app through an Appium
  session, which `devicefarm/open-appium-session.sh` opens before the run. A model is pushed once and reused by
  the following runs until the tools release it.
- Device Farm signs the app again with its own profile. The workflow signs it ad hoc unless the signing secrets
  below are set.

### What the workflow needs

`speech-benchmark-mobile.yml` is in this repository and benchmarks the branch it is dispatched on. It needs these
repository secrets, which this repository does not have yet:

| secret | what it is |
|---|---|
| `AWS_OIDC_ROLE_ARN` | a role this repository may assume, allowed to use the Device Farm project and to read the model bucket. Its maximum session duration (`MaxSessionDuration`) must be at least 7200 seconds: a shard asks for a two-hour session, and IAM's default of one hour refuses it before anything is scheduled |
| `AWS_DEVICE_FARM_PROJECT_ARN_SPEECH_BENCH` | the Device Farm project the runs are scheduled in |
| `MODEL_S3_BUCKET` | the bucket of the model registry |
| `SPEECH_BENCH_IOS_CERTIFICATE_P12`, `SPEECH_BENCH_IOS_CERTIFICATE_PASSWORD`, `SPEECH_BENCH_IOS_PROVISIONING_PROFILE` | optional: a signing identity and profile for the iPhone app, base64 for the two files; the variable `SPEECH_BENCH_IOS_BUNDLE_ID` is the bundle id the profile covers |

A `workflow_dispatch` workflow can only be started once its file is on the default branch, `master`.
`speech-benchmark-mobile-lint.yml` runs actionlint on it in every pull request that changes it.

The phones in `devices.json` are Device Farm model names (`Samsung Galaxy S25`, `Apple iPhone 17`). A name the
fleet does not have fails when the run is scheduled.

### On the lab machine that triggers it

```sh
mkdir -p ~/speech-bench-mobile
cp ../desktop-weekly/config.example.env ~/speech-bench-mobile/config.env   # mail and narrative settings only
chmod 600 ~/speech-bench-mobile/config.env
trigger.sh --quick --no-mail          # smoke run
trigger.sh                            # every phone, every family
trigger.sh --ref my-branch            # benchmark another branch or tag
```

`gh` must be signed in with permission to run workflows. For the weekly schedule add a cron line next to the
desktop one, at the same time:

```
0 11 * * 0 /bin/bash <checkout>/engines/speech/scripts/benchmarks/mobile-weekly/trigger.sh >> ~/speech-bench-mobile/cron.log 2>&1
```

Mail uses the same `MAIL_TO` and SMTP settings as the desktop report, one message per phone.

## What is verified

- Android over adb: the full matrix on a Galaxy S25, CPU and OpenCL.
- The Android bundle: `run-bundle.sh` end to end against the same phone from a clean directory.
- iOS: the host app, the wrapper and `TARGET=ios` on the simulator, CPU only.
- No Device Farm run has happened yet, for either platform. The iPhone path on Device Farm (the merged app, the
  `devicefarm` transport, the session helper, the test spec) is covered by the tests here with stand-ins for
  `pymobiledevice3` and Appium only. Its first run is also the first run on a physical iPhone, of the Metal
  backend and of the app as Device Farm signs it.

## Files

| file | role |
|---|---|
| `build-android.sh` | cross-builds ggml and the speech engines for arm64 Android, CPU or OpenCL |
| `build-opencl-android.sh` | OpenCL headers and link stub for the NDK build |
| `android-exec.sh`, `device-run.sh` | run one command on the phone and report its wall clock and peak memory |
| `build-ios.sh`, `ios/` | builds the bench programs for iOS and the app that hosts them, and merges the backends into one app |
| `ios-exec.sh` | runs one command in that app on a simulator, a cabled iPhone or a Device Farm iPhone and reports the same measurements |
| `devices.json` | the Device Farm phones: platform, model filter, families and cells to leave out, measured minutes per family |
| `plan-shards.sh` | phones and families to a shard matrix |
| `make-bundle.sh`, `run-bundle.sh` | pack a prebuilt bench home, and run it on the host the phone is attached to |
| `presign-models.sh` | download URLs for a shard's registry model files |
| `write-config.sh` | writes a `config.env` with every value quoted for the shell |
| `build-stub-app.sh` | the placeholder app Device Farm installs on Android |
| `devicefarm/android-test-spec.yml`, `devicefarm/ios-test-spec.yml` | the Device Farm test specs |
| `devicefarm/open-appium-session.sh` | opens the Appium session the iPhone app is started through |
| `collect-results.sh` | shard archives to one result tree per phone |
| `trigger.sh` | start the workflow from a lab machine and save the results there |
| `test-mobile-weekly.sh`, `test-support/` | tests, with stand-ins for `adb`, `xcrun`, `gh`, `pymobiledevice3`, Appium, `aws` and a failing `curl` |

## Tests

```sh
scripts/benchmarks/mobile-weekly/test-mobile-weekly.sh
scripts/benchmarks/desktop-weekly/test-desktop-weekly.sh
```
