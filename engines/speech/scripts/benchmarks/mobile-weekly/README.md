# Weekly speech benchmark on phones

The phone lane of the weekly speech benchmark. A phone is a remote target of the desktop tools in
`../desktop-weekly`: the same `families.json`, the same `run-family.sh` driver, the same `summary.json`, report and
dashboards. Only two things differ. The engines are cross-built for the phone, and each benchmark command runs on
the phone instead of on the machine that drives the run.

Two ways to reach a phone are supported:

| phone | how it is driven | entry point |
|---|---|---|
| attached to a machine with adb | that machine builds, runs and reports | `../desktop-weekly/weekly.sh` with `TARGET=android` |
| AWS Device Farm | a GitHub workflow builds a bundle and runs it on Device Farm; a lab machine starts it and keeps the results | `trigger.sh` and `speech-benchmark-mobile.yml` in `tetherto/qvac` |

Android is covered (CPU and OpenCL on the Adreno GPU). iOS is not: an iPhone cannot run a command-line binary, so
it needs a signed app that hosts the bench programs. See "What iOS still needs".

## How a cell runs on the phone

`run-family.sh` already times commands through GNU time. For a phone, `BENCH_TIME_COMMAND` points at
`android-exec.sh`, which stands in for it:

1. every argument that names an existing file or directory is pushed to the same path under
   `/data/local/tmp/speech-bench/host/` and rewritten to that path;
2. arguments under `$TMPDIR` are outputs: their directories are created on the phone and pulled back afterwards;
3. the command runs through `device-run.sh` on the phone, which reports the wall clock and the peak resident
   memory it measured there, so adb transfer time is not part of any number;
4. the exit code of the command is returned.

TTS intelligibility is scored on the driving machine with a host build of `whisper-cli`, from the audio pulled
back from the phone.

Between cells the tools wait until Android reports thermal status 0 (up to `DEVICE_COOL_WAIT_MINUTES`), sample the
phone's load, and remove the pushed model files so storage does not fill up.

## Which models run

Every family in `families.json` without a `platform` restriction is a candidate, the same list as on the desktop
machines. A family is skipped on a phone when its model files are larger than `DEVICE_MODEL_MEMORY_PERCENT`
(default 50) of the phone's memory; the log names each skipped family and both sizes. `devices.json` can also list
`skip_families` for a phone, which keeps files that can never fit from being downloaded at all.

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
(`/tmp/phone-bench-<serial>.lock`), not the host GPU.

## Device Farm

```
lab machine                      GitHub Actions                              Device Farm
trigger.sh  -- gh workflow run -->  plan    shards per phone
                                    bundle  cross-build, pack the bundle
                                    bench   one job per shard  -- schedule -->  test host: run-bundle.sh
                                                                               adb: cells on the phone
                                    collect merge shards       <-- artifacts --
trigger.sh  <-- gh run download --  results artifact
saves <phone>/runs/<date>, writes summary.json and report.md, mails when configured
```

- `plan-shards.sh` turns the requested phones and families into shards. A shard holds consecutive families whose
  `timeout_minutes` add up to at most `shard_minutes`, so one Device Farm run stays inside its time limit.
- `make-bundle.sh` cross-builds the selected families and packs a self-contained bench home: the benchmark
  binaries per backend, the speech tree with the tools, a static `whisper-cli` and `jq` for the test host.
- The workflow gives the shard's registry model files time-limited download URLs from the model bucket
  (`registry-urls.json` in the package). Hugging Face files are fetched by their pinned URL and checked against
  their pinned sha256 on the test host.
- `devicefarm/android-test-spec.yml` runs `run-bundle.sh` on the test host. It provisions the models, runs the
  shard and leaves `speech-bench-results.tar.gz` in the Device Farm artifacts. Cells that would start after the
  time budget are reported with status `budget` instead of being cut off by Device Farm.
- `collect-results.sh` merges the shard archives into one result tree per phone.
- `trigger.sh` starts the workflow, waits, downloads the result tree and writes the report on the machine that
  started it: `~/speech-bench-mobile/<phone>/runs/<date>/` has the same layout as a desktop run directory.

Device Farm needs an app for every run, so `build-stub-app.sh` builds a code-free one; the benchmark itself does
not use it.

### Where the workflow lives

`speech-benchmark-mobile.yml` is in `tetherto/qvac`, not here: the Device Farm project, the AWS role and the model
bucket belong to that repository's CI, which already runs the mobile tests on the same phones. The workflow checks
out this repository at `fabric_ref` and uses the scripts in this directory. Jobs that build and run this code hold
no secrets; the jobs that hold the AWS credentials only upload what was built.

The phones in `devices.json` are Device Farm model names from that fleet (`Samsung Galaxy S25`,
`Apple iPhone 17`). The workflow checks each name against the fleet before it builds anything and lists the valid
names when one does not match.

### On the lab machine that triggers it

```sh
mkdir -p ~/speech-bench-mobile
cp ../desktop-weekly/config.example.env ~/speech-bench-mobile/config.env   # mail and narrative settings only
chmod 600 ~/speech-bench-mobile/config.env
trigger.sh --quick --no-mail          # smoke run
trigger.sh                            # every phone, every family
trigger.sh --ref my-branch            # benchmark another fabric branch, tag or commit
```

`gh` must be signed in with permission to run workflows. For the weekly schedule add a cron line next to the
desktop one, at the same time:

```
0 11 * * 0 /bin/bash <checkout>/engines/speech/scripts/benchmarks/mobile-weekly/trigger.sh >> ~/speech-bench-mobile/cron.log 2>&1
```

Mail uses the same `MAIL_TO` and SMTP settings as the desktop report, one message per phone.

## What iOS still needs

- an iOS app that links the bench programs and runs one command per launch, writing the same wall clock and
  peak memory lines `device-run.sh` writes;
- a wrapper like `android-exec.sh` that pushes inputs into the app's container, launches the app and pulls the
  outputs (`pymobiledevice3` and Appium on the Device Farm macOS host);
- signing material for that app (distribution certificate, provisioning profile, team id) as repository secrets;
- an `iphone-17` entry in `devices.json` and an iOS test spec next to the Android one.

Everything above the wrapper (families, driver, bundle, shards, collection, report) is shared.

## Files

| file | role |
|---|---|
| `build-android.sh` | cross-builds ggml and the speech engines for arm64 Android, CPU or OpenCL |
| `build-opencl-android.sh` | OpenCL headers and link stub for the NDK build |
| `android-exec.sh`, `device-run.sh` | run one command on the phone and report its wall clock and peak memory |
| `devices.json` | the Device Farm phones: platform, model filter, families to leave out |
| `plan-shards.sh` | phones and families to a shard matrix |
| `make-bundle.sh`, `run-bundle.sh` | pack a prebuilt bench home, and run it on a host that has the phone on adb |
| `build-stub-app.sh` | the placeholder app Device Farm installs |
| `devicefarm/android-test-spec.yml` | the Device Farm test spec |
| `collect-results.sh` | shard archives to one result tree per phone |
| `trigger.sh` | start the workflow from a lab machine and save the results there |
| `test-mobile-weekly.sh`, `test-support/` | tests, with stand-ins for `adb` and `gh` |

## Tests

```sh
scripts/benchmarks/mobile-weekly/test-mobile-weekly.sh
scripts/benchmarks/desktop-weekly/test-desktop-weekly.sh
```
