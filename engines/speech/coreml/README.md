# Shared Core ML runtime

`coreml` holds the Core ML code that the tts, parakeet and audiogen
engines share:

- the load scheduler and model manager (`src/scheduler.cpp`,
  `src/manager.cpp`), compiled into each engine library under the engine's
  own namespace by `qvac_coreml_add_to()` in `qvac_coreml.cmake`;
- the portable weight generator: the recipe parser and interpreter
  (`src/recipe.cpp`, `src/interp.cpp`), the MILBlob v2 writer
  (`src/milblob.cpp`), the GGUF tensor source (`src/gguf_source.cpp`), the
  source digest (`src/digest.cpp`) and the on-disk artifact cache
  (`src/cache.cpp`, `src/failed.cpp`). Given a template directory and a GGUF,
  it writes the `weight.bin` of an `.mlpackage` byte for byte the same on
  Linux and macOS;
- `qvac-coreml-tool`, the host CLI for that generator (below);
- on Apple, the on-device compile of a generated package
  (`src/apple/compile.mm`) and the templates embedded in each engine library
  (`src/templates.h`);
- `python/coreml_template.py`, which makes templates from an unchanged
  exporter and checks them against it, and `python/golden.py`, the
  generator tripwire;
- the generation glue engines use (`include/qvac_coreml/generation.h`,
  below);
- the host API each engine re-exports: capabilities, eligibility and cache
  prune as JSON (`include/qvac_coreml/host.h`, "Host API" below).

No library is installed: the headers under `include/` are build-interface
only.

## Process exit

The scheduler's threads are never joined and its manager is leaked on
purpose, but a Core ML compile or load cannot be cancelled, and `exit()`
destroys the frameworks' static state. Apple's compiler builds some of that
state lazily, during the first compile (a lookup table in
`ANECompiler`, another in MetalPerformanceShadersGraph's validator), so its
destructors are the first ones `exit()` runs. A process that ended while a
worker was still inside such a call could crash there (a SIGSEGV in
`ANECompiler` after the process had written its output), or spin on a freed
table.

**What the runtime does.** Each engine library (tts-cpp, qvac-parakeet,
audiogen-cpp: each has its own copy of the runtime) has one bounded exit wait:
it closes admission in that library, then waits for the job its worker is
running (a prepare, or a load and its warm-up, and any model the worker is
releasing) to return. The automatic default bound is 15 s on macOS and 2 s on
iOS. Each wait ends at the earlier of its own deadline and the library's one
exit deadline, which the first wait with a positive bound sets, so the exit
guard after an explicit shutdown gets only what is left. Several libraries in
one process each have their own. Once admission is closed, a job not yet
started never starts (also one a worker was selecting at that moment), and a
slot with no model and no running job fails with the reason
`the process is exiting: no new Core ML work starts` (logged once per library
on stderr): a fresh request, and a slot whose job was still queued. A strict
caller gets an error instead of waiting, also one already waiting. A ready
model stays usable, and a running job still publishes, except a generation,
which stops at its next blob or palettized group, partway through a group
of thousands of values, or before its compile (step 6 of
[Generating a stage's sidecar in an engine](#generating-a-stages-sidecar-in-an-engine)).

The wait runs from:

- **The exit guard**, a `thread_local` object of the main thread. When the
  main thread exits the process (`exit()`, or `return` from `main`, which
  first destroys `main`'s automatic objects), its `thread_local` destructors
  run before every static destructor and `atexit` handler, including those
  the frameworks register during a compile; `thread_local` objects of the
  main thread built after the guard are destroyed before it. The guard is
  armed automatically when the main thread makes a slot that can load or
  requests work, which pins the library image first; or explicitly, by the
  arming hook below.
- **The explicit shutdown hook**, which a host calls itself right before it
  exits.

When exit starts with neither (the engine was made and loaded off the main
thread and nothing armed the main thread, or `exit()` is called on another
thread), an `atexit` handler only closes admission, as before this wait
existed. It runs after the destructors registered since the manager was
created, and waiting there was measured to do harm: the job kept running on
the destroyed tables, crashing or spinning until the bound. A load still
running at that point can crash as it could before. The same holds past the
bound. After that handler has run nothing waits any more (the shutdown hook
only reports, and arming fails).

**Hooks for hosts.** Each engine re-exports them (`tts-cpp/coreml_exit.h`,
`parakeet/coreml_exit.h`, `audiogen-cpp/coreml_exit.h`; no-ops in builds
without Core ML):

- `coreml_arm_exit_guard()`: call on the main thread; on any other thread it
  returns false and does nothing. A JS host whose engines are made in a
  worker calls it on its JS thread when that thread is the process's main
  thread (Bare and Node on the desktop), for example where the addon instance
  is created. The qvac TTS and AudioGen addons make their engines in
  `activate()` on a worker; the ASR addon's activation initialises Parakeet
  synchronously on the calling JS thread, so whether it arms automatically
  depends on the host. Until an addon arms, a desktop process that exits while
  a load runs is not covered.
- `coreml_shutdown_for_exit(timeout_ms)`: closes admission and waits, from
  any thread. It is terminal, for every user of that library for the rest of
  the process. It pins the image even before the first request, so reloading
  an addon does not reopen admission. Slot status and prewarm results report
  queued work that cannot start as failed. Call it right before the process
  exits, while the host's main queue
  can still make progress, never on an addon unload in a process that goes on.
  It must also run before process finalization: from an `atexit` handler or a
  static destructor it is too late (the frameworks' lazily registered
  destructors may already have run; it then only reports). An acquisition
  during finalization does not wait for a running slot. The timeout is
  clamped to one hour; 0 or less only closes admission and fixes no deadline.
  It returns true when no job is running, false on timeout and always from
  inside a job.
- `coreml_set_automatic_exit_guard(false)`, per library: an automatically
  armed guard does not wait, whenever the call is made (a guard armed by the
  hook still does). On Apple platforms a main thread that ends with
  `pthread_exit()` while the process goes on (`dispatch_main()` does this)
  runs the guard's destructor too, and the runtime then closes admission for
  the rest of the process: later requests fail with the reason above. Hosts
  built that way turn automatic arming off and call the shutdown hook right
  before they exit. (glibc does not run the main thread's `thread_local`
  destructors at `pthread_exit()`, so there the guard does not run and
  nothing stops.)

**Cost.** Only a process that ends with a job in flight pays: it exits after
the rest of that job, at most the longest cold load (about 1 s for the
Supertonic vocoder, 6-11 s for Pocket, ACE-Step and the Parler DAC on an M2)
and never more than the bound; the compiled plan is then cached for the next
process. A job in its digest or generation phase notices the exit and stops
within milliseconds. On iOS an app is normally suspended or killed, with no
`exit()`; when it does exit, the automatic wait is 2 s at most (Mac Catalyst
gets the macOS default).

## Engine build options

`qvac_coreml_add_to(<engine-lib> NAMESPACE <ns> PREFIX <P> ENABLE <bool> [TEMPLATES <dirs>] [RETIRED_TEMPLATES <ids>])`
in `qvac_coreml.cmake` folds the runtime into an engine library when the
engine's Core ML option (`TTS_CPP_COREML`, `PARAKEET_COREML`,
`AUDIOGEN_COREML`) is on. With it come these cache options:

| Option | Default | Effect |
|---|---|---|
| `<P>_COREML_GENERATE` (`TTS_CPP_COREML_GENERATE`, `PARAKEET_COREML_GENERATE`, `AUDIOGEN_COREML_GENERATE`) | `ON` on macOS, `OFF` on iOS | Compiles the generator (recipe interpreter, MILBlob writer, `GgufSource`, cache, on-device compile) into the library and embeds the template directories passed as `TEMPLATES`. Needs the `ggml` target. With `OFF`, only the runtime half (background loads of prebuilt sidecars) is compiled and no template is embedded. |
| `QVAC_COREML_TEMPLATE_BUDGET_MB` | `32` | The most template bytes (uncompressed) one library may embed. Configure fails above it with `the embedded Core ML templates take N bytes, over QVAC_COREML_TEMPLATE_BUDGET_MB=…`. |
| `QVAC_COREML_DEV` | `OFF` | Compiles the template override (below) into a release build. Test builds (`<P>_BUILD_TESTS=ON`) always have it. |

**Embedding.** Each file of each template (`Manifest.json`, `model.mlmodel`,
`recipe.txt`, `template.json` and an optional `literals.bin`; never the
test-only `reference-gguf.json`) becomes one generated assembler stub that
places it uncompressed in `__TEXT,__const` with `.incbin`, so the bytes are
paged in only when a package is written. A generated table lists
`{template id, file, begin, end, sha256}`; CMake computes each `sha256`, so
`template_sha256` (part of every cache key) is known without reading the
files. Editing a template file reconfigures the build. A template directory
must be named after its `template.json` `id`. Linux builds embed nothing.

**Template override.** Where compiled in, the `template_dir` option
(`Options::template_dir`) or the `QVAC_COREML_TEMPLATE_DIR` environment
variable makes the generator read `<dir>/<template-id>/` instead of the
embedded copy. Elsewhere `template_dir` is ignored with a warning.

**On-device compile.** `apple::compile_package()` calls
`+[MLModel compileModelAtURL:completionHandler:]`. Core ML writes the bundle
to `<user temp>/<package name>.mlmodelc`, where the user temp directory
(`_CS_DARWIN_USER_TEMP_DIR`, which `$TMPDIR` need not name) is one directory
every process, library and cache directory shares. The pipeline gives each
attempt its own package name, `qvac-coreml-<key>-<pid>-<random>.mlpackage`, so
prepares of the same weights into different cache directories (each with its
own key lock) can compile at the same time without meeting there. A process
killed mid-compile leaves `<user temp>/qvac-coreml-<key>-<pid>-<random>.mlmodelc`
(Core ML may add `_<UUID>` to the name), which a routine prune of the cache
directory holding that key for the library removes after an hour, or with the
attempt's staging. The bundle is then renamed into staging, or copied when the
user temp directory is on another volume. `artifact.json` records the OS build
and the `coremlc` version read from the compiled `model.mil`. Generation needs
macOS 15. When Core ML rejects the package, the failure is recorded as a
compile failure: it is retried by the next process, and the same error code from
another process on the same OS build marks the artifact deterministic (not
retried until the OS build or the generator version changes). A missing
package or a failed move or copy is an I/O error: it is retried by the next
process and is never promoted, however often it repeats.

## Generating a stage's sidecar in an engine

`include/qvac_coreml/generation.h` is what an engine calls to give a stage
route `generate`:

1. `generation::probe(ids, gguf, resolved)` looks the templates up (embedded,
   or under the development override) and matches each against the GGUF:
   `general.architecture`, `match.metadata`, every recipe `source` (name,
   allowed type, shape) and `match.absent_tensors`, the optional weights the
   traced graph folded to a constant (a bias the exported model never had),
   none of which the GGUF may hold. It reads the GGUF's header only, never the cache. A
   `Candidate` carries the template, its match result, its `memory` section,
   its function names (`functions`, one slot each for a multi-function
   template such as Chatterbox's encoder and CFM) and `multifunction_ane`.
2. `plan()` gets `generation_built`, `template_available`,
   `template_matched`, `multifunction_ane` and the template's `validated_for`
   units in its `PlanInput`. With no adjacent prebuilt it returns `generate`
   when the build has the generator, the GGUF matches, a cache directory is
   set, `generate` is not `never`, the OS is macOS 15 or later (15.7 for a
   `multifunction_ane` template) and the resolved units are validated.
3. The slot's `SlotSpec` gets `prepare = generation::prepare_request(...)`
   (the template, the identity of the GGUF the engine loaded its weights
   from, the cache directory), `prepare_fn = generation::prepare` (the cache
   pipeline with the on-device compile) and `tmpl`. Its `artifact_path` stays
   empty: the prepare job supplies the published bundle. The identity comes
   from `generation::source_stat_fd`: the engine opens the GGUF once, reads
   its metadata, mapping and streamed weights through that one descriptor,
   and records fstat of it, so the identity is the loaded file whatever the
   path named during the load. The prepare job opens the path and fails with
   `source_changed` unless it is that file; an identity marked `changed`
   (no descriptor, or a request for another path than the load's) fails the
   same way, and the stage stays on ggml. `generation::loaded_source` (stats
   of the path before the first open and after the last read) is the weaker
   form for an engine that cannot read through one descriptor: a file
   swapped in and restored between its two samples passes unseen.
   A stat taken only when the slot is made would follow a replacement.
   Owners of one artifact share a loaded model, or a running load, only
   with equal `SlotSpec::geometry`, so each geometry is validated by its own
   `LoadFn`; a prediction failure retires the (artifact, function, units)
   for every owner, whatever its geometry: their ready models, queued loads
   and later acquisitions.
4. The stage's `LoadFn` calls `generation::begin_load` before loading and
   `generation::end_load` after: a generated bundle loads under the shared
   lease of its cache entry, and `used/<key>` is touched after a successful
   load. Both do nothing for a prebuilt bundle.
   - The preparation releases its lease when it returns, so a prune can
     delete the artifact before the load takes its own. `begin_load` then
     sets `LoadResult::artifact_gone`, and the scheduler sends the slot back
     to preparation, which regenerates the artifact (or adopts what another
     process published).
   - After a deterministic load failure (the engine rejected the model or
     its geometry), `end_load` moves the artifact to `quarantine/` under the
     key's exclusive lock and sets `artifact_gone`, so the slot regenerates
     it at the same key. A transient failure, or an artifact another holder
     has leased, keeps it.
   - The scheduler allows two such regenerations in a row per slot (a ready
     load resets the count); after that the slot is `failed`.
5. A cache directory on a volume where generation cannot run (not a local
   apfs or hfs volume) gives `PrepareResult::unsupported = "cache_fs"`: the
   slot reports `unsupported(cache_fs)`, terminal and with no error class,
   and the stage stays on ggml.
6. A generation nobody waits for any more (every slot of the job dropped or
   evicted, or the process exiting: `PrepareContext::abandoned()`) stops at
   its next blob or palettized group, partway through a group of thousands
   of values (every palettization worker asks), or after its last blob
   before the compile, with a transient `interrupted` failure. Its progress
   is discarded.
   It publishes nothing and leaves no failure record, so the next request
   generates at once; a slot that subscribed meanwhile gets the job queued
   again. A compile, load or warm-up that has started runs to its end.
6. Each unit acquires its slot once with `Demand::now` and one deadline: the
   time the unit would take on ggml on this host. With `wait = none` the
   slot waits only on a non-stale warm hint (`<cache>/qvac-coreml-v1/hints`),
   and only while 1.5 x the hinted warm load fits before the deadline. A wait
   that expires while the slot's own load runs past 1.5 x its warm time marks
   the hint stale for 24 hours; a stale hint is never waited on. The next load
   that started on the stale hint and finishes within 1.5 x the hinted warm
   time ends the cooldown and records its time as warm, since the plan is
   evidently cached again. An engine that reloads at every unit (ACE-Step's
   low-memory mode) would otherwise not wait for a day. A `stale_until`
   written while that load ran is kept.

Fit charges a generated stage with `generation::envelope_bytes(memory,
units)`: resident (runtime weights, twice the function I/O, state,
workspace) plus one transient (the larger of `generation_peak_bytes + 8 MiB +
compile_peak_bytes` and the unit class's `load_peak`), times the margin.
`resident_bytes`, `prepare_peak_bytes`, `load_peak_bytes` and
`transient_bytes` return those parts before the margin, so a memory
validation can hold each phase to its own constant.
`ane_compile_reserve_bytes` gives the memory admission reserve of a cold ANE
load. Tests replace the Core ML compile with
`generation::set_compile_override`.

### Measured memory constants

`extract` writes a template's `memory` section with the defaults above,
`margin` 1.25 and `coreml_bound: "conservative"`. A model's memory validation
replaces them with measured constants. It runs an overlapped schedule:
ggml work on the calling thread while the stage is generated, compiled,
loaded and warmed in the background, sampling the process footprint and
`ANECompilerService`'s size. `test-parler-dac-coreml --memory-schedule` is the
Parler DAC's and `test-supertonic-coreml-parity --memory-schedule` the
Supertonic vocoder's; both attribute each sample to a phase with
`test/memory_schedule.h`. Their constants follow this convention:

- Each constant is 1.25 times the largest value measured over every run on
  every host in `validated_for`, rounded up to 8 MiB:
  - `compile_peak_bytes`: the prepare (from the start of generation to the end
    of the compile, over the footprint just before generation), less
    `generation_peak_bytes` and 8 MiB;
  - `load_peak_bytes.<units>`: the load and warm-up, over the footprint just
    before the load;
  - the resident part (`runtime_weight_bytes` + 2 x I/O + `state_bytes` +
    `workspace_bytes`) must cover 1.25 times the steady state once ready,
    over the footprint just before the load. `runtime_weight_bytes` stays
    the weights' size. `workspace_bytes` is what that figure needs beyond
    the weights, I/O and state, as on a GPU placement that holds its own
    copy of the weights and working memory, or 0 when the charged weights
    already cover it, as on the Neural Engine, which keeps the weights
    outside the process;
  - `ane_compile_reserve_bytes`: below.
- A schedule run passes only when 1.25 times each phase it measured fits the
  constant that charges it, so a run that sets a new maximum fails until the
  constants are recomputed. The whole run is held to the envelope as
  measured, since the envelope adds phases that each carry the margin.
- Each constant carries its own 1.25, so the envelope adds none: `margin` 1.0
  and `coreml_bound: "measured"`. The runtime reads `margin`; `coreml_bound`
  and `measured` are records.
- `memory.measured` records the derivation: `margin` (the 1.25 each constant
  carries), `runs` (how many runs the maxima cover), `resident_bytes` (the
  resident part the template charges, the sum above: at least 1.25 times the
  largest measured steady state, not the raw measurement) and `basis` (what
  each constant covers and which host set its maximum).
- `validated_for` lists every measured host as `{units, os, chip}`. `plan()`
  matches the units only, so every chip is charged the largest placement's
  values.

`ane_compile_reserve_bytes` is not part of the envelope. It is runtime
admission: a cold Neural Engine load waits until that much memory is free.
`ANECompilerService` is a long-lived system process (it runs as root under
`aned`, so a test cannot restart it, and it does not exit when idle). A
schedule measures it in two ways:

- its **growth** during the load: its peak while loading, less its size just
  before the first load;
- its **absolute** size while loading. On a shared host it includes what
  other processes compiled, before the load or during it.

Both sum every instance of the service, so another process that compiles
for the Neural Engine during the load counts in both. A service that
already holds memory from earlier compiles reuses it, so on such a dirty
baseline the growth understates a cold compile on a clean host, where the
growth is the whole size. The reserve is therefore 1.25 times the largest
growth measured from a clean start (at most 32 MiB before the load,
`ANE_COMPILER_CLEAN_BYTES` in `test/memory_probe.h`) on every validated
host, when every host has such runs. Otherwise it is 1.25 times the largest
absolute size while loading on any validated host, a conservative basis
that compares across placements, and the schedule holds 1.25 times the
absolute size to it. Each run report prints both, the size before the load,
and labels that baseline clean, dirty or unknown (no sample before the
load, in which case the growth is the whole size while loading).

## Host API

An addon (or any host of an engine library) asks the library's Core ML
runtime three things without making an engine: what the build can generate,
whether a model would generate its sidecar, and to sweep a cache directory.
Each engine re-exports them from its own runtime copy:

| Library | Header | Namespace |
|---|---|---|
| libtts-cpp | `tts-cpp/coreml_cache.h` | `tts_cpp` |
| libparakeet | `parakeet/coreml_cache.h` | `parakeet` |
| libaudiogen-cpp | `audiogen-cpp/coreml_cache.h` | `tts_cpp::acestep` |

```cpp
std::string coreml_capabilities_json();
std::string coreml_eligibility_json(const std::string & cache_dir, const CoremlOptions & options,
                                    const std::string & family, const std::string & gguf_path = {});
std::string coreml_prune_cache_json(const std::string & cache_dir, const std::string & mode,
                                    std::optional<int64_t> grace_s = std::nullopt,
                                    const std::vector<std::string> & dead_paths = {});
```

`options` is the engine's own `CoremlOptions` (for audiogen, ACE-Step's
`EngineOptions::coreml`). Each call answers for the templates its own library
embeds, so a host that links several engines asks each one. Each returns one
JSON object with `"schema": 1`. In a build without Core ML (the engine's Core
ML option off, and every non-Apple build) the functions do nothing:
capabilities report `coreml_build` and `generation_build` false, eligibility
answers `unsupported` / `build`, and prune deletes nothing, without checking
the arguments. The runtime half lives in `include/qvac_coreml/host.h` and
`src/host.cpp`; its overloads that take a `Library` and `Facts` are for tests.

**Capabilities.**

```json
{"schema": 1, "coreml_build": true, "generation_build": true,
 "os": {"platform": "macos", "version": "15.7.3", "build": "24G419"},
 "templates": [{"id": "parler-dac", "family": "parler", "stage": "dac",
                "min_os": "15.0", "os_supported": true}],
 "retired_template_ids": [], "invalid_templates": []}
```

`generation_build` is the engine's `<P>_COREML_GENERATE`. `templates` lists
what the library embeds, sorted by id; `min_os` is the macOS floor `plan()`
applies to a template: 15.0, or 15.7 for a multifunction ANE template.
`os_supported` holds when this device is macOS at or above it, so it agrees
with eligibility.
`retired_template_ids` are the ids passed as `RETIRED_TEMPLATES` (below).
`invalid_templates` lists embedded templates that do not parse, each with
its error (a build defect): eligibility knows nothing of them, the other
templates stay usable, and prune still collects their artifacts.
`os` is null only in a build without Core ML.

**Eligibility.** Whether a model of `family` (a template's `family`) would
generate its sidecar, decided as the engine decides at construction: the
options resolved with the family's environment (`<P>_COREML_*`, then
`QVAC_COREML_CACHE_DIR`), the build, the OS, the template match against the
GGUF, the template's validated units, and this device's class where the
template has a device preference. A non-empty `cache_dir` replaces
`options.cache_dir`. A sidecar next to the GGUF is the host's to stage, so a
prebuilt never counts. When `plan()` answers `generate`, the cache
directory's volume (or its nearest existing ancestor) must be a local apfs or
hfs volume; otherwise the answer is `unsupported` / `cache_fs: <why>`. It reads
only the GGUF's header, creates nothing, and does not assess memory (fit does)
or free space.

```json
{"schema": 1, "generate": true, "state": "", "reason": "",
 "template_id": "parler-dac", "cache_dir": "/path/to/cache",
 "templates": [{"id": "parler-dac", "stage": "dac", "generate": true,
                "state": "", "reason": "", "compute_units": "all"}]}
```

`templates` has one entry per template of the family; `state` and `reason` are
the slot state and reason the engine would report: `disabled` (`use=off`,
`<P>_COREML_DISABLE`, `generate=never`), `unsupported` (`build`, `platform`,
`no_cache_dir`, `os`, `device`, `unvalidated_units`, `cache_fs: ...`),
`absent` (`no sidecar`) or `no_template` (with the match failure); both are
empty when the template would generate. Without `gguf_path`, a stage with a
single template counts as matched and a stage with several answers
`no_template` / `gguf_required`. A family whose stages match different GGUFs
(Pocket: the step the flow LM's, Mimi the codec's) is asked once per GGUF; the
other stage answers `no_template` with its match failure. The top level is the
first template that would generate, else the first that matched, else the
first; `template_id` is set only when it generates. A family the library does
not embed answers `absent` / `no sidecar`. It throws `std::invalid_argument`
for an empty family and for options the engine rejects (an unknown
`compute_units`).

| Engine | Family | Environment prefix |
|---|---|---|
| tts | `cosyvoice3` | `COSYVOICE` |
| tts, audiogen | any other | the family upper-cased, other characters as `_` (`PARLER`, `SUPERTONIC`, ...) |
| parakeet | `moss-transcribe` | `MOSS` |
| parakeet | any other | `PARAKEET` |

**Prune.** Sweeps `cache_dir` of this library's entries: artifacts whose
template id the library embeds or retired, their references (memos) and use
hints, and leftovers (staging, the compile output of keys this cache directory
holds, failure records, quarantine). Other libraries' entries in the same
directory, and other cache directories' compile output, are left alone.

| Mode | Deletes |
|---|---|
| `routine` | artifacts no live reference holds and unused for `grace_s` (default 30 days), dead references older than that, staging and compile output older than an hour, expired failure records, quarantined artifacts |
| `scoped` | artifacts every reference of which is dead and under `dead_paths` (the deleted models' files or directories), and the dead references under them |
| `all` | every artifact, reference, hint and leftover of this library |

An artifact a loaded model holds (its key lock) is skipped and listed in
`busy`. A cache directory that does not exist is not created.

```json
{"schema": 1, "generation_build": true, "mode": "routine",
 "deleted": ["parler-dac.0123456789abcdef0123456789abcdef"], "busy": [],
 "swept": {"memos": 1, "staging": 0, "tmp": 0, "failed": 0, "quarantine": 0, "hints": 0}}
```

It throws `std::invalid_argument` for an empty `cache_dir`, an unknown mode,
a negative `grace_s`, or `scoped` without a path.

**Retired templates.** When an engine stops embedding a template, list its id
as `qvac_coreml_add_to(... RETIRED_TEMPLATES <ids>)`, so prune still collects
the artifacts earlier versions generated from it. Configure fails for an id
the library still embeds or lists twice.

**Tests.** `test-coreml-cache` runs the three calls on the toy templates
(every prune mode, ownership, retired ids, the eligibility reasons with
matching and non-matching GGUFs); `test-coreml-host` runs them through the
embedded toy library with a retired id; each engine's
`test-<engine>-coreml-cache` checks its public functions, in builds with and
without Core ML (`qvac_coreml_add_host_test()`); `test-coreml-link` checks
that each engine's functions answer from its own runtime copy.

## Building the tests and the tool

The portable tests and `qvac-coreml-tool` build on Linux and macOS (not on
Windows) with CMake 3.20 or newer and a C++17 compiler. The tool and the
GGUF test cases also need ggml (`ggml-base` for GGUF parsing and
`ggml_get_type_traits()->to_float` dequantisation).

Standalone, against a ggml install (for example the `ggml-speech` vcpkg
port):

```sh
cmake -S coreml -B build-coreml -DCMAKE_PREFIX_PATH=/path/to/ggml-install
cmake --build build-coreml
ctest --test-dir build-coreml -L coreml-runtime
./build-coreml/qvac-coreml-tool dump model.gguf
```

Without ggml on `CMAKE_PREFIX_PATH` the standalone build still configures,
builds the scheduler, recipe, MILBlob and cache tests without their GGUF
cases, and prints
`qvac-coreml-tool and the GGUF cases of the generator tests: not built (no ggml target)`.

Inside an engine build the tests and the tool come with the engine's test
option: `TTS_CPP_BUILD_TESTS`, `PARAKEET_BUILD_TESTS` or
`AUDIOGEN_BUILD_TESTS` (or `SPEECH_BUILD_TESTS` in the umbrella build). There
ggml is required: configure fails with
`qvac_coreml_add_tests(REQUIRE_GGML): no ggml target` instead of silently
dropping the tool and the GGUF cases.

```sh
cmake -S tts -B build-tts -DTTS_CPP_BUILD_TESTS=ON
cmake --build build-tts --target qvac-coreml-tool test-coreml-recipe
ctest --test-dir build-tts -L coreml-runtime
```

`test-coreml-exit-load` (label `fixture`) checks process exit on the device
with a real model. Each run copies the model to a fresh path and the program
to a copy signed with a fresh identifier, so Core ML compiles it again into a
cache of that run's own, and starts a child process that exits at a different
point of that load. Every child must get its load in flight, exit 0 within
20 s (the exit wait's bound is 15 s) in the state ready, loading or warming,
and, where the wait applies, show that its in-flight load returned before any
destructor registered during the load had run. The wait is bounded, so a load
still in flight after the whole bound (a busy host) is let go: each child
reports how its exit wait ended, as the runtime saw it, and a run whose wait
ran out with the load still running is reported as having outlasted the exit
wait instead of failing, as long as it exited 0 with no signal and no hang.
A wait that drained with the load in flight fails, and more than one run in
ten (and more than one) outlasting the wait fails the sweep. A control child must first
load the model to ready, and at least half of the runs must exit with the load
in flight. Point it at a compiled model whose cold load takes about a second
or more and includes dilated convolutions, for example an exported Supertonic
vocoder sidecar:

```sh
cmake -S coreml -B build-coreml \
      -DQVAC_COREML_TEST_EXIT_MODEL=/path/to/supertonic2-vocoder.mlmodelc
cmake --build build-coreml --target test-coreml-exit-load
ctest --test-dir build-coreml -R test-coreml-exit-load --output-on-failure
```

Without that option the test is registered DISABLED; the macOS tts CI job
runs the binary directly on the vocoder it stages. Options for measurements:
`--engine-thread worker` (the engine is made off the main thread, as in the
addons), `--arm`, `--drain-ms D`, `--no-scribble`, `--exit-wait-ms 0` (no
wait: the behaviour before it existed), `--max-outlasted K` (runs that may
outlast the wait) and `--report-only`. `test-coreml-exit-load --self-test`
(the unit test `test-coreml-exit-load-self-test`, label `coreml-runtime`)
checks how runs are classified, with no model.

The tool and the generator are compiled with `-ffp-contract=off`, so no
floating-point expression is fused into an FMA and the output does not
depend on the host CPU (x86-64 or arm64).

## Making a template

Templates live in `engines/<engine>/coreml-templates/<template-id>/`. The
exporter (`engines/*/scripts/export-*-coreml.py`) is never modified; it stays
the numerical reference. `python/coreml_template.py` needs the coremltools
venv pinned by `parakeet/scripts/requirements-coreml.txt` (numpy,
gguf-py, coremltools), the exporter's own requirements and a built
`qvac-coreml-tool` (`--tool`, or `$QVAC_COREML_TOOL`). A relative exporter
path, on the command line or in `template.json`, is resolved against
`--root` (every command takes it; the default is the checkout that holds the
script).

1. Write the shape manifest of a real GGUF:
   `qvac-coreml-tool dump model.gguf -o <dir>/reference-gguf.json`.
2. Draft the recipe from the exporter run on twin A (seed 1, f32):

   ```sh
   python coreml/python/coreml_template.py --tool build/qvac-coreml-tool suggest \
       --manifest <dir>/reference-gguf.json --id <template-id> -o <dir>/recipe.txt \
       --exporter tts/scripts/parler/export-dac-coreml.py \
       --exporter-arg=--gguf --exporter-arg={gguf} --exporter-arg=--output --exporter-arg={out}
   ```

   Every `weight.bin` blob is matched against `f16(t(name))`, transposes,
   scalar multiples, negation, `zeros` and `ones`. A blob it cannot explain is
   written as `blob <offset> <dtype> <count> ???` under an `UNEXPLAINED`
   comment; a blob that several tensors explain gets an `AMBIGUOUS` comment.
   Suggested constants come from the twin's values: confirm them against the
   exporter.
3. Complete `recipe.txt` by hand (the recipe language: `include/qvac_coreml/recipe.h`
   and the vocabulary below).
4. Write `template.json` with the fields only the author knows (`family`,
   `stage`, `export_kind`, `match.metadata` (each key's required value, or
   `{"one_of": [...]}` when the converter writes several equivalent
   spellings), `match.absent_tensors` for the
   optional tensors the engine would use but the export folded away (a name the
   recipe reads is refused), `exporter` with `{gguf}` and
   `{out}` in its `args`, `default_compute_units`, `memory`), then extract:

   ```sh
   python coreml/python/coreml_template.py --tool build/qvac-coreml-tool extract --template-dir <dir>
   ```

   `extract` runs the exporter on twins A and B (seeds 1 and 2) and compares
   the two specs field by field. For every `meta "<key>" str` line already
   in `recipe.txt`, twins A and B carry different strings of that key (of its
   reference length), so a spec metadata string the exporter copies from it
   becomes a `str` patch site with a drafted `meta_s` line. A one-value tensor
   has no spread in its reference statistics, so twins A and B would agree on
   it; widen its range in `reference-gguf.json` when the spec inlines it (the
   Pocket Mimi template does this for its final convolution bias).
   `template.json` `exporter.gguf_name` (or `--exporter-gguf-name`) makes the
   exporter see every input GGUF under that file name, for exporters that
   record it in the spec. An inline fp16 or fp32 constant whose value
   differs between A and B (a weight the compiler folded into the program,
   such as a bias it negated) becomes a patch site: `model.mlmodel` holds a
   deterministic sentinel there, `template.json` `patches` records
   `{spec_offset, len, sentinel_hex}`, and `extract` adds a drafted `patch`
   line to `recipe.txt` for every site it can explain from twin A. Any other
   difference between the specs, or between the two `weight.bin` layouts,
   fails the extraction. Literals declared in `template.json` `literals`
   with an `exporter_blob` (a `weight.bin` blob offset) are copied from that
   blob into `literals.bin`, 64-byte aligned, after checking that A and B
   agree on it, so a literal never depends on the weights. `extract` then
   writes `model.mlmodel` (A's spec, deterministically serialised, sentinels
   in place), `Manifest.json` and the computed `template.json` fields
   (`functions`, `stateful`, `weight_bin_size`, `generation_peak_bytes`,
   `patches`, the literals' offsets, the exporter's sha256, the toolchain
   versions), and refreshes the header of `recipe.txt`. Every output is
   staged in a temporary copy of the template first, and the twin-A
   `generate` runs on that copy; the template directory is written only after
   every check has passed. A rejected extraction (a twin check, a recipe
   header or body, a recipe with no `end` line for drafted patch lines, the
   twin-A `generate`) therefore leaves the template's files untouched,
   including `reference-gguf.json` when `--manifest` names another file. A
   `model.mlmodel` that equals the
   new spec (the coremltools conversion date aside, sentinels in place) and a
   `Manifest.json` that differs only in its random item identifiers are kept
   byte for byte, so extracting an unchanged template again leaves its files,
   and so its `template_sha256`, as they were.
5. Check it against the exporter:

   ```sh
   python coreml/python/coreml_template.py --tool build/qvac-coreml-tool report --template-dir <dir>
   ```

   For twins A and B (f32) and Q (`--quant-types` overrides the template's
   `report_quant_types` or the `q8_0` default, and the
   exporter gets `qvac-coreml-tool f32` of it), `report` generates the
   package with the C++ generator (`qvac-coreml-tool generate`), compares its
   `weight.bin` blob by blob with the exporter's (`qvac-coreml-tool verify`)
   and its spec, patches applied, with the exporter's. `--all` checks every
   template under `engines/*/coreml-templates/`. Each twin's files (the twin,
   its f32 expansion, both packages) are deleted once it is checked, and
   twins A and B are compared by per-tensor digests, so a 0.6B encoder's
   report holds one f32 twin (2.4 GB) at a time.

   An exporter whose arguments include `--palettize-bits` runs with
   coremltools' k-means in parallel: every `OpPalettizerConfig` it makes
   defaults to `QVAC_COREML_KMEANS_WORKERS` worker processes (default: the
   host's cores, at most 8). coremltools clusters each channel group on its
   own, so the package is the same as in one process; only the run time
   changes (about half an hour of k-means for a 0.6B encoder in one
   process). `extract` and `real` run the exporter the same way.

   On a production GGUF the same comparison is the real-weights gate:

   ```sh
   python coreml/python/coreml_template.py --tool build/qvac-coreml-tool real \
       --gguf models/Nemotron-3-Diarization.q8_0.gguf --template-dir <dir> [--template-dir <dir> ...]
   ```
6. Add the template's golden line:
   `python3 coreml/python/golden.py update --tool build/qvac-coreml-tool`.

### Tensor names

A recipe names the tensors it reads in its `source` lines and `t()` calls.
By default these are the GGUF's own tensor names. A GGUF that stores its
tensors under generated names (Supertonic writes `supertonic/vocoder/t0012`
and lists the model's own name of each tensor in metadata) can keep the
recipe on the model's names instead: `template.json` `names` says how they
map, and the same table applies wherever the template meets a GGUF (the
engine's match and generation, `qvac-coreml-tool generate`, `digest` and
`verify`, and so the extraction gates):

```json
"names": {
  "map": ["supertonic.source_names", "supertonic.tensor_names"],
  "aliases": ["supertonic.source_aliases", "supertonic.source_alias_targets"],
  "fallbacks": [["vocoder:node:/decoder/embed/net/Conv#1", "vocoder:onnx::Conv_1440"]]
}
```

- `map` names two string-array metadata keys of equal length: the recipe
  name `from[i]` reads the GGUF tensor `to[i]` (a later duplicate wins).
- `aliases` (optional) names two more: `from[i]` reads what `to[i]` reads,
  unless `from[i]` already resolves. Both arrays absent: no aliases.
- `fallbacks` lists `[name, other]` pairs: `name` reads what `other` reads
  when nothing else resolves it (names an older converter did not write).

A name the table does not resolve is absent, so the template does not match
(`no_template`). The source digest hashes the recipe's names, so the same
weights stored in another order give the same artifact key. The table is
part of `template.json`, so changing it changes `template_sha256`.

### Device preference

`template.json` `prefer_ggml_on` lists device classes (for example `max`,
`ultra`) on which the engine prefers its ggml stage to a generated sidecar,
because the measured sidecar is slower there. The runtime passes the list on
(`generation::Candidate::prefer_ggml_on`); the engine decides the device
class and sets `PlanInput::device_excluded`, and `plan()` then reports
`unsupported(device)` for the generated route. Prebuilt sidecars are not
affected.

### Recipe vocabulary

This generator version knows `t f32 f64 f16 add mul div recip clip reshape
permute take concat`, `let` bindings, the palettization ops `lut_indices`
and `lut_values` (below the table), and:

| Op | Semantics |
|---|---|
| `slice(x, axis, begin, end[, step])` | half-open, `0 <= begin < end <= dim`, `step >= 1` |
| `tile(x, axis, count)` | concatenates whole copies along an axis (for example `[a,b,c,a,b,c]` for a three-element vector tiled twice) |
| `neg(x)` | IEEE negation (`neg(0)` is `-0`) |
| `zeros([d...])`, `ones([d...])` | f32 constants |
| `lit("id")` | a `template.json` `literals` entry `{id, dtype, shape, offset}`: bytes of `literals.bin` (fp16 or fp32, numpy order), as f32 |
| `sub(x, y)` | IEEE subtraction in the promoted dtype, numpy broadcasting (like `add`); `sub(x, x)` is `+0` |
| `sqrt(x)` | IEEE square root, correctly rounded in the operand's dtype (so still `exact`); a negative input gives NaN, which the output cast rejects |
| `meta_f("key")` | a numeric GGUF metadata value (`meta "key" u32\|i32\|f32\|f64\|bool`) as a weak scalar, like a numeric literal |
| `meta_s("key")` | a GGUF metadata string (`meta "key" str`); only the value of a `patch ... str` line or a `provided()` dependency |
| `provided("key", [deps...])` | an f32 array of the shape `template.json` `provided` declares for `key` (`{"key", "shape"}`), computed by the C++ function the engine registered under `key` (`recipe::register_provided`). `deps` lists what it reads, each `t("name")`, `meta_f("key")` or `meta_s("key")` of a declared `source` or `meta` line, so the source digest covers it; the function sees only those. A blob that uses it is `ulp` |
| `tile(x, axis, n)` | `n` copies of `x` one after the other along `axis` (`np.tile` on that axis); on a 1-D array, torch's `x.repeat(n)`: `[a,b,c]` → `[a,b,c,a,b,c]`, not NumPy's element-wise `repeat` |
| `exp(x)`, `sin(x)`, `cos(x)` | the function computed in f64 by libm, element-wise, rounded to `x`'s dtype |
| `matmul(a, b)` | the matrix product of a `[M, K]` and a `[K, N]` array, `[M, N]` in the promoted dtype; each output sums its `K` products in f64, `k` ascending, and is rounded once (a projection `x·Wᵀ` is `matmul(x, permute(w, [1, 0]))`) |
| `i32(x)` | only the whole expression of an `int32` blob: `x`'s values as little-endian int32; a value that is not an integer in range is a deterministic failure |
| `l2norm(x, [axes...])` | `sqrt` of the sum of squares over the distinct `axes`, which are kept with size 1 (so the result broadcasts against `x`); the squares are summed in f64 in row-major order over the reduced elements and the f64 root is rounded to `x`'s dtype |

A blob whose expression contains `exp`, `sin`, `cos`, `matmul`, `l2norm`, or `provided()` is compared in the `ulp`
class (at most 1 ulp, or within 2^-10 of the blob's largest magnitude): libm
and the exporter's own arithmetic (NumPy's `float32` `exp`, a pairwise `f32`
sum) may round differently in the last place. The two blobs of a palettized
weight are compared in the `lut` class (below). Every other blob must be
byte-equal.

**Palettized weights.** coremltools' `palettize_weights` (`mode="kmeans"`,
`granularity="per_grouped_channel"`, as the Parakeet exporters'
`--palettize-bits` / `--nbits` use it) replaces a weight with a
`constexpr_lut_to_dense` of two blobs: the indices (`uint<nbits>`, packed from
the least significant bit of each byte up) and the LUT (fp16). A recipe
writes them from a `let` of the weight's f32 values, shaped as the
exporter's const:

```
let w = reshape(t("encoder.blk.0.ff1.linear1.weight"), [4096,1024])
blob 9024 uint6 4194304 lut_indices(w, 6, 16, 0)
blob 3154816 fp16 16384 f16(lut_values(w, 6, 16, 0))
```

`lut_indices(x, nbits, group, axis)` and `lut_values(x, nbits, group, axis)`
round `x` to fp16, split the channels along `axis` into groups of `group`
(0: the whole axis) and cluster each group's values into at most 2^`nbits`
centroids; `lut_indices` is a `uint<nbits>` blob's whole expression and
`lut_values` the argument of an fp16 blob's `f16()`, with coremltools' LUT
shape (the groups on `axis`, then 2^`nbits`, then 1). Both blobs of one
weight name the same let with the same arguments, and the clustering runs
once for the pair. `nbits` is 1, 2, 3, 4, 6 or 8; `group` divides the axis.
Each group is clustered over its distinct fp16 values weighted by their
counts. A group coremltools clusters with `kmeans1d` (fp16, 10000 values or
more) gets the optimal 1-D k-means with the floating-point operations of the
`kmeans1d` package coremltools vendors (fused multiply-adds included, as
explicit `fma` calls), so the same indices and LUT bytes. coremltools
clusters a smaller group with scikit-learn's k-means++, which the generator
does not reproduce: there it runs the 1-D dynamic program on each cluster's
error with its centroid rounded to fp16, which gives the least
reconstruction error of any LUT of 2^`nbits` fp16 values (for a fixed LUT
the nearest entry is best, which makes the clusters contiguous; for a fixed
cluster the best entry is the fp16 value nearest its mean). The optimal
clustering with exact centroids is not enough there: rounding its centroids
can cost more than the exporter's clustering. The LUT holds the centroids in
ascending order, then zeros. The work runs on the calling thread and up to
three helpers (half the host's threads in all, at the calling thread's QoS
class on Apple platforms), with the same result for any count; an exception
in any of them ends the clustering with a transient error once every thread
has stopped, and a helper that cannot be started leaves its groups to the
others (the result is the same). Every worker asks the evaluation's stop
predicate before each group it takes and, inside a small group's search,
every 1024 ends of its scan, so the predicate must be thread-safe.

That search scores every start of every cluster: a group of n distinct
values costs up to O(k n^2) at k = 2^`nbits` clusters, where `kmeans1d`
costs O(k n), and no starting bound shortens the scan (where it stops
depends only on the best total it settles on). One group at 64 clusters on
an M2 takes:

| distinct values | small-group search | `kmeans1d` |
|---:|---:|---:|
| 144 | 0.9 to 1.6 ms | under 0.5 ms |
| 4096 | 0.8 to 3.1 s | 12 to 16 ms |
| 9984 | 4.6 to 16.7 s | 32 to 39 ms |

(one thread, best of one to three runs, from normal weights to a mix of
three magnitudes; `kmeans1d` takes 52 ms for 16384 distinct values and 98 ms
for 32768). The TDT 0.6B template's 1616 small groups (1584 of 144 values,
32 of 4096) add half a CPU-minute to two to its generation. A template whose
groups hold 4097 to 9999 values spends seconds on each, hours for a large
model: `parse()` records a warning for such a `lut_indices()` line, which
`qvac-coreml-tool` prints on stderr and `coreml_template.py extract`
repeats. Groups of 4096 values or fewer, or of 10000 or more (`kmeans1d`),
keep generation short.

A `lut` pair passes `verify` group by group: the group's indices and LUT are
byte-equal, or its reconstruction error (the sum of `(lut[index] - x)^2` over
the group, `x` the fp16 weight) is at most the reference's times 1 + 2^-10
(plus 2^-40). The generator meets the second rule by construction, so the
tolerance only covers floating-point sums. The second rule reads the source
weight, so `verify` needs `--gguf` when a pair differs. `report` and `real`
pass it.

`patch <spec_offset> fp16|fp32 <count> <expr>` lines write `count` values
into `model.mlmodel` at `spec_offset`, replacing the sentinel that
`template.json` `patches` records there. `patch <spec_offset> str <len>
meta_s("key")` writes a GGUF metadata string of exactly `len` bytes there (a
checkpoint hash the spec's metadata records); a value of another length is a
deterministic failure, and that GGUF stays on ggml. Patch lines come in spec
offset order and must not overlap; each lies on a declared patch site of
exactly its length, and every site has a line.

**provided() implementations.** An engine keeps them in
`engines/<engine>/coreml-provided/*.cpp`, written against `TensorSource`
under `QVAC_COREML_NS` (no ggml): `qvac_coreml_add_to(... PROVIDED <files>)`
compiles them into the engine's generator, and `qvac-coreml-tool` compiles
every engine's, so `generate`, `report`, `real` and the golden check cover
every template. Each file registers its keys when linked (the tool) and
exposes a registration function the engine calls before it probes a template
(a static library may drop an unreferenced object). A template whose recipe
uses a key with no registered implementation does not match (`no_template`).
An implementation is part of the generator: a change that alters its output
must bump `GENERATOR_VERSION`.

### Gates in CI

`.github/workflows/speech-coreml-templates-ci.yml` runs on changes to the exporters,
the templates, `coreml` and the venv pin, on the self-hosted
Apple-silicon lane: the `coreml_template.py` unit checks, `report` on the toy
templates (a harness self-check), `report --all` (the extraction and
cross-seed gates) and `golden.py check`.

The real-weights gate (`coreml_template.py real`) runs in the engine's Core
ML lane on a staged production GGUF: the Parakeet lane in `parakeet-ci.yml`
checks the Nemotron 3 Diarization templates on the official q8_0 GGUF
(pinned revision and sha256), then runs the parity test on diarizers the
engine generated from it, and does the same for the MOSS-Transcribe-Diarize
encoder template on the model registry's q8_0 GGUF (pinned key and sha256).

`coreml/test/golden.txt` holds, per template, the generator version,
`template_sha256` and the sha256 of the `weight.bin` generated from twin A.
`golden.py check` (also the `test-coreml-golden` ctest on Linux and macOS)
fails when the generated bytes change while the generator version and the
template stay the same: a generator change that alters output must bump
`GENERATOR_VERSION` (`include/qvac_coreml/recipe.h`). A version or template
change, a template without a line or a line without a template also fail
until `golden.py update` is run and `golden.txt` committed.
The ctest runs `check --skip-palettized`: a template with palettized weights
(minutes of k-means) must have its line, and its generator version and
`template_sha256` (`qvac-coreml-tool info --template <dir>`) must match it,
but it is not regenerated there; the templates CI job's full `check`
regenerates it.

### Toy templates

`test/toy-templates/` holds three test-only templates made by
`test/toy/export_toy.py` with coremltools' MIL builder: `toy-stateless`,
`toy-multi` (two functions sharing weights) and `toy-state` (an MLState
accumulator). They are routing and lifetime fixtures, never a gate on a
model. `test-coreml-toy` (label `coreml-toy`, macOS 15 or later) embeds them
in a test library through `qvac_coreml_add_to(... TEMPLATES ...)` and checks,
on the device: the embedded table against the source files; generate,
compile, load and predict for each toy, compared with the same arithmetic on
the GGUF's weights (CPU, and all compute units for the stateless toy);
`artifact.json`; the user metadata of an on-device-compiled bundle; the
memo hit on a second preparation; the compile output naming and the copy
fallback; the repair of an unusable artifact (moved to `quarantine/`,
regenerated, compiled again); and two preparations of the same weights into
two cache directories whose compiles run at the same time, each of which must
publish a bundle of its own that loads and predicts. It prints
`compile_peak_bytes` per toy.

```sh
ctest --test-dir build-coreml -L coreml-toy --output-on-failure
```

To rebuild the toys after changing `export_toy.py`:

```sh
python coreml/test/toy/export_toy.py --kind stateless --init seed.gguf
qvac-coreml-tool dump seed.gguf -o coreml/test/toy-templates/toy-stateless/reference-gguf.json
python coreml/python/coreml_template.py --tool qvac-coreml-tool extract \
    --template-dir coreml/test/toy-templates/toy-stateless
```

## qvac-coreml-tool

```
qvac-coreml-tool <command> [arguments]
```

Every command exits 0 on success and 2 on a usage error or a failure (the
message goes to stderr, prefixed `qvac-coreml-tool:`). `verify` exits 1 when a
blob does not match. JSON results go to stdout unless `-o` names a file.

A template directory, as `generate`, `digest` and `verify` take with
`--template`, holds `recipe.txt`, `template.json`, `model.mlmodel`,
`Manifest.json` and optionally `literals.bin`. Whenever one of these commands
reads a GGUF, it first checks that the GGUF matches the template (tensor
names, types and shapes as the recipe's `source` lines declare them) and fails
with `no_template: <reason>` when it does not.

### dump

```
qvac-coreml-tool dump <model.gguf> [-o <manifest.json>]
```

Writes a shape manifest: every metadata key with its GGUF type and value, and
every tensor's name, type, `n_dims`, `ne` and value statistics (min, max,
mean, std). `twin` reads it. `n_dims` is the count the file records: ggml's
GGUF API drops trailing dimensions of 1 (a `[1, 96, 7]` weight reads as 2-D),
while exporters read the rank through gguf-py, so `dump` reads it from the
file header and every GGUF the tool writes (`twin`, `f32`) records it too.

```sh
qvac-coreml-tool dump models/mimi.gguf -o mimi-manifest.json
```

### twin

```
qvac-coreml-tool twin --manifest <manifest.json> --seed <N> --types <type[,type...]> -o <out.gguf>
                      [--set key=value ...]
```

Writes a random GGUF with the same metadata and tensor geometry as the
manifest. Each tensor's values are drawn from a normal distribution with the
recorded mean and standard deviation, clamped to the recorded range. A tensor
whose recorded values are all equal (a scalar bias, a constant vector) is drawn
within ±25% of that value (±0.00025 around zero) instead, so every tensor
differs between seeds and `extract` can see any value the exporter folds into
the program. Tensors
that are not f32 in the original (quantised, f16, bf16) take the `--types`
entries in turn, quantised with ggml's own quantisers, when their row length is
a multiple of that type's block size; the rest stay f32. `--set` sets a string
metadata value (overriding the manifest's) and may be repeated. The same manifest,
seed and types give the same file on every host, so tests can use a twin in
place of a production model they cannot ship.

`--types` takes the types ggml can both write and read back, so a twin is
always a GGUF that the generator and `f32` can read:

| | `--types` values |
|---|---|
| float | `f32`, `f16`, `bf16` |
| legacy quants | `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0` |
| k-quants | `q2_k`, `q3_k`, `q4_k`, `q5_k`, `q6_k` |
| non-linear quants | `iq4_nl`, `iq4_xs` |
| ternary quants | `tq1_0`, `tq2_0` |

Any other type, for example `f64` or `q8_k` (ggml has no quantiser for them)
or `q8_1` (ggml cannot read it back), fails with
`--types: cannot write <type> (supported: ...)` and exit status 2. This
happens before the manifest is read, so no output file is created.

```sh
qvac-coreml-tool twin --manifest mimi-manifest.json --seed 7 --types q8_0,f16 -o mimi-twin.gguf
```

### f32

```
qvac-coreml-tool f32 <in.gguf> -o <out.gguf>
```

Writes a copy whose tensors are dequantised to f32 by ggml
(`ggml_get_type_traits(type)->to_float`). Tensors of a type ggml cannot
convert are copied unchanged. Use it to give a Python exporter the same
values the generator reads from a quantised GGUF.

```sh
qvac-coreml-tool f32 mimi-twin.gguf -o mimi-twin-f32.gguf
```

### generate

```
qvac-coreml-tool generate --template <dir> --gguf <model.gguf> -o <out.mlpackage> [--options <opts>]
```

Runs the recipe interpreter and the MILBlob writer and writes an
`.mlpackage` (no Core ML compile, so it works on Linux). Prints the template
id, `template_sha256`, `source_digest`, `artifact_key`, the SHA-256 and size
of the written `weight.bin`, the generator's peak memory
(`generation_peak_bytes`) and `generator_version`. `--options` only feeds
the printed `artifact_key` (default `out=fp16`).

```sh
qvac-coreml-tool generate --template templates/mimi-decoder --gguf models/mimi.gguf -o mimi.mlpackage
```

### digest

```
qvac-coreml-tool digest --template <dir> --gguf <model.gguf> [--options <opts>]
```

Prints the cache identities of a GGUF for a template without generating
anything: `template_sha256`, `source_digest` (with the number of tensors and
bytes it covers), `artifact_key`, `memo_id`, the GGUF's real path and the
options (default `out=fp16`). A runtime with the same inputs looks up the same
cache entry.

```sh
qvac-coreml-tool digest --template templates/mimi-decoder --gguf models/mimi.gguf
```

### verify

```
qvac-coreml-tool verify --template <dir> [--gguf <model.gguf>] [--ours <weight.bin>] --ref <weight.bin>
```

Compares a `weight.bin` with a reference one (usually the coremltools export
of the same weights), blob by blob. The left side is read from `--ours`, or
generated from `--gguf` in memory; with both, `--gguf` is the source the
`lut` class reads. For each blob it prints the offset, the comparison class
(`exact`; `ulp` for blobs whose recipe uses operations that may differ in the
last place; `lut` for a palettized weight's two blobs, with the pair's
differing groups and worst reconstruction-error ratio), the dtype, the
number of differing elements, the largest ULP distance and `ok` or `FAIL`;
layout errors (header, metadata, offsets, padding) are reported first. A
template with palettized weights adds a `lut:` summary line. The last line
is `PASS` or `FAIL`.

```sh
qvac-coreml-tool verify --template templates/mimi-decoder --gguf models/mimi.gguf \
    --ref export/mimi.mlpackage/Data/com.apple.CoreML/weights/weight.bin
```
