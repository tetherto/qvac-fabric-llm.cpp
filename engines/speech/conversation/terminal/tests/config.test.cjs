const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { WORKSPACE_ROOT, createDefaults, migrateConfiguration, normalizeConfiguration, buildArguments, quoteArgument, terminalCommand, readConfiguration, writeConfiguration } = require('../config.cjs');
const sharedDefaults = require('../../config/defaults.json');

test('desktop tools are forwarded only when explicitly requested', () => {
  assert(!buildArguments({}).includes('--desktop-tools'));
  assert(buildArguments({ additionalArguments: ['--desktop-tools'] }).includes('--desktop-tools'));
});

test('workspace replacement authorization is an explicit native argument', () => {
  const additionalArguments = ['--tool-workspace', 'workspace', '--tool-replace-document', 'report.txt'];
  assert.deepEqual(buildArguments({ additionalArguments }, { events: false }).slice(-4), additionalArguments);
});

test('custom models can forward a Jinja template file', () => {
  const args = buildArguments({ llmModel: 'custom.gguf', chatTemplateFile: 'custom template.jinja' });
  assert.equal(args[args.indexOf('--llm-model') + 1], 'custom.gguf');
  assert.equal(args[args.indexOf('--chat-template-file') + 1], 'custom template.jinja');
  assert(!buildArguments({}).includes('--chat-template-file'));
});

test('monorepo defaults resolve the sibling workspace and in-tree speech classifier', () => {
  assert.equal(WORKSPACE_ROOT, path.resolve(__dirname, '../../../../../..'));
  const defaults = createDefaults(WORKSPACE_ROOT);
  assert.equal(defaults.speechVadModel, path.resolve(__dirname,
    '../../../third_party/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin'));
  assert.equal(defaults.asrModel, path.join(WORKSPACE_ROOT,
    'speech-to-speech-exploration/models/transcribepsy-eu/transcribepsy-250m-eu.gguf'));
});

test('retired factory speech classifier paths migrate without altering custom assets', async t => {
  const workspace = await temporaryWorkspace(t, 'qvac-monorepo-migration-');
  const defaults = createDefaults(workspace);
  const choices = { ...defaults, tts: 'chatterbox', temperature: 0.456,
    referenceAudio: path.join(workspace, 'my-reference.wav'), llmProfile: 'custom',
    llmModel: path.join(workspace, 'my-model.gguf'), customLlmModel: path.join(workspace, 'my-model.gguf') };
  const fabric = 'qvac-fabric';
  const classifier = 'third_party/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin';
  for (const repository of ['qvac-ext-lib-whisper.cpp', fabric + '-speech.cpp', fabric + '-llm.cpp/engines/speech']) {
    const previous = { ...choices, speechVadModel: path.join(workspace, repository, classifier) };
    assert.deepEqual(migrateConfiguration(previous, defaults), choices);
    const filename = path.join(workspace, 'settings.json');
    await fs.writeFile(filename, JSON.stringify(previous));
    const loaded = await readConfiguration(filename, defaults);
    assert.equal(loaded.speechVadModel, defaults.speechVadModel);
    assert.equal(loaded.customLlmModel, choices.customLlmModel);
    assert.equal(loaded.referenceAudio, choices.referenceAudio);
    assert.equal(loaded.temperature, choices.temperature);
  }
  for (const asset of [
    'qvac-fabric-custom.cpp/engines/speech/' + classifier,
    'qvac-fabric-custom.cpp/' + classifier,
    fabric + '-speech.cpp/engines/speech/' + classifier,
    fabric + '-llm.cpp/' + classifier,
    fabric + '-speech.cpp/third_party/whisper.cpp/models/my-silero.bin'
  ]) {
    const custom = { ...choices, speechVadModel: path.join(workspace, asset) };
    assert.deepEqual(migrateConfiguration(custom, defaults), custom);
  }
  assert.equal(migrateConfiguration({ ...choices, speechVadModel: '' }, defaults).speechVadModel, '');
});

test('retired split-output settings do not prevent a normal session from starting', () => {
  const migrated = migrateConfiguration({...createDefaults(), speechActions:true,
    additionalArguments:['--speech-actions', '--temperature', '0.5']});
  assert.equal(migrated.speechActions, undefined);
  assert.deepEqual(migrated.additionalArguments, ['--temperature', '0.5']);
  assert(!buildArguments(normalizeConfiguration(migrated)).includes('--speech-actions'));
});

test('deleted top-level build paths migrate into exploration runtimes without changing model choices', async t => {
  const workspace = await temporaryWorkspace(t, 'qvac-relocated-runtime-');
  const suffix = process.platform === 'win32' ? '.exe' : '';
  const cpu = path.join(workspace, 'speech-to-speech-exploration', 'runtimes', 'conversation-cpu', `qvac-conversation-cli${suffix}`);
  const gpu = path.join(workspace, 'speech-to-speech-exploration', 'runtimes', 'conversation-vulkan', `qvac-conversation-cli-vulkan${suffix}`);
  for (const filename of [cpu, gpu]) {
    await fs.mkdir(path.dirname(filename), {recursive:true});
    await fs.writeFile(filename, 'relocated executable');
  }
  const defaults = createDefaults(workspace);
  assert.equal(defaults.executable, cpu);
  const choices = {...defaults, llmProfile:'qwen3-4b-instruct-2507', tts:'chatterbox', temperature:0.456,
    ttsBackend:'vulkan', ttsGpuLayers:1, referenceAudio:path.join(workspace, 'my-voice.wav')};
  const oldCpu = path.join(workspace, 'build-conversation', `qvac-conversation-cli-updated${suffix}`);
  const oldGpu = path.join(workspace, 'build-conversation-vulkan', `qvac-conversation-cli-vulkan-updated${suffix}`);
  assert.deepEqual(migrateConfiguration({...choices, executable:oldCpu}, defaults), {...choices, executable:cpu});
  assert.deepEqual(migrateConfiguration({...choices, executable:oldGpu}, defaults), {...choices, executable:gpu});
  const custom = path.join(workspace, 'custom-engine', `qvac-conversation-cli-vulkan${suffix}`);
  assert.equal(migrateConfiguration({...choices, executable:custom}, defaults).executable, custom);
});

const LEGACY_SYSTEM_PROMPT = "You are a helpful voice assistant. Give concise, natural spoken replies. Follow the user's instructions. Do not use Markdown.";
const PREVIOUS_FACTORY_SYSTEM_PROMPT = "Be warm, patient, and helpful. Treat the user as a conversation partner. Match the depth to the request: a quick check needs one or two natural sentences; a request for detail needs several explanatory paragraphs and a concrete example. For an explanation, progress through what it means, how it works, an example, and relevant limits. Each paragraph should add a new idea. Avoid repeating definitions, assurances, or sentences; finish when the requested points are covered. Acknowledge concerns kindly and correct misunderstandings without defensiveness. Use natural spoken prose without Markdown, speaker labels, or stage directions.";

function legacyConfiguration(changes = {}) {
  const config = { ...createDefaults(), systemPrompt: LEGACY_SYSTEM_PROMPT, maxTokens: 192, maxOutputChars: 2048, historyChars: 8192, context: 4096, ...changes };
  delete config.defaultsVersion;
  return config;
}

async function temporaryWorkspace(t, prefix) {
  const tempRoot = await fs.realpath(os.tmpdir());
  const directory = await fs.mkdtemp(path.join(tempRoot, prefix));
  t.after(async () => {
    const cleanupPath = await fs.realpath(directory);
    assert.equal(path.dirname(cleanupPath), tempRoot);
    assert.ok(path.basename(cleanupPath).startsWith(prefix));
    await fs.rm(cleanupPath, { recursive: true, force: true });
  });
  return directory;
}

async function settingsFile(t) {
  return path.join(await temporaryWorkspace(t, 'qvac-desktop-migration-'), 'settings.json');
}

test('reply language defaults to the selected speech language for existing settings', async t => {
  const filename = await settingsFile(t);
  const previous = { ...createDefaults(), ttsLanguage: 'pt' };
  delete previous.replyLanguage;
  await fs.writeFile(filename, JSON.stringify(previous));
  const restored = await readConfiguration(filename);
  assert.equal(restored.ttsLanguage, 'pt');
  assert.equal(restored.replyLanguage, 'speech');
  const args = buildArguments(restored);
  assert.equal(args[args.indexOf('--reply-language') + 1], 'speech');
  assert.equal(args[args.indexOf('--tts-language') + 1], 'pt');
});

test('reply language overrides persist independently of TTS language and preserve terminal parity', async t => {
  const filename = await settingsFile(t);
  for (const replyLanguage of ['auto', 'en', 'pt', 'pt-BR', 'nl']) {
    await writeConfiguration(filename, { ...createDefaults(), ttsLanguage: 'pt', replyLanguage });
    const restored = await readConfiguration(filename);
    assert.equal(restored.replyLanguage, replyLanguage);
    assert.equal(restored.ttsLanguage, 'pt');
    const args = buildArguments(restored);
    assert.equal(args[args.indexOf('--reply-language') + 1], replyLanguage);
    assert(terminalCommand(restored).includes('--reply-language'));
  }
  for (const replyLanguage of [null, 123, {}, '\0', '', 'Portuguese', 'pt_BR', 'pt-', 'pt-x', 'pt-BR<script>', 'pt-' + 'abcdefgh-'.repeat(5) + 'ab']) {
    assert.throws(() => normalizeConfiguration({ replyLanguage }));
  }
});

test('voice cloning models and assets persist with equivalent terminal arguments', async t => {
  const assets = { referenceAudio: 'D:/voices/reference voice.wav', referenceText: 'These are the exact reference words.',
    chatterboxS3gen: 'D:/models/s3gen.gguf', cosyvoiceModelDir: 'D:/models/cosyvoice',
    audio8CodecDecoder: 'D:/models/decoder.gguf', audio8CodecEncoder: 'D:/models/encoder.gguf' };
  const flags = { referenceAudio: '--reference-audio', referenceText: '--reference-text', chatterboxS3gen: '--chatterbox-s3gen',
    cosyvoiceModelDir: '--cosyvoice-model-dir', audio8CodecDecoder: '--audio8-codec-decoder', audio8CodecEncoder: '--audio8-codec-encoder' };
  const engines = { referenceAudio: ['chatterbox', 'cosyvoice', 'audio8'], referenceText: ['cosyvoice', 'audio8'],
    chatterboxS3gen: ['chatterbox'], cosyvoiceModelDir: ['cosyvoice'], audio8CodecDecoder: ['audio8'], audio8CodecEncoder: ['audio8'] };
  const filename = await settingsFile(t);
  for (const tts of ['chatterbox', 'cosyvoice', 'audio8']) {
    const selected = normalizeConfiguration({ tts, ...assets });
    await writeConfiguration(filename, selected);
    const restored = await readConfiguration(filename);
    assert.equal(restored.tts, tts);
    const args = buildArguments(restored);
    for (const [field, flag] of Object.entries(flags)) {
      assert.equal(restored[field], assets[field]);
      assert.equal(args.includes(flag), engines[field].includes(tts));
      if (args.includes(flag)) assert.equal(args[args.indexOf(flag) + 1], assets[field]);
      assert.equal(terminalCommand(restored).includes(flag), engines[field].includes(tts));
    }
  }
  for (const field of Object.keys(assets)) assert.throws(() => normalizeConfiguration({ [field]: 123 }));
});

test('Pocket launch receives only its model bundle and a prepared voice', () => {
  const selected = normalizeConfiguration({ tts: 'pocket', voice: 'D:/pocket/voice.gguf', voiceJson: 'D:/supertonic/voice.json',
    pocketMimi: 'D:/pocket/mimi.gguf', pocketFrontend: 'D:/pocket/frontend.json', referenceAudio: 'D:/clone.wav',
    referenceText: 'A retained clone transcript.', chatterboxS3gen: 'D:/chatterbox.gguf', audio8CodecDecoder: 'D:/audio8.gguf' });
  const args = buildArguments(selected);
  assert.equal(args[args.indexOf('--voice') + 1], selected.voice);
  assert.equal(args[args.indexOf('--pocket-mimi') + 1], selected.pocketMimi);
  assert.equal(args[args.indexOf('--pocket-frontend') + 1], selected.pocketFrontend);
  for (const flag of ['--voice-json', '--reference-audio', '--reference-text', '--chatterbox-s3gen', '--audio8-codec-decoder']) {
    assert(!args.includes(flag));
  }
  assert.equal(selected.referenceAudio, 'D:/clone.wav');
  assert.equal(selected.voiceJson, 'D:/supertonic/voice.json');
  const named = normalizeConfiguration({ ...selected, voice: 'M1' });
  assert.equal(named.voice, 'M1');
  assert(!buildArguments(named).includes('--voice'));
  const supertonic = buildArguments({ ...selected, tts: 'supertonic', voice: 'M1' });
  assert(supertonic.includes('--voice-json'));
  assert(!supertonic.includes('--pocket-mimi'));
  assert(!supertonic.includes('--pocket-frontend'));
  assert(!supertonic.includes('--tts-max-tokens'));
});

test('assistant interjections default off and preserve independent user interruption controls', () => {
  assert.equal(createDefaults().assistantInterruption, false);
  assert(!buildArguments(createDefaults()).includes('--assistant-interruption'));
  const enabled = normalizeConfiguration({ assistantInterruption: true, interruption: false });
  const args = buildArguments(enabled);
  assert.equal(enabled.assistantInterruption, true);
  assert.equal(enabled.interruption, false);
  assert(args.includes('--assistant-interruption'));
  assert(args.includes('--no-interruption'));
  assert(terminalCommand(enabled).includes('--assistant-interruption'));
  for (const value of ['true', 1, null]) assert.throws(() => normalizeConfiguration({ assistantInterruption: value }));
});

test('assistant interjection choices persist and older settings remain opted out', async t => {
  const filename = await settingsFile(t);
  const previous = { ...createDefaults(), voice: 'custom-voice' };
  delete previous.assistantInterruption;
  await fs.writeFile(filename, JSON.stringify(previous));
  const restored = await readConfiguration(filename);
  assert.equal(restored.assistantInterruption, false);
  assert.equal(restored.voice, 'custom-voice');
  await writeConfiguration(filename, { ...restored, assistantInterruption: true });
  assert.equal((await readConfiguration(filename)).assistantInterruption, true);
  await writeConfiguration(filename, { ...restored, assistantInterruption: false });
  assert.equal((await readConfiguration(filename)).assistantInterruption, false);
});

test('assistant interjections require enough room for a spoken contribution', () => {
  assert.throws(() => normalizeConfiguration({ assistantInterruption: true, maxOutputChars: 16 }), /at least 32/);
  assert.equal(normalizeConfiguration({ maxOutputChars: 16 }).assistantInterruption, false);
});

test('defaults select full EU and preserve tested turn boundaries', () => {
  const config = createDefaults('D:/workspace');
  assert.equal(config.asr, 'parakeet');
  assert.match(config.asrModel, /transcribepsy-250m-eu\.gguf$/);
  assert.equal(config.language, 'auto');
  assert.equal(config.silenceMs, 1500);
  assert.equal(config.maxUtteranceMs, 120000);
  assert.equal(config.tts, 'supertonic');
  for (const field of ['defaultsVersion', 'systemPrompt', 'maxTokens', 'maxOutputChars', 'historyChars', 'context', 'repeatPenalty', 'repeatLastN']) {
    assert.equal(config[field], sharedDefaults[field]);
  }
});

test('repetition controls preserve canonical defaults, tuned values, and terminal parity', () => {
  const defaults = createDefaults();
  assert.equal(defaults.repeatPenalty, sharedDefaults.repeatPenalty);
  assert.equal(defaults.repeatLastN, sharedDefaults.repeatLastN);
  const tuned = normalizeConfiguration({ repeatPenalty: 1.075, repeatLastN: 128 });
  const args = buildArguments(tuned);
  assert.equal(args[args.indexOf('--repeat-penalty') + 1], '1.075');
  assert.equal(args[args.indexOf('--repeat-last-n') + 1], '128');
  assert.match(terminalCommand(tuned), /--repeat-penalty/);
  assert.equal(normalizeConfiguration({ repeatPenalty: 1, repeatLastN: 0 }).repeatLastN, 0);
  for (const input of [{ repeatPenalty: 0.9 }, { repeatPenalty: 2.1 }, { repeatPenalty: NaN }, { repeatLastN: -1 }, { repeatLastN: 1.5 }, { repeatLastN: 4097 }]) {
    assert.throws(() => normalizeConfiguration(input));
  }
});

test('speech defaults preserve segments and terminal arguments support whole-segment synthesis', () => {
  const config = createDefaults();
  assert.equal(config.ttsStreamChunk, sharedDefaults.ttsStreamChunk);
  assert.equal(config.segmentChars, sharedDefaults.segmentChars);
  const args = buildArguments(config);
  assert.equal(args[args.indexOf('--tts-stream-chunk') + 1], '0');
  assert.equal(args[args.indexOf('--segment-chars') + 1], '640');
  assert.equal(normalizeConfiguration({ ttsStreamChunk: 75 }).ttsStreamChunk, 75);
  assert.throws(() => normalizeConfiguration({ ttsStreamChunk: -1 }));
});

test('speech padding defaults and explicit choices survive persistence and terminal recipes', async t => {
  const defaults = createDefaults();
  for (const field of ['ttsTrimSilence', 'ttsLeadingSilenceMs', 'ttsTrailingSilenceMs', 'ttsSilenceRms']) {
    assert.equal(defaults[field], sharedDefaults[field]);
  }
  assert.equal(defaults.ttsTrimSilence, true);
  assert(!buildArguments(defaults).includes('--no-tts-trim-silence'));
  const tuned = normalizeConfiguration({ ttsTrimSilence: false, ttsLeadingSilenceMs: 40, ttsTrailingSilenceMs: 160, ttsSilenceRms: 0.001 });
  const args = buildArguments(tuned);
  assert(args.includes('--no-tts-trim-silence'));
  assert.equal(args[args.indexOf('--tts-leading-silence-ms') + 1], '40');
  assert.equal(args[args.indexOf('--tts-trailing-silence-ms') + 1], '160');
  assert.equal(args[args.indexOf('--tts-silence-rms') + 1], '0.001');
  assert(terminalCommand(tuned).includes('--no-tts-trim-silence'));
  for (const invalid of [{ ttsTrimSilence: 'false' }, { ttsLeadingSilenceMs: -1 }, { ttsTrailingSilenceMs: 2001 }, { ttsSilenceRms: 0 }, { ttsSilenceRms: NaN }]) {
    assert.throws(() => normalizeConfiguration(invalid));
  }
  const filename = await settingsFile(t);
  const previous = { ...defaults };
  for (const field of ['ttsTrimSilence', 'ttsLeadingSilenceMs', 'ttsTrailingSilenceMs', 'ttsSilenceRms']) delete previous[field];
  await fs.writeFile(filename, JSON.stringify(previous));
  assert.equal((await readConfiguration(filename)).ttsTrimSilence, true);
  await writeConfiguration(filename, tuned);
  assert.equal((await readConfiguration(filename)).ttsTrimSilence, false);
  assert.equal((await readConfiguration(filename)).ttsTrailingSilenceMs, 160);
});

test('speech confirmation is enabled by factory configuration and remains configurable in terminal recipes', async t => {
  const defaults = createDefaults();
  assert.match(defaults.speechVadModel, /silero-v6\.2\.0-ggml\.bin$/);
  assert.equal(defaults.speechVadThreshold, 0.6);
  assert.equal(defaults.interruptionSpeechMs, 200);
  assert.equal(defaults.speechPrerollMs, 1500);
  const tuned = normalizeConfiguration({ speechVadModel: 'my silero.bin', speechVadThreshold: 0.72, interruptionSpeechMs: 300 });
  const args = buildArguments(tuned);
  assert.equal(args[args.indexOf('--speech-vad-model') + 1], 'my silero.bin');
  assert.equal(args[args.indexOf('--speech-vad-threshold') + 1], '0.72');
  assert.equal(args[args.indexOf('--interruption-speech-ms') + 1], '300');
  assert.equal(args[args.indexOf('--speech-preroll-ms') + 1], '1500');
  assert(!buildArguments({ speechVadModel: '' }).includes('--speech-vad-model'));
  for (const invalid of [{ speechVadThreshold: 1 }, { speechVadThreshold: NaN }, { interruptionSpeechMs: 0 }, { speechPrerollMs: 5001 }]) {
    assert.throws(() => normalizeConfiguration(invalid));
  }
  const filename = await settingsFile(t);
  const old = { ...defaults };
  for (const key of ['speechVadModel', 'speechVadThreshold', 'interruptionSpeechMs']) delete old[key];
  await fs.writeFile(filename, JSON.stringify(old));
  assert.equal((await readConfiguration(filename)).speechVadModel, defaults.speechVadModel);
  await writeConfiguration(filename, tuned);
  assert.equal((await readConfiguration(filename)).speechVadThreshold, 0.72);
});

test('previous speech defaults migrate while tuned values and current choices survive', async t => {
  const filename = await settingsFile(t);
  const previous = { ...createDefaults(), defaultsVersion: 2, ttsStreamChunk: 50, segmentChars: 240 };
  await fs.writeFile(filename, JSON.stringify(previous));
  const migrated = await readConfiguration(filename);
  assert.equal(migrated.ttsStreamChunk, 0);
  assert.equal(migrated.segmentChars, 640);
  assert.equal(migrated.systemPrompt, previous.systemPrompt);
  const tuned = { ...previous, ttsStreamChunk: 90, segmentChars: 360 };
  assert.equal(migrateConfiguration(tuned).ttsStreamChunk, 90);
  assert.equal(migrateConfiguration(tuned).segmentChars, 360);
  const current = { ...previous, defaultsVersion: sharedDefaults.defaultsVersion };
  assert.deepEqual(migrateConfiguration(current), current);
  assert.deepEqual(JSON.parse(await fs.readFile(filename, 'utf8')), previous);
});

test('factory executable selection prefers a staged update and preserves custom executable choices', async t => {
  const workspace = await temporaryWorkspace(t, 'qvac-desktop-executable-');
  const suffix = process.platform === 'win32' ? '.exe' : '';
  const directory = path.join(workspace, 'speech-to-speech-exploration', 'runtimes', 'conversation-cpu');
  const canonical = path.join(directory, `qvac-conversation-cli${suffix}`);
  const updated = path.join(directory, `qvac-conversation-cli-updated${suffix}`);
  await fs.mkdir(directory, { recursive: true });
  assert.equal(createDefaults(workspace).executable, canonical);
  await fs.writeFile(updated, 'test executable placeholder');
  const defaults = createDefaults(workspace);
  assert.equal(defaults.executable, updated);
  const stored = { ...defaults, executable: canonical };
  assert.equal(migrateConfiguration(stored, defaults).executable, updated);
  const custom = path.join(workspace, 'my-conversation.exe');
  assert.equal(migrateConfiguration({ ...stored, executable: custom }, defaults).executable, custom);
  const filename = path.join(workspace, 'settings.json');
  await fs.writeFile(filename, JSON.stringify(stored));
  assert.equal((await readConfiguration(filename, defaults)).executable, updated);
  await fs.unlink(updated);
  const fallback = createDefaults(workspace);
  assert.equal(fallback.executable, canonical);
  assert.equal(migrateConfiguration({ ...stored, executable: updated }, fallback).executable, canonical);
});

test('a new build can be staged alongside the currently running factory executable', async t => {
  const workspace = await temporaryWorkspace(t, 'qvac-desktop-staged-style-');
  const suffix = process.platform === 'win32' ? '.exe' : '';
  const directory = path.join(workspace, 'speech-to-speech-exploration', 'runtimes', 'conversation-cpu');
  await fs.mkdir(directory, { recursive: true });
  const previous = path.join(directory, `qvac-conversation-cli-updated${suffix}`);
  const replacement = path.join(directory, `qvac-conversation-cli-natural${suffix}`);
  await fs.writeFile(previous, 'previous factory executable');
  await fs.writeFile(replacement, 'replacement factory executable');
  const defaults = createDefaults(workspace);
  assert.equal(defaults.executable, replacement);
  assert.equal(migrateConfiguration({ ...defaults, executable: previous }, defaults).executable, replacement);
  const custom = path.join(workspace, `my-conversation${suffix}`);
  assert.equal(migrateConfiguration({ ...defaults, executable: custom }, defaults).executable, custom);
  await fs.unlink(replacement);
  assert.equal(createDefaults(workspace).executable, previous);
});

test('newest managed build replaces older saved factory paths while custom paths stay selected', async t => {
  const workspace = await temporaryWorkspace(t, 'qvac-desktop-newest-build-');
  const suffix = process.platform === 'win32' ? '.exe' : '';
  const directory = path.join(workspace, 'speech-to-speech-exploration', 'runtimes', 'conversation-cpu');
  await fs.mkdir(directory, { recursive: true });
  const filenames = ['qvac-conversation-cli', 'qvac-conversation-cli-updated', 'qvac-conversation-cli-natural']
    .map(name => path.join(directory, `${name}${suffix}`));
  const baseTime = Date.UTC(2025, 0, 1);
  const modificationStep = 1000;
  for (const [index, filename] of filenames.entries()) {
    await fs.writeFile(filename, 'factory build placeholder');
    const modified = new Date(baseTime + index * modificationStep);
    await fs.utimes(filename, modified, modified);
  }
  assert.equal(createDefaults(workspace).executable, filenames[2]);
  const updatedCanonicalTime = new Date(baseTime + filenames.length * modificationStep);
  await fs.utimes(filenames[0], updatedCanonicalTime, updatedCanonicalTime);
  const defaults = createDefaults(workspace);
  assert.equal(defaults.executable, filenames[0]);
  for (const executable of filenames) {
    assert.equal(migrateConfiguration({ ...defaults, executable }, defaults).executable, filenames[0]);
  }
  const external = path.join(workspace, 'custom-engine', path.basename(filenames[0]));
  assert.equal(migrateConfiguration({ ...defaults, executable: external }, defaults).executable, external);
  const settings = path.join(workspace, 'settings.json');
  const stored = { ...defaults, executable: filenames[2], temperature: 0.7 };
  await fs.writeFile(settings, JSON.stringify(stored));
  const loaded = await readConfiguration(settings, defaults);
  assert.equal(loaded.executable, filenames[0]);
  assert.equal(loaded.temperature, stored.temperature);
  assert.deepEqual(JSON.parse(await fs.readFile(settings, 'utf8')), stored);
});

test('saved Vulkan factory paths follow the newest GPU build without switching speech mode or custom executables', async t => {
  const workspace = await temporaryWorkspace(t, 'qvac-desktop-vulkan-refresh-');
  const defaults = createDefaults(workspace);
  const suffix = process.platform === 'win32' ? '.exe' : '';
  const directory = path.join(workspace, 'speech-to-speech-exploration', 'runtimes', 'conversation-vulkan');
  const primary = path.join(directory, `qvac-conversation-cli-vulkan${suffix}`);
  const updated = path.join(directory, `qvac-conversation-cli-vulkan-updated${suffix}`);
  await fs.mkdir(directory, { recursive: true });
  const stored = { ...defaults, executable: primary, ttsBackend: 'vulkan', ttsGpuLayers: 1, temperature: 0.456 };
  assert.deepEqual(migrateConfiguration(stored, defaults), stored);
  await fs.writeFile(updated, 'new Vulkan executable');
  const filename = path.join(workspace, 'settings.json');
  await fs.writeFile(filename, JSON.stringify(stored));
  const loaded = await readConfiguration(filename, defaults);
  assert.deepEqual(loaded, { ...normalizeConfiguration(stored, defaults), executable: updated });
  assert.deepEqual(JSON.parse(await fs.readFile(filename, 'utf8')), stored);
  const cpuOnVulkan = { ...stored, ttsBackend: 'cpu', ttsGpuLayers: 0 };
  assert.deepEqual(migrateConfiguration(cpuOnVulkan, defaults), { ...cpuOnVulkan, executable: updated });
  const custom = path.join(workspace, 'custom-engine', path.basename(primary));
  assert.deepEqual(migrateConfiguration({ ...stored, executable: custom }, defaults), { ...stored, executable: custom });
  assert.equal(migrateConfiguration({ ...defaults, ttsBackend: 'cpu', ttsGpuLayers: 0 }, defaults).executable, defaults.executable);
});

test('legacy factory assistant settings migrate to shared warm defaults without changing other choices', async t => {
  const filename = await settingsFile(t);
  const old = legacyConfiguration({ threads: 8, captureDevice: 1 });
  await fs.writeFile(filename, JSON.stringify(old));
  const migrated = await readConfiguration(filename);
  for (const field of ['defaultsVersion', 'systemPrompt', 'maxTokens', 'maxOutputChars', 'historyChars', 'context']) {
    assert.equal(migrated[field], sharedDefaults[field]);
  }
  assert.equal(migrated.threads, 8);
  assert.equal(migrated.captureDevice, 1);
  assert.deepEqual(JSON.parse(await fs.readFile(filename, 'utf8')), old, 'Reading settings must not overwrite the saved file');
  await writeConfiguration(filename, migrated);
  assert.deepEqual(await readConfiguration(filename), migrated);
  assert.deepEqual(migrateConfiguration(migrated), migrated);
});

test('migration preserves custom instructions and tuned response limits', async t => {
  const filename = await settingsFile(t);
  const custom = legacyConfiguration({ systemPrompt: 'Use a warm voice and keep my custom instructions.', maxTokens: 32, maxOutputChars: 1024, historyChars: 24000, context: 2048 });
  await fs.writeFile(filename, JSON.stringify(custom));
  const loaded = await readConfiguration(filename);
  for (const field of ['systemPrompt', 'maxTokens', 'maxOutputChars', 'historyChars', 'context']) assert.equal(loaded[field], custom[field]);
  assert.equal(loaded.defaultsVersion, sharedDefaults.defaultsVersion);

  const mixed = legacyConfiguration({ maxTokens: 32 });
  await fs.writeFile(filename, JSON.stringify(mixed));
  const warm = await readConfiguration(filename);
  assert.equal(warm.systemPrompt, sharedDefaults.systemPrompt);
  assert.equal(warm.maxTokens, 32);
  assert.equal(warm.maxOutputChars, 2048);
  assert.equal(warm.historyChars, 8192);
});

test('previous factory style migrates without replaying old audio or response migrations', async t => {
  const filename = await settingsFile(t);
  const previous = { ...createDefaults(), defaultsVersion: 3, systemPrompt: PREVIOUS_FACTORY_SYSTEM_PROMPT,
    maxTokens: 96, ttsStreamChunk: 50, segmentChars: 240, ttsLeadingSilenceMs: 25, threads: 8 };
  await fs.writeFile(filename, JSON.stringify(previous));
  const migrated = await readConfiguration(filename);
  assert.equal(migrated.defaultsVersion, sharedDefaults.defaultsVersion);
  assert.equal(migrated.systemPrompt, sharedDefaults.systemPrompt);
  for (const field of ['maxTokens', 'ttsStreamChunk', 'segmentChars', 'ttsLeadingSilenceMs', 'threads']) {
    assert.equal(migrated[field], previous[field]);
  }
  assert.deepEqual(JSON.parse(await fs.readFile(filename, 'utf8')), previous);
  await writeConfiguration(filename, migrated);
  assert.deepEqual(await readConfiguration(filename), migrated);
});

test('style updates preserve deliberate custom prompts including older stock wording', () => {
  for (const systemPrompt of ['Answer with a friendly short sentence.', LEGACY_SYSTEM_PROMPT]) {
    const custom = { ...createDefaults(), defaultsVersion: 3, systemPrompt, maxTokens: 96 };
    const migrated = migrateConfiguration(custom);
    assert.equal(migrated.systemPrompt, systemPrompt);
    assert.equal(migrated.maxTokens, 96);
  }
  const current = { ...createDefaults(), systemPrompt: PREVIOUS_FACTORY_SYSTEM_PROMPT };
  assert.deepEqual(migrateConfiguration(current), current);
});

test('a custom style or current-version explicit choices are not mistaken for factory settings', () => {
  const custom = legacyConfiguration({ systemPrompt: 'Reply in one sentence.' });
  const migrated = migrateConfiguration(custom);
  assert.equal(migrated.systemPrompt, custom.systemPrompt);
  assert.equal(migrated.maxTokens, 192);
  assert.equal(migrated.maxOutputChars, 2048);
  assert.equal(migrated.historyChars, 8192);
  const intentional = { ...legacyConfiguration(), defaultsVersion: sharedDefaults.defaultsVersion };
  assert.deepEqual(migrateConfiguration(intentional), intentional);
});

test('small valid legacy custom budgets remain editable rather than being reset', async t => {
  const filename = await settingsFile(t);
  const historyChars = Buffer.byteLength(LEGACY_SYSTEM_PROMPT) + 2048 + 2048;
  const old = legacyConfiguration({ historyChars, threads: 8 });
  await fs.writeFile(filename, JSON.stringify(old));
  const loaded = await readConfiguration(filename);
  assert.equal(loaded.historyChars, historyChars);
  assert.equal(loaded.threads, 8);
  assert.equal(loaded.systemPrompt, sharedDefaults.systemPrompt);
  assert.throws(() => normalizeConfiguration(loaded), /Increase History bytes/);
  assert.deepEqual(JSON.parse(await fs.readFile(filename, 'utf8')), old);
});

test('desktop validation preserves custom caps and delegates actual host-context preflight to native code', () => {
  const systemPrompt = 'My custom style.';
  const config = normalizeConfiguration({ systemPrompt, maxInputChars: 1, maxOutputChars: 1, historyChars: 512, maxTokens: 32 });
  assert.equal(config.historyChars, 512);
  const args = buildArguments(config);
  assert.equal(args[args.indexOf('--system-prompt') + 1], systemPrompt);
  assert.equal(args[args.indexOf('--max-tokens') + 1], '32');
  assert.equal(args[args.indexOf('--history-chars') + 1], '512');
});

test('configuration rejects malformed values and incompatible budgets', () => {
  for (const input of [null, [], {threads: NaN}, {threads: 1.5}, {asr: 'remote'}, {tts: 'remote'},
    {systemPrompt: '\0'}, {maxTokens:4096,context:4096},
    {historyChars:512}, {maxUtteranceMs:1000,silenceMs:1500}, {voiceControls:'yes'}]) {
    assert.throws(() => normalizeConfiguration(input));
  }
  const config = normalizeConfiguration({ threads: 8, unrelated: 'discard', tts:'parler',voiceControls:true });
  assert.equal(config.threads, 8);
  assert.equal(config.unrelated, undefined);
});

test('engine switches preserve saved controls while omitting incompatible launch flags', () => {
  const saved = { pace: 'fast', voiceControls: true, ttsSteps: 7, ttsMaxFrames: 600, ttsStreamChunk: 40 };
  for (const tts of ['chatterbox', 'cosyvoice', 'audio8']) {
    const selected = normalizeConfiguration({ ...saved, tts });
    assert.equal(selected.pace, 'fast');
    assert.equal(selected.voiceControls, true);
    assert.equal(selected.ttsSteps, 7);
    const args = buildArguments(selected);
    assert(!args.includes('--pace'));
    assert(!args.includes('--voice-controls'));
    assert.equal(args.includes('--tts-steps'), tts === 'chatterbox');
    assert.equal(args.includes('--tts-max-frames'), tts !== 'cosyvoice');
    assert.equal(args.includes('--tts-stream-chunk'), tts !== 'audio8');
    assert(!terminalCommand(selected).includes('--pace'));
  }
  assert(buildArguments({ ...saved, tts: 'supertonic' }).includes('--pace'));
  assert(buildArguments({ ...saved, tts: 'parler' }).includes('--voice-controls'));
});

test('interruption and adaptive microphone settings preserve terminal parity', () => {
  const defaults = createDefaults();
  assert.equal(defaults.interruption, true);
  assert.equal(defaults.adaptiveThreshold, true);
  assert(!buildArguments(defaults).includes('--no-interruption'));
  assert(!buildArguments(defaults).includes('--fixed-vad-threshold'));
  const fixed = normalizeConfiguration({ ...defaults, interruption: false, adaptiveThreshold: false });
  const args = buildArguments(fixed);
  assert(args.includes('--no-interruption'));
  assert(args.includes('--fixed-vad-threshold'));
  assert.match(terminalCommand(fixed), /--no-interruption/);
  assert.match(terminalCommand(fixed), /--fixed-vad-threshold/);
  assert.throws(() => normalizeConfiguration({ interruption: 'yes' }), /boolean/);
  assert.throws(() => normalizeConfiguration({ adaptiveThreshold: 1 }), /boolean/);
});

test('native arguments are arrays and protocol flags cannot be overridden', () => {
  const maliciousText = "Speak with '$() and `backticks` intact";
  const config = normalizeConfiguration({ systemPrompt: maliciousText, captureDevice: 2, playbackDevice: 1 });
  const args = buildArguments(config);
  assert.equal(args[args.indexOf('--system-prompt') + 1], maliciousText);
  assert.deepEqual(args.slice(-2), ['--events-json','--control-stdin']);
  assert.equal(args[args.indexOf('--capture-device') + 1], '2');
  for (const additionalArguments of [['--events-json'], ['--help'], ['--control-stdin'], ['--text'], ['--bad','value']]) {
    assert.throws(() => normalizeConfiguration({additionalArguments}));
  }
  assert.deepEqual(normalizeConfiguration({ additionalArguments: ['--input-wav','a b.wav','--no-playback'] }).additionalArguments,
    ['--input-wav','a b.wav','--no-playback']);
});

test('terminal recipe quotes literal values and omits protocol flags', () => {
  assert.equal(quoteArgument("a'b", 'win32'), "'a''b'");
  assert.equal(quoteArgument("a'b", 'linux'), "'a'\\''b'");
  const command = terminalCommand({systemPrompt: "Don't execute $(anything)."}, 'win32');
  assert.match(command, /^& '/);
  assert.ok(command.includes("'Don''t execute $(anything).'"));
  assert.ok(!command.includes('--events-json'));
  assert.ok(!command.includes('--control-stdin'));
});

test('settings persist sanitized data atomically and missing or broken JSON recovers', async t => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'qvac-desktop-settings-'));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  const filename = path.join(directory, 'settings.json');
  assert.equal((await readConfiguration(filename)).asr, 'parakeet');
  await writeConfiguration(filename, {threads:8,unknown:'discarded'});
  const persisted = await readConfiguration(filename);
  assert.equal(persisted.threads, 8);
  assert.equal(persisted.unknown, undefined);
  await fs.writeFile(filename, '{broken');
  assert.equal((await readConfiguration(filename)).threads, 4);
  await fs.writeFile(filename, JSON.stringify({ threads: 'invalid' }));
  assert.equal((await readConfiguration(filename)).threads, 4);
  await Promise.all([writeConfiguration(filename,{threads:6}),writeConfiguration(filename,{threads:8})]);
  assert.ok([6,8].includes((await readConfiguration(filename)).threads));
});
const { createModelProfiles } = require('../config.cjs');

test('Parler factory description migrates to a named speaker without replacing custom captions', () => {
  const defaults = createDefaults();
  assert.match(defaults.description, /^Jon\b/);
  const migrated = normalizeConfiguration({ tts: 'parler', description: 'A clear, natural voice in a quiet studio.' });
  assert.equal(migrated.description, defaults.description);
  const custom = "Laura speaks softly with a low pitch and clear audio.";
  assert.equal(normalizeConfiguration({ tts: 'parler', description: custom }).description, custom);
  const args = buildArguments({ tts: 'parler', ttsStreamChunk: 43, description: custom });
  assert.equal(args[args.indexOf('--tts-stream-chunk') + 1], '43');
  assert.equal(args[args.indexOf('--description') + 1], custom);
});

test('language model selection preserves custom weights and tuned sampling', async t => {
  const filename = await settingsFile(t);
  const custom = normalizeConfiguration({ llmModel: '/my/custom.gguf', temperature: 0.456, topP: 0.876, topK: 37,
    repeatPenalty: 1.075, replyLanguage: 'speech', ttsLanguage: 'pt', ttsBackend: 'vulkan', ttsGpuLayers: 1,
    executable: 'D:/custom/native-gpu.exe' });
  assert.equal(custom.llmProfile, 'custom');
  assert.equal(custom.customLlmModel, custom.llmModel);
  assert.equal(custom.llmName, 'Custom GGUF');
  for (const id of ['qwen3-4b-instruct-2507', 'qwen3.5-2b', 'qwen4-35b-a3b']) {
    const qwen = createModelProfiles().find(model => model.id === id);
    assert(qwen, `Missing language model profile: ${id}`);
    const selected = await writeConfiguration(filename, { ...custom, llmProfile: qwen.id, llmModel: qwen.path });
    const restored = await readConfiguration(filename);
    assert.deepEqual(restored, selected);
    assert.equal(restored.customLlmModel, custom.llmModel);
    for (const field of ['temperature', 'topP', 'topK', 'repeatPenalty', 'replyLanguage', 'ttsLanguage', 'ttsBackend', 'ttsGpuLayers', 'executable', 'asrModel', 'ttsModel']) assert.equal(restored[field], custom[field]);
    const args = buildArguments(restored);
    assert.equal(args[args.indexOf('--llm-name') + 1], qwen.name);
    assert.equal(args[args.indexOf('--llm-model') + 1], qwen.path);
    assert(terminalCommand(restored).includes(qwen.name));
  }
  assert.throws(() => normalizeConfiguration({ llmProfile: 'unknown' }), /Unsupported language model/);
});

test('a built-in profile alone supplies its catalog path and an explicit model path wins', () => {
  for (const id of ['qwen3-4b-instruct-2507', 'qwen3.5-2b']) {
    const profile = createModelProfiles().find(model => model.id === id);
    const args = buildArguments({ llmProfile: id });
    assert.equal(args[args.indexOf('--llm-model') + 1], profile.path);
    assert.equal(args[args.indexOf('--llm-name') + 1], profile.name);
  }
  const llmModel = path.join('models', 'explicit.gguf');
  const args = buildArguments({ llmProfile: 'qwen3-4b-instruct-2507', llmModel });
  assert.equal(args[args.indexOf('--llm-model') + 1], llmModel);
});

test('Qwen3.5 2B selection resolves its local weights without replacing existing model choices', async t => {
  const filename = await settingsFile(t);
  const models = createModelProfiles('D:/workspace');
  const model = models.find(profile => profile.id === 'qwen3.5-2b');
  assert.equal(model.name, 'Qwen3.5 2B');
  assert.deepEqual(model.sampling, { temperature: 1.0, topP: 1.0, topK: 20, repeatPenalty: 1.0 });
  assert.match(model.path, /speech-to-speech-exploration[\\/]models[\\/]qwen3\.5[\\/]Qwen3\.5-2B-Q4_K_M\.gguf$/);
  assert.equal(normalizeConfiguration({ llmModel: model.path, temperature: 0.456 }).llmName, model.name);
  assert.equal(createDefaults().llmProfile, 'botpsy-0.8b');
  for (const id of ['botpsy-0.8b', 'qwen3-4b-instruct-2507']) {
    const existing = models.find(profile => profile.id === id);
    const saved = { ...createDefaults(), llmProfile: existing.id, llmModel: existing.path, temperature: 0.456 };
    await fs.writeFile(filename, JSON.stringify(saved));
    const restored = await readConfiguration(filename);
    assert.equal(restored.llmProfile, existing.id);
    assert.equal(restored.llmModel, existing.path);
    assert.equal(restored.temperature, saved.temperature);
  }
});

test('saved settings without a profile infer the existing model without replacing tuned values', async t => {
  const filename = await settingsFile(t);
  const old = { ...createDefaults(), temperature: 0.65, llmModel: '/saved/anything.gguf' };
  delete old.llmProfile;
  await fs.writeFile(filename, JSON.stringify(old));
  const restored = await readConfiguration(filename);
  assert.equal(restored.llmModel, old.llmModel);
  assert.equal(restored.temperature, old.temperature);
  assert.equal(restored.llmProfile, 'custom');
});

test('the README custom-model settings select their supplied weights through argument generation', async () => {
  const readme = await fs.readFile(path.join(__dirname, '../README.md'), 'utf8');
  const example = JSON.parse(readme.match(/```json\s+([\s\S]*?)```/)[1]);
  const config = normalizeConfiguration(example);
  const args = buildArguments(config);
  assert.equal(config.llmModel, example.customLlmModel);
  assert.equal(config.customLlmModel, example.customLlmModel);
  assert.equal(args[args.indexOf('--llm-model') + 1], example.customLlmModel);
  const explicit = normalizeConfiguration({ ...example, llmModel: '/models/explicit.gguf' });
  assert.equal(explicit.llmModel, '/models/explicit.gguf');
  assert.equal(explicit.customLlmModel, explicit.llmModel);
});
test('private reasoning keeps a separate validated budget and remains off by default', () => {
  const defaults = createDefaults();
  assert.equal(defaults.reasoning, false);
  assert.equal(defaults.reasoningTokens, 64);
  const config = normalizeConfiguration({reasoning:true, reasoningTokens:128, maxTokens:256, context:1024});
  const args = buildArguments(config);
  assert(args.includes('--reasoning'));
  assert.equal(args[args.indexOf('--reasoning-tokens') + 1], '128');
  assert.equal(args[args.indexOf('--max-tokens') + 1], '256');
  assert.throws(() => normalizeConfiguration({reasoning:'yes'}));
  assert.throws(() => normalizeConfiguration({reasoningTokens:0}));
  assert.throws(() => normalizeConfiguration({reasoningTokens:513}));
  assert.throws(() => normalizeConfiguration({reasoning:true, reasoningTokens:256, maxTokens:256, context:512}), /context/i);
  assert(!buildArguments(defaults).includes('--reasoning'));
});

test('playback refinement and synthesis retries persist as native settings', async t => {
  assert.equal(createDefaults().playbackFeedback, 'segment');
  assert.equal(createDefaults().ttsRetries, 1);
  const config = normalizeConfiguration({playbackFeedback:'word', ttsRetries:3});
  const args = buildArguments(config);
  assert.equal(args[args.indexOf('--playback-feedback') + 1], 'word');
  assert.equal(args[args.indexOf('--tts-retries') + 1], '3');
  assert.throws(() => normalizeConfiguration({playbackFeedback:'estimated'}));
  assert.throws(() => normalizeConfiguration({ttsRetries:4}));
  const directory = await temporaryWorkspace(t, 'qvac-recovery-options-');
  const filename = path.join(directory, 'config.json');
  await writeConfiguration(filename, config);
  const restored = await readConfiguration(filename);
  assert.equal(restored.playbackFeedback, 'word');
  assert.equal(restored.ttsRetries, 3);
});
