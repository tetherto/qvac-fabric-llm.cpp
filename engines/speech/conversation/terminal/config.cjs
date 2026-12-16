const path = require('node:path');
const fs = require('node:fs/promises');
const fileSystem = require('node:fs');
const { randomUUID } = require('node:crypto');
const { isSupertonicVoiceName, DEFAULT_PARLER_DESCRIPTION } = require('./voice-options.cjs');
const sharedDefaults = require('../config/defaults.json');
const llmModels = require('../config/llm-models.json');
const { refreshVulkanTtsExecutable } = require('./tts-acceleration.cjs');
const { conversationRuntimeDirectory, legacyRuntimeDirectory, runtimeWorkspaceRoot } = require('./runtime-paths.cjs');

const WORKSPACE_ROOT = path.resolve(__dirname, '../../../../..');
const SPEECH_VAD_MODEL = 'third_party/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin';
const SPEECH_DIRECTORY = path.relative(WORKSPACE_ROOT, path.resolve(__dirname, '../..'));
const MAX_STRING_LENGTH = 16384;
const MAX_REPLY_LANGUAGE_LENGTH = 35;
const MAX_EXTRA_ARGUMENTS = 128;
const MIN_INTERJECTION_OUTPUT_CHARS = 32;
const RETIRED_SPEECH_ACTION_FLAG = '--speech-actions';
const REASONING_CONTEXT_RESERVE = 16;
const LEGACY_SYSTEM_PROMPT = "You are a helpful voice assistant. Give concise, natural spoken replies. Follow the user's instructions. Do not use Markdown.";
const PREVIOUS_FACTORY_SYSTEM_PROMPT = "Be warm, patient, and helpful. Treat the user as a conversation partner. Match the depth to the request: a quick check needs one or two natural sentences; a request for detail needs several explanatory paragraphs and a concrete example. For an explanation, progress through what it means, how it works, an example, and relevant limits. Each paragraph should add a new idea. Avoid repeating definitions, assurances, or sentences; finish when the requested points are covered. Acknowledge concerns kindly and correct misunderstandings without defensiveness. Use natural spoken prose without Markdown, speaker labels, or stage directions.";
const LEGACY_RESPONSE_DEFAULTS = Object.freeze({ maxTokens: 192, maxOutputChars: 2048, historyChars: 8192, context: 4096 });
const LEGACY_SPEECH_DEFAULTS = Object.freeze({ segmentChars: 240, ttsStreamChunk: 50 });
const HISTORY_BUDGET_ERROR = 'ERR_HISTORY_BUDGET';
const LEGACY_PARLER_DESCRIPTION = 'A clear, natural voice in a quiet studio.';
const EXECUTABLE_SUFFIX = process.platform === 'win32' ? '.exe' : '';
const NATIVE_EXECUTABLE = `qvac-conversation-cli${EXECUTABLE_SUFFIX}`;
const UPDATED_EXECUTABLE = `qvac-conversation-cli-updated${EXECUTABLE_SUFFIX}`;
const NATURAL_EXECUTABLE = `qvac-conversation-cli-natural${EXECUTABLE_SUFFIX}`;
const pendingWrites = new Map();

function selectFactoryExecutable(workspaceRoot) {
  const directory = conversationRuntimeDirectory(workspaceRoot, 'cpu');
  let newest;
  for (const name of [NATURAL_EXECUTABLE, UPDATED_EXECUTABLE, NATIVE_EXECUTABLE]) {
    const filename = path.join(directory, name);
    try {
      const info = fileSystem.statSync(filename);
      if (info.isFile() && (!newest || info.mtimeMs > newest.modified)) {
        newest = { filename, modified: info.mtimeMs };
      }
    } catch { /* A previous factory build remains usable while another is absent. */ }
  }
  return newest?.filename || path.join(directory, NATIVE_EXECUTABLE);
}

function createDefaults(workspaceRoot = WORKSPACE_ROOT) {
  const localPath = value => path.join(workspaceRoot, value);
  return {
    executable: selectFactoryExecutable(workspaceRoot),
    asr: 'parakeet',
    asrModel: localPath('speech-to-speech-exploration/models/transcribepsy-eu/transcribepsy-250m-eu.gguf'),
    llmProfile: 'botpsy-0.8b', customLlmModel: '',
    llmModel: localPath(llmModels[0].path),
    llmName: llmModels[0].name,
    tts: 'supertonic',
    ttsModel: localPath('qvac/packages/tts-ggml/models/supertonic3-q8_0.gguf'),
    language: 'auto', ttsLanguage: 'en', replyLanguage: 'speech', threads: 4,
    captureDevice: -1, playbackDevice: -1,
    silenceMs: 1500, maxUtteranceMs: 120000, minSpeechMs: 200,
    vadThreshold: 0.012, asrMinRms: 0.001, interruption: true, assistantInterruption: false, adaptiveThreshold: true,
    speechVadModel: path.join(workspaceRoot, SPEECH_DIRECTORY, SPEECH_VAD_MODEL),
    speechVadThreshold: 0.6, interruptionSpeechMs: 200, speechPrerollMs: 1500,
    defaultsVersion: sharedDefaults.defaultsVersion,
    systemPrompt: sharedDefaults.systemPrompt,
    voice: '', voiceJson: '', description: DEFAULT_PARLER_DESCRIPTION,
    pace: '', voiceControls: false, playbackFeedback: 'segment', ttsRetries: 1,
    asrBackend: 'auto', ttsBackend: 'auto',
    llmGpuLayers: 0, asrGpuLayers: 0, ttsGpuLayers: 0,
    context: sharedDefaults.context, maxTokens: sharedDefaults.maxTokens, batch: 256,
    reasoning: false, reasoningTokens: 64,
    temperature: 0.3, topP: 0.9, topK: 40, seed: 42,
    repeatPenalty: sharedDefaults.repeatPenalty, repeatLastN: sharedDefaults.repeatLastN,
    historyMessages: 12, historyChars: sharedDefaults.historyChars,
    maxInputChars: 2048, maxOutputChars: sharedDefaults.maxOutputChars, segmentChars: sharedDefaults.segmentChars,
    ttsSteps: 0, ttsMaxFrames: 1290, ttsMaxTokens: 256, ttsStreamChunk: sharedDefaults.ttsStreamChunk,
    ttsTrimSilence: sharedDefaults.ttsTrimSilence, ttsLeadingSilenceMs: sharedDefaults.ttsLeadingSilenceMs,
    ttsTrailingSilenceMs: sharedDefaults.ttsTrailingSilenceMs, ttsSilenceRms: sharedDefaults.ttsSilenceRms,
    pocketMimi: '', pocketFrontend: '', referenceAudio: '', referenceText: '',
    chatterboxS3gen: '', cosyvoiceModelDir: '', audio8CodecDecoder: '', audio8CodecEncoder: '', vadModel: '',
    backendsDir: '', chatTemplate: '', chatTemplateFile: '', additionalArguments: []
  };
}

const NUMBERS = {
  defaultsVersion: [1, Number.MAX_SAFE_INTEGER],
  threads: [1, 1024], captureDevice: [-1, 10000], playbackDevice: [-1, 10000],
  silenceMs: [100, 10000], maxUtteranceMs: [1000, 120000], minSpeechMs: [20, 5000],
  interruptionSpeechMs: [20, 5000],
  speechPrerollMs: [0, 5000],
  llmGpuLayers: [-1, 1000], asrGpuLayers: [0, 1000], ttsGpuLayers: [0, 1000],
  context: [256, 131072], maxTokens: [1, 4096], batch: [1, 4096], topK: [1, 1000],
  seed: [0, 2147483647], historyMessages: [3, 1000], historyChars: [512, 1000000],
  maxInputChars: [1, 100000], maxOutputChars: [1, 100000], segmentChars: [80, 4096],
  ttsSteps: [0, 1000], ttsMaxFrames: [1, 100000], ttsMaxTokens: [1, 4096], ttsStreamChunk: [0, 1000],
  ttsLeadingSilenceMs: [0, 2000], ttsTrailingSilenceMs: [0, 2000],
  repeatLastN: [0, 4096], reasoningTokens: [1, 512], ttsRetries: [0, 3]
};
const REALS = {
  temperature: [0, 2], topP: [0.00001, 1], vadThreshold: [0.00001, 0.99], asrMinRms: [0, 1], repeatPenalty: [1, 2], speechVadThreshold: [0.01, 0.99], ttsSilenceRms: [0.000001, 0.1]
};
const STRINGS = [
  'executable', 'asrModel', 'llmModel', 'llmProfile', 'customLlmModel', 'ttsModel', 'language', 'ttsLanguage', 'replyLanguage', 'systemPrompt',
  'voice', 'voiceJson', 'description', 'pace', 'asrBackend', 'ttsBackend', 'pocketMimi',
  'pocketFrontend', 'referenceAudio', 'referenceText', 'chatterboxS3gen', 'cosyvoiceModelDir',
  'audio8CodecDecoder', 'audio8CodecEncoder', 'vadModel', 'backendsDir', 'chatTemplate', 'chatTemplateFile', 'speechVadModel'
];
const FLAG_FIELDS = {
  asr: '--asr', asrModel: '--asr-model', llmModel: '--llm-model', tts: '--tts', ttsModel: '--tts-model',
  language: '--language', ttsLanguage: '--tts-language', replyLanguage: '--reply-language', threads: '--threads',
  silenceMs: '--silence-ms', maxUtteranceMs: '--max-utterance-ms', minSpeechMs: '--min-speech-ms',
  vadThreshold: '--vad-threshold', asrMinRms: '--asr-min-rms', systemPrompt: '--system-prompt',
  speechVadModel: '--speech-vad-model', speechVadThreshold: '--speech-vad-threshold', interruptionSpeechMs: '--interruption-speech-ms',
  speechPrerollMs: '--speech-preroll-ms',
  voice: '--voice', voiceJson: '--voice-json', description: '--description', pace: '--pace',
  asrBackend: '--asr-backend', ttsBackend: '--tts-backend', llmGpuLayers: '--llm-gpu-layers',
  asrGpuLayers: '--asr-gpu-layers', ttsGpuLayers: '--tts-gpu-layers', context: '--context',
  maxTokens: '--max-tokens', batch: '--batch', temperature: '--temperature', topP: '--top-p',
  reasoningTokens: '--reasoning-tokens', playbackFeedback: '--playback-feedback', ttsRetries: '--tts-retries',
  topK: '--top-k', seed: '--seed', historyMessages: '--history-messages', historyChars: '--history-chars',
  repeatPenalty: '--repeat-penalty', repeatLastN: '--repeat-last-n',
  maxInputChars: '--max-input-chars', maxOutputChars: '--max-output-chars', segmentChars: '--segment-chars',
  ttsSteps: '--tts-steps', ttsMaxFrames: '--tts-max-frames', ttsMaxTokens: '--tts-max-tokens',
  ttsStreamChunk: '--tts-stream-chunk', pocketMimi: '--pocket-mimi', pocketFrontend: '--pocket-frontend',
  ttsLeadingSilenceMs: '--tts-leading-silence-ms', ttsTrailingSilenceMs: '--tts-trailing-silence-ms', ttsSilenceRms: '--tts-silence-rms',
  referenceAudio: '--reference-audio', referenceText: '--reference-text', chatterboxS3gen: '--chatterbox-s3gen',
  cosyvoiceModelDir: '--cosyvoice-model-dir', audio8CodecDecoder: '--audio8-codec-decoder',
  audio8CodecEncoder: '--audio8-codec-encoder', vadModel: '--vad-model', backendsDir: '--backends-dir', chatTemplate: '--chat-template',
  chatTemplateFile: '--chat-template-file'
};
const TTS_FIELD_ENGINES = {
  voice: ['supertonic', 'pocket'], voiceJson: ['supertonic'],
  pocketMimi: ['pocket'], pocketFrontend: ['pocket'], ttsMaxTokens: ['pocket'],
  referenceAudio: ['chatterbox', 'cosyvoice', 'audio8'], referenceText: ['cosyvoice', 'audio8'],
  chatterboxS3gen: ['chatterbox'], cosyvoiceModelDir: ['cosyvoice'],
  audio8CodecDecoder: ['audio8'], audio8CodecEncoder: ['audio8'],
  pace: ['supertonic'], description: ['parler'],
  ttsSteps: ['supertonic', 'pocket', 'chatterbox'],
  ttsMaxFrames: ['parler', 'chatterbox', 'audio8'],
  ttsStreamChunk: ['supertonic', 'parler', 'chatterbox', 'cosyvoice']
};
const EXTRA_VALUE_FLAGS = new Set([...Object.values(FLAG_FIELDS), '--capture-device', '--playback-device', '--input-wav', '--text', '--output-wav', '--turns', '--tool-workspace', '--tool-replace-document']);
const EXTRA_BOOLEAN_FLAGS = new Set(['--verbose', '--no-playback', '--no-play', '--voice-controls', '--no-interruption', '--assistant-interruption', '--fixed-vad-threshold', '--no-tts-trim-silence', '--reasoning', '--desktop-tools']);

function validateNumber(value, field, bounds, integral) {
  if (typeof value !== 'number' || !Number.isFinite(value) || (integral && !Number.isInteger(value)) || value < bounds[0] || value > bounds[1]) {
    throw new Error(`${field} must be ${integral ? 'an integer' : 'a number'} between ${bounds[0]} and ${bounds[1]}.`);
  }
  return value;
}

function validateExtraArguments(value) {
  if (!Array.isArray(value) || value.length > MAX_EXTRA_ARGUMENTS || value.some(item => typeof item !== 'string' || item.length > MAX_STRING_LENGTH || item.includes('\0'))) {
    throw new Error('Additional arguments must be a bounded array of strings.');
  }
  for (let index = 0; index < value.length; index += 1) {
    if (EXTRA_BOOLEAN_FLAGS.has(value[index])) continue;
    if (!EXTRA_VALUE_FLAGS.has(value[index]) || index + 1 >= value.length) throw new Error(`Unsupported or incomplete argument: ${value[index]}`);
    index += 1;
  }
  return [...value];
}

function createModelProfiles(workspaceRoot = WORKSPACE_ROOT) {
  return llmModels.map(model => ({ ...model, path: model.path ? path.join(workspaceRoot, model.path) : '' }));
}

function normalizeLlmSelection(result, input, defaults) {
  const profile = llmModels.find(model => model.id === input.llmProfile);
  if (input.llmProfile !== undefined && !profile) {
    throw new Error('Unsupported language model profile.');
  }
  if (input.llmModel === undefined) {
    if (profile?.path) {
      const workspaceRoot = runtimeWorkspaceRoot(path.dirname(defaults.executable));
      result.llmModel = path.join(workspaceRoot, profile.path);
    } else if (profile?.id === 'custom' && input.customLlmModel !== undefined) {
      result.llmModel = input.customLlmModel;
    }
  }
  const selected = llmModels.find(model => model.path && path.basename(model.path).toLowerCase() === path.basename(result.llmModel).toLowerCase());
  result.llmProfile = input.llmProfile === 'custom' ? 'custom' : selected?.id || 'custom';
  result.llmName = llmModels.find(model => model.id === result.llmProfile).name;
  if (result.llmProfile === 'custom') result.customLlmModel = result.llmModel;
}

function normalizeConfiguration(input = {}, defaults = createDefaults(), { checkHistoryBudget = true } = {}) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Configuration must be an object.');
  const result = { ...defaults, additionalArguments: [...defaults.additionalArguments] };
  for (const field of STRINGS) {
    if (input[field] === undefined) continue;
    if (typeof input[field] !== 'string' || input[field].length > MAX_STRING_LENGTH || input[field].includes('\0')) throw new Error(`${field} must be a valid string.`);
    result[field] = input[field];
  }
  for (const [field, bounds] of Object.entries(NUMBERS)) {
    if (input[field] !== undefined) result[field] = validateNumber(input[field], field, bounds, true);
  }
  for (const [field, bounds] of Object.entries(REALS)) {
    if (input[field] !== undefined) result[field] = validateNumber(input[field], field, bounds, false);
  }
  for (const [field, options] of Object.entries({ asr: ['parakeet', 'whisper'], tts: ['supertonic', 'pocket', 'parler', 'chatterbox', 'cosyvoice', 'audio8'], playbackFeedback: ['segment', 'word'] })) {
    if (input[field] !== undefined) {
      if (!options.includes(input[field])) throw new Error(`Unsupported ${field} engine.`);
      result[field] = input[field];
    }
  }
  if (input.voiceControls !== undefined) {
    if (typeof input.voiceControls !== 'boolean') throw new Error('voiceControls must be a boolean.');
    result.voiceControls = input.voiceControls;
  }
  for (const field of ['interruption', 'assistantInterruption', 'adaptiveThreshold', 'ttsTrimSilence', 'reasoning']) {
    if (input[field] === undefined) continue;
    if (typeof input[field] !== 'boolean') throw new Error(`${field} must be a boolean.`);
    result[field] = input[field];
  }
  if (input.additionalArguments !== undefined) result.additionalArguments = validateExtraArguments(input.additionalArguments);
  if (result.replyLanguage.length > MAX_REPLY_LANGUAGE_LENGTH || !/^(speech|auto|[a-z]{2,3}(?:-[a-z0-9]{2,8})*)$/i.test(result.replyLanguage)) {
    throw new Error('Reply language must be speech, auto, or a language tag such as pt or pt-BR.');
  }
  normalizeLlmSelection(result, input, defaults);
  if (result.description === LEGACY_PARLER_DESCRIPTION) result.description = DEFAULT_PARLER_DESCRIPTION;
  if (result.maxTokens >= result.context) throw new Error('Reply token limit must be smaller than the model context.');
  if (result.reasoning && result.maxTokens + result.reasoningTokens + REASONING_CONTEXT_RESERVE >= result.context) {
    throw new Error('Model context must fit the private reasoning budget, reply budget, and reasoning delimiters.');
  }
  if (result.maxUtteranceMs < result.silenceMs + result.minSpeechMs) throw new Error('The utterance limit must exceed the speech and silence thresholds.');
  if (checkHistoryBudget && Buffer.byteLength(result.systemPrompt) + result.maxInputChars + result.maxOutputChars > result.historyChars) {
    const error = new Error('History budget must fit the assistant instructions and one complete turn. Increase History bytes or reduce the input/output limits.');
    error.code = HISTORY_BUDGET_ERROR;
    throw error;
  }
  if (result.assistantInterruption && result.maxOutputChars < MIN_INTERJECTION_OUTPUT_CHARS) {
    throw new Error('Assistant interjections require an output limit of at least 32 bytes.');
  }
  return result;
}

function buildArguments(input, { events = true } = {}) {
  const config = normalizeConfiguration(input);
  const args = ['--llm-name', config.llmName];
  for (const [field, flag] of Object.entries(FLAG_FIELDS)) {
    if (TTS_FIELD_ENGINES[field] && !TTS_FIELD_ENGINES[field].includes(config.tts)) continue;
    if (field === 'voice' && config.tts === 'pocket' && isSupertonicVoiceName(config.voice)) continue;
    if (config[field] !== '') args.push(flag, String(config[field]));
  }
  if (config.captureDevice >= 0) args.push('--capture-device', String(config.captureDevice));
  if (config.playbackDevice >= 0) args.push('--playback-device', String(config.playbackDevice));
  if (config.voiceControls && config.tts === 'parler') args.push('--voice-controls');
  if (!config.interruption) args.push('--no-interruption');
  if (config.assistantInterruption) args.push('--assistant-interruption');
  if (config.reasoning) args.push('--reasoning');
  if (!config.adaptiveThreshold) args.push('--fixed-vad-threshold');
  if (!config.ttsTrimSilence) args.push('--no-tts-trim-silence');
  args.push(...config.additionalArguments);
  if (events) args.push('--events-json', '--control-stdin');
  return args;
}

function quoteArgument(value, platform = process.platform) {
  const text = String(value);
  return platform === 'win32' ? `'${text.replaceAll("'", "''")}'` : `'${text.replaceAll("'", "'\\''")}'`;
}

function terminalCommand(input, platform = process.platform) {
  const config = normalizeConfiguration(input);
  const command = [config.executable, ...buildArguments(config, { events: false })].map(value => quoteArgument(value, platform)).join(' ');
  return platform === 'win32' ? `& ${command}` : command;
}

function isLegacyConfiguration(input) {
  return input && typeof input === 'object' && !Array.isArray(input) &&
    (input.defaultsVersion === undefined || input.defaultsVersion < sharedDefaults.defaultsVersion);
}

function migrateFactoryExecutable(input, defaults) {
  if (typeof input.executable !== 'string' || ![NATIVE_EXECUTABLE, UPDATED_EXECUTABLE, NATURAL_EXECUTABLE].includes(path.basename(defaults.executable))) return input;
  const directory = path.dirname(defaults.executable);
  const workspaceRoot = runtimeWorkspaceRoot(directory);
  const comparable = value => process.platform === 'win32' ? path.resolve(value).toLowerCase() : path.resolve(value);
  const selected = comparable(input.executable);
  const factoryPaths = [directory, legacyRuntimeDirectory(workspaceRoot, 'cpu')]
    .flatMap(root => [NATIVE_EXECUTABLE, UPDATED_EXECUTABLE, NATURAL_EXECUTABLE].map(name => comparable(path.join(root, name))));
  if (factoryPaths.includes(selected)) return { ...input, executable: defaults.executable };
  const executable = refreshVulkanTtsExecutable(input.executable, workspaceRoot);
  return executable === input.executable ? input : { ...input, executable };
}

function migrateFactorySpeechVad(input, defaults) {
  if (typeof input.speechVadModel !== 'string') return input;
  const workspaceRoot = runtimeWorkspaceRoot(path.dirname(defaults.executable));
  const comparable = value => process.platform === 'win32' ? path.resolve(value).toLowerCase() : path.resolve(value);
  // Match only the bundled classifier in a former checkout under this workspace.
  const relative = path.relative(comparable(workspaceRoot), comparable(input.speechVadModel));
  const [checkout, ...parts] = relative.split(path.sep);
  if (checkout !== 'qvac-ext-lib-whisper.cpp' && !/^qvac-fabric-[\w-]+\.cpp$/.test(checkout)) return input;
  const model = parts.join('/');
  if (model !== SPEECH_VAD_MODEL && model !== 'engines/speech/' + SPEECH_VAD_MODEL) return input;
  return { ...input, speechVadModel: defaults.speechVadModel };
}

function migrateConfiguration(input, defaults = createDefaults()) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return input;
  const migrated = { ...migrateFactorySpeechVad(migrateFactoryExecutable(input, defaults), defaults) };
  delete migrated.speechActions;
  if (Array.isArray(migrated.additionalArguments)) {
    migrated.additionalArguments = migrated.additionalArguments.filter(value => value !== RETIRED_SPEECH_ACTION_FLAG);
  }
  if (!isLegacyConfiguration(input)) return migrated;
  migrated.defaultsVersion = sharedDefaults.defaultsVersion;
  const previousVersion = input.defaultsVersion ?? 1;
  if (previousVersion < 3) {
    for (const [field, value] of Object.entries(LEGACY_SPEECH_DEFAULTS)) {
      if (input[field] === value) migrated[field] = defaults[field];
    }
  }
  const stockPrompt = previousVersion < 2 && input.systemPrompt === LEGACY_SYSTEM_PROMPT;
  const stockResponse = stockPrompt && Object.entries(LEGACY_RESPONSE_DEFAULTS).every(([field, value]) => input[field] === value);
  if (stockPrompt || input.systemPrompt === PREVIOUS_FACTORY_SYSTEM_PROMPT) migrated.systemPrompt = defaults.systemPrompt;
  if (stockResponse) {
    for (const field of Object.keys(LEGACY_RESPONSE_DEFAULTS)) migrated[field] = defaults[field];
  }
  return migrated;
}

function normalizeStoredConfiguration(input, defaults) {
  if (!isLegacyConfiguration(input)) return normalizeConfiguration(migrateConfiguration(input, defaults), defaults);
  const legacyDefaults = { ...defaults, ...LEGACY_RESPONSE_DEFAULTS, systemPrompt: LEGACY_SYSTEM_PROMPT };
  normalizeConfiguration(input, legacyDefaults);
  const migrated = migrateConfiguration(input, defaults);
  try { return normalizeConfiguration(migrated, defaults); }
  catch (error) {
    if (error.code !== HISTORY_BUDGET_ERROR) throw error;
    // Keep valid saved custom limits editable instead of replacing them. Start
    // and Save still validate the budget, and native preflight adds host facts.
    return normalizeConfiguration(migrated, defaults, { checkHistoryBudget: false });
  }
}

async function readConfiguration(filename, defaults = createDefaults()) {
  let contents;
  try { contents = await fs.readFile(filename, 'utf8'); }
  catch (error) {
    if (error.code === 'ENOENT') return normalizeConfiguration({}, defaults);
    throw error;
  }
  try { return normalizeStoredConfiguration(JSON.parse(contents), defaults); }
  catch { return normalizeConfiguration({}, defaults); }
}

async function writeConfiguration(filename, input, defaults = createDefaults()) {
  const config = normalizeConfiguration(input, defaults);
  const previous = pendingWrites.get(filename) || Promise.resolve();
  const operation = previous.catch(() => {}).then(() => persistConfiguration(filename, config));
  pendingWrites.set(filename, operation);
  try { return await operation; }
  finally { if (pendingWrites.get(filename) === operation) pendingWrites.delete(filename); }
}

async function persistConfiguration(filename, config) {
  await fs.mkdir(path.dirname(filename), { recursive: true });
  const temporary = `${filename}.${randomUUID()}.tmp`;
  try {
    await fs.writeFile(temporary, JSON.stringify(config, null, 2), 'utf8');
    await fs.rename(temporary, filename);
  } finally { await fs.rm(temporary, { force: true }); }
  return config;
}

module.exports = { WORKSPACE_ROOT, createModelProfiles, createDefaults, migrateConfiguration, normalizeConfiguration, validateExtraArguments, buildArguments, terminalCommand, quoteArgument, readConfiguration, writeConfiguration };
