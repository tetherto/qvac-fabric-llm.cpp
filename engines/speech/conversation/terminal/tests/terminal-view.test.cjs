const assert = require('node:assert/strict');
const test = require('node:test');
const { TerminalView } = require('../terminal-view.cjs');

function fixture(isTTY = true, columns = 40) {
  let text = '';
  const output = { isTTY, columns, write(value) { text += value; } };
  return { view: new TerminalView(output), text: () => text };
}

test('loading and warm-up are visible until the microphone is ready, then stay quiet', () => {
  const f = fixture();
  const state = (state, message, microphone_active = false) =>
    f.view.accept({ type: 'state', state, message, microphone_active });
  state('loading', 'Loading language model and TTS...');
  state('loading', 'Loading language model and TTS...');
  state('warming', 'Warming up speech recognition...');
  state('warming', 'Calibrating microphone sensitivity...');
  state('listening', 'Not ready yet');
  state('listening', '', true);
  state('listening', 'Ready. Listening now; speak, then pause. Ctrl+C exits.', true);
  state('listening', 'Ready. Listening now; speak, then pause. Ctrl+C exits.', true);
  state('warming', 'Runtime diagnostic');
  state('thinking', 'Thinking...');
  assert.equal(f.text(),
    'Loading language model and TTS...\n' +
    'Warming up speech recognition...\n' +
    'Calibrating microphone sensitivity...\n' +
    'Ready. Listening now; speak, then pause. Ctrl+C exits.\n');
  state('error', 'Device disconnected');
  assert(f.text().endsWith('Error: Device disconnected\n'));
});

test('partial input replaces one row and final input is printed once', () => {
  const f = fixture();
  f.view.accept({ type: 'transcript_partial', text: 'Hello' });
  f.view.accept({ type: 'transcript_partial', text: 'Hello, can you hear me?' });
  assert.equal(f.text(), 'You: Hello\x1b[1G\x1b[2KYou: Hello, can you hear me?');
  f.view.accept({ type: 'transcript', text: 'Hello, can you hear me?' });
  assert.equal(f.text().split('\n').length, 2);
  assert(f.text().endsWith('\x1b[1G\x1b[2KYou: Hello, can you hear me?\n'));
});

test('long and multiline previews stay bounded to the terminal row', () => {
  const f = fixture();
  f.view.showPreview('A very long utterance '.repeat(10) + '\nlast words');
  assert(f.text().length < 40);
  assert(!f.text().includes('\n'));
  assert(f.text().endsWith(' last words'));
  f.view.showPreview('');
  assert(f.text().endsWith('\x1b[1G\x1b[2K'));
});

test('wide CJK previews fit one physical row and replacement clears that same row', () => {
  const f = fixture(true, 14);
  f.view.showPreview('\u4e00\u4e8c\u4e09\u56db\u4e94\u516d');
  assert.equal(f.text(), 'You: \u4e09\u56db\u4e94\u516d');
  f.view.showPreview('\u4e03\u516b\u4e5d');
  assert.equal(f.text(), 'You: \u4e09\u56db\u4e94\u516d\x1b[1G\x1b[2KYou: \u4e03\u516b\u4e5d');
  f.view.showPreview('');
  assert(f.text().endsWith('\x1b[1G\x1b[2K'));
});

test('preview clipping preserves combining graphemes and joined emoji clusters', () => {
  const combining = fixture(true, 8);
  combining.view.showPreview('abc' + 'e\u0301'.repeat(2));
  assert.equal(combining.text(), 'You: e\u0301e\u0301');
  const joined = '\u{1f469}\u200d\u{1f4bb}';
  const emoji = fixture(true, 8);
  emoji.view.showPreview('before' + joined);
  assert.equal(emoji.text(), 'You: ' + joined);
  const tooNarrow = fixture(true, 7);
  tooNarrow.view.showPreview(joined);
  assert.equal(tooNarrow.text(), 'You: ');
});

test('supplementary CJK and extended Hangul use two display columns', () => {
  const f = fixture(true, 10);
  f.view.showPreview('before\u{17000}\ua960');
  assert.equal(f.text(), 'You: \u{17000}\ua960');
});

test('terminals narrower than the input label do not wrap the preview label', () => {
  const f = fixture(true, 4);
  f.view.showPreview('long input');
  assert.equal(f.text(), 'You');
});

test('assistant streams on one line while diagnostics and progress stay hidden', () => {
  const f = fixture();
  for (const type of ['state', 'notice', 'input_level', 'assistant_progress', 'assistant_heard']) {
    f.view.accept({ type, state: 'listening', message: 'diagnostic' });
  }
  f.view.accept({ type: 'assistant_text', turn: 1, text: 'Yes, I hear you.' });
  f.view.accept({ type: 'assistant_text', turn: 1, text: 'Olá — go ahead.' });
  f.view.accept({ type: 'turn_end', turn: 1 });
  assert.equal(f.text(), 'Assistant: Yes, I hear you. Olá — go ahead.\n');
});

test('actionable notices clear the preview or finish the answer and escape controls', () => {
  const f = fixture();
  f.view.showPreview('unfinished');
  f.view.accept({ type: 'notice', actionable: true, message: 'Turn discarded. Please repeat in a shorter turn.\x1b[2J' });
  f.view.accept({ type: 'assistant_text', text: 'Partial answer', turn: 1 });
  f.view.accept({ type: 'notice', actionable: true, message: 'Speech synthesis stopped. You can continue.' });
  assert.equal(f.text(),
    'You: unfinished\x1b[1G\x1b[2KTurn discarded. Please repeat in a shorter turn.\\x1b[2J\n' +
    'Assistant: Partial answer\nSpeech synthesis stopped. You can continue.\n');
});

test('new user speech preserves separation from an interrupted answer', () => {
  const f = fixture();
  f.view.accept({ type: 'assistant_text', turn: 1, text: 'Bitcoin is' });
  f.view.showPreview('Wait');
  assert.equal(f.text(), 'Assistant: Bitcoin is\nYou: Wait');
  f.view.close();
  assert(f.text().endsWith('\x1b[1G\x1b[2K'));
});

test('redirected output contains finalized dialogue without terminal control sequences', () => {
  const f = fixture(false);
  f.view.showPreview('provisional');
  f.view.accept({ type: 'transcript', text: 'Final input' });
  f.view.accept({ type: 'assistant_text', turn: 1, text: 'Answer' });
  f.view.close();
  assert.equal(f.text(), 'You: Final input\nAssistant: Answer\n');
});

test('fatal errors and explicitly requested help remain visible', () => {
  const f = fixture();
  f.view.showPreview('unfinished');
  f.view.accept({ type: 'state', state: 'error', message: 'Microphone unavailable' });
  assert(f.text().endsWith('Error: Microphone unavailable\n'));
  f.view.accept({ type: 'help', text: 'Usage\n' });
  assert(f.text().endsWith('Usage\n'));
});

test('streamed and finalized text escape terminal commands while keeping Unicode and line breaks', () => {
  const f = fixture(false);
  f.view.accept({ type: 'transcript', text: 'Olá\x1b[2J\r\b\x00\t\x7f\x9b31m\nnext' });
  f.view.accept({ type: 'assistant_text', turn: 1, text: '\x1b]52;c;clipboard\x07' });
  f.view.accept({ type: 'assistant_text', turn: 1, text: '\x1b' });
  f.view.accept({ type: 'assistant_text', turn: 1, text: '[31manswer\nmore' });
  f.view.close();
  assert.equal(f.text(), 'You: Olá\\x1b[2J\\x0d\\x08\\x00\\x09\\x7f\\x9b31m\nnext\n' +
    'Assistant: \\x1b]52;c;clipboard\\x07 \\x1b [31manswer\nmore\n');
});

test('preview controls stay escaped while only the views own cursor operations remain active', () => {
  const f = fixture(true, 200);
  f.view.showPreview('Hello\x1b[31m\r\x08\x9b0m');
  assert.equal(f.text(), 'You: Hello\\x1b[31m\\x0d\\x08\\x9b0m');
  f.view.accept({ type: 'transcript', text: 'Hello\x1b[31m' });
  assert(f.text().endsWith('\x1b[1G\x1b[2KYou: Hello\\x1b[31m\n'));
});

test('startup, errors, and help escape embedded terminal controls', () => {
  const f = fixture();
  f.view.accept({ type: 'state', state: 'loading', message: 'Loading\x1b[2J' });
  f.view.accept({ type: 'state', state: 'error', message: 'Failed\r\x1b]title\x07' });
  f.view.accept({ type: 'help', text: 'Help\x9b2J\n' });
  assert.equal(f.text(), 'Loading\\x1b[2J\nError: Failed\\x0d\\x1b]title\\x07\nHelp\\x9b2J\n');
});

test('device names cannot inject C1 terminal controls and ordinary device JSON stays readable', () => {
  const event = { type: 'devices', capture: [{ index: 0, name: 'Microphone\x9b2J' }], playback: [] };
  const f = fixture(false);
  f.view.accept(event);
  assert(!f.text().includes('\x9b'));
  assert(f.text().includes('"name": "Microphone\\x9b2J"'));
  assert(f.text().includes('\n  "capture": [\n'));
  const ordinary = fixture(false);
  const safe = { ...event, capture: [{ index: 0, name: 'Microphone' }] };
  ordinary.view.accept(safe);
  assert.equal(ordinary.text(), `${JSON.stringify(safe, null, 2)}\n`);
});
