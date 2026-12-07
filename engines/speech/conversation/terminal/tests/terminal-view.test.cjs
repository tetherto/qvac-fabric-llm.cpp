const assert = require('node:assert/strict');
const test = require('node:test');
const { TerminalView } = require('../terminal-view.cjs');

function fixture(isTTY = true) {
  let text = '';
  const output = { isTTY, columns: 40, write(value) { text += value; } };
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
