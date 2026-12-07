const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { PassThrough, Writable } = require('node:stream');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const test = require('node:test');
const { createDefaults } = require('../config.cjs');
const { runConversation } = require('../main.cjs');

const execute = promisify(execFile);
const TEST_STOP_TIMEOUT_MS = 20;
const TEST_WATCHDOG_MS = 5000;

async function temporaryDirectory(t) {
  const root = path.resolve(os.tmpdir());
  const directory = await fs.mkdtemp(path.join(root, 'qvac-terminal-launch-'));
  assert(directory.startsWith(`${root}${path.sep}`));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  return directory;
}

function outputSink() {
  let text = '';
  return { write(value) { text += value; }, text: () => text };
}

function fakeChild(closeOnStop = true) {
  const child = new EventEmitter();
  child.stdin = new PassThrough();
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  child.commands = '';
  child.killed = false;
  child.stdin.on('data', bytes => { child.commands += bytes; });
  const close = code => {
    child.stdout.end();
    child.stderr.end();
    child.emit('close', code);
  };
  child.stdin.on('finish', () => { if (closeOnStop) setImmediate(() => close(130)); });
  child.kill = () => { child.killed = true; setImmediate(() => close(null)); };
  return child;
}

test('an unusable log directory rejects before spawning the native child', async t => {
  const directory = await temporaryDirectory(t);
  let launches = 0;
  await assert.rejects(runConversation(createDefaults(), directory, [], {
    spawnProcess() { ++launches; throw new Error('Native process must not launch'); },
  }), error => ['EISDIR', 'EPERM', 'EACCES'].includes(error.code));
  assert.equal(launches, 0);
});

test('the command-line launcher reports an unusable log without an unhandled stream error', async t => {
  const directory = await temporaryDirectory(t);
  const settings = path.join(directory, 'settings.json');
  await fs.writeFile(settings, JSON.stringify({ executable: path.join(directory, 'never-launched') }));
  await assert.rejects(execute(process.execPath, [path.join(__dirname, '../main.cjs'), settings, directory]), error => {
    assert.equal(error.code, 1);
    assert.match(error.stderr, /EISDIR|EPERM|EACCES/);
    assert.doesNotMatch(error.stderr, /Unhandled|Could not start conversation/);
    return true;
  });
});

test('a later log write failure requests graceful shutdown and returns failure', async () => {
  const child = fakeChild();
  const errors = outputSink();
  const signals = new EventEmitter();
  const log = new Writable({ write(_chunk, _encoding, callback) { callback(new Error('disk full\x1b[2J')); } });
  const result = runConversation(createDefaults(), 'terminal.log', [], {
    createLog: async () => log, output: outputSink(), errorOutput: errors, signals,
    spawnProcess: () => {
      setImmediate(() => child.stdout.write('{"type":"assistant_text","text":"Hello","turn":1}\n'));
      return child;
    },
  });
  assert.equal(await result, 1);
  assert.equal(child.commands, 'stop\n');
  assert.equal(child.killed, false);
  assert.equal(signals.listenerCount('SIGINT'), 0);
  assert.match(errors.text(), /Conversation log failed: disk full\\x1b\[2J/);
});

test('a native child that ignores log-failure shutdown is killed after the stop timeout', async t => {
  const child = fakeChild(false);
  const keepAlive = setTimeout(() => assert.fail('The native child was not stopped'), TEST_WATCHDOG_MS);
  t.after(() => clearTimeout(keepAlive));
  const log = new Writable({ write(_chunk, _encoding, callback) { callback(new Error('disk full')); } });
  const result = await runConversation(createDefaults(), 'terminal.log', [], {
    createLog: async () => log, output: outputSink(), errorOutput: outputSink(), signals: new EventEmitter(), stopTimeoutMs: TEST_STOP_TIMEOUT_MS,
    spawnProcess: () => { setImmediate(() => child.stderr.write('native diagnostic')); return child; },
  });
  assert.equal(result, 1);
  assert.equal(child.commands, 'stop\n');
  assert.equal(child.killed, true);
});
