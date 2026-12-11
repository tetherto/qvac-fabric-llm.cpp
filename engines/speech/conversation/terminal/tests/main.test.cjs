const assert = require('node:assert/strict');
const { EventEmitter, once } = require('node:events');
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
  }), error => ['EEXIST', 'EISDIR', 'EPERM', 'EACCES'].includes(error.code));
  assert.equal(launches, 0);
});

test('the command-line launcher reports an unusable log without an unhandled stream error', async t => {
  const directory = await temporaryDirectory(t);
  const settings = path.join(directory, 'settings.json');
  await fs.writeFile(settings, JSON.stringify({ executable: path.join(directory, 'never-launched') }));
  await assert.rejects(execute(process.execPath, [path.join(__dirname, '../main.cjs'), settings, directory]), error => {
    assert.equal(error.code, 1);
    assert.match(error.stderr, /EEXIST|EISDIR|EPERM|EACCES/);
    assert.doesNotMatch(error.stderr, /Unhandled|Could not start conversation/);
    return true;
  });
});

test('existing settings and model files survive a conflicting log destination', async t => {
  const directory = await temporaryDirectory(t);
  const inputs = [
    ['settings.json', Buffer.from(JSON.stringify({ executable: 'never-launched' }))],
    ['model.gguf', Buffer.from([0x47, 0x47, 0x55, 0x46, 0x00, 0xff])],
  ];
  for (const [filename, original] of inputs) {
    const input = path.join(directory, filename);
    await fs.writeFile(input, original);
    let launches = 0;
    await assert.rejects(runConversation(createDefaults(), input, [], {
      spawnProcess() { ++launches; throw new Error('Native process must not launch'); },
    }), { code: 'EEXIST' });
    assert.equal(launches, 0);
    assert.deepEqual(await fs.readFile(input), original);
  }
});

test('the CLI preserves settings when they are also supplied as the log path', async t => {
  const directory = await temporaryDirectory(t);
  const settings = path.join(directory, 'settings.json');
  const original = JSON.stringify({ executable: path.join(directory, 'never-launched') });
  await fs.writeFile(settings, original);
  await assert.rejects(execute(process.execPath, [path.join(__dirname, '../main.cjs'), settings, settings]), error => {
    assert.equal(error.code, 1);
    assert.match(error.stderr, /EEXIST/);
    assert.doesNotMatch(error.stderr, /Could not start conversation/);
    return true;
  });
  assert.equal(await fs.readFile(settings, 'utf8'), original);
});

test('log creation rejects hard-link and symlink aliases without changing their input', async t => {
  const directory = await temporaryDirectory(t);
  const model = path.join(directory, 'model.gguf');
  const original = 'Original model bytes';
  await fs.writeFile(model, original);
  const rejectAlias = async alias => {
    await assert.rejects(runConversation(createDefaults(), alias, [], {
      spawnProcess() { throw new Error('Native process must not launch'); },
    }), { code: 'EEXIST' });
    assert.equal(await fs.readFile(model, 'utf8'), original);
  };
  const hardLink = path.join(directory, 'hard-link.log');
  await fs.link(model, hardLink);
  await rejectAlias(hardLink);
  await t.test('symlink alias', async subtest => {
    const symbolicLink = path.join(directory, 'symbolic-link.log');
    try { await fs.symlink(model, symbolicLink, 'file'); }
    catch (error) {
      if (!['EPERM', 'EACCES', 'ENOTSUP'].includes(error.code)) throw error;
      subtest.skip('This environment cannot create file symlinks');
      return;
    }
    await rejectAlias(symbolicLink);
  });
});

test('a new log records events and a repeated destination preserves the existing session', async t => {
  const directory = await temporaryDirectory(t);
  const logPath = path.join(directory, 'session.log');
  const child = fakeChild();
  const event = '{"type":"transcript","text":"Hello","turn":1}\n';
  const result = await runConversation(createDefaults(), logPath, [], {
    output: outputSink(), errorOutput: outputSink(), signals: new EventEmitter(),
    spawnProcess: () => {
      setImmediate(() => {
        child.stdout.end(event);
        child.stderr.end();
        child.emit('close', 0);
      });
      return child;
    },
  });
  assert.equal(result, 0);
  assert.equal(await fs.readFile(logPath, 'utf8'), event);
  if (process.platform !== 'win32') {
    assert.equal((await fs.stat(logPath)).mode & 0o777, 0o600 & ~process.umask());
  }
  await assert.rejects(runConversation(createDefaults(), logPath, [], {
    spawnProcess() { throw new Error('Native process must not launch'); },
  }), { code: 'EEXIST' });
  assert.equal(await fs.readFile(logPath, 'utf8'), event);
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

test('a slow log pauses both child streams until it drains', { timeout: TEST_WATCHDOG_MS }, async () => {
  const child = fakeChild();
  const event = '{"type":"transcript","text":"Hello","turn":1}\n';
  const diagnostic = 'native diagnostic\n';
  const chunks = [];
  let releaseFirstWrite;
  let notifyFirstWrite;
  const firstWrite = new Promise(resolve => { notifyFirstWrite = resolve; });
  const log = new Writable({
    highWaterMark: 1,
    write(chunk, _encoding, callback) {
      chunks.push(chunk.toString());
      if (chunks.length === 1) {
        releaseFirstWrite = callback;
        notifyFirstWrite();
      } else setImmediate(callback);
    },
  });
  const result = runConversation(createDefaults(), 'terminal.log', [], {
    createLog: async () => log, output: outputSink(), errorOutput: outputSink(), signals: new EventEmitter(),
    spawnProcess: () => {
      setImmediate(() => child.stdout.write(event));
      return child;
    },
  });
  await firstWrite;
  assert.equal(child.stdout.isPaused(), true);
  assert.equal(child.stderr.isPaused(), true);
  const drained = Promise.all([once(child.stdout, 'end'), once(child.stderr, 'end')]);
  child.stdout.end(event + event);
  child.stderr.end(diagnostic);
  assert.equal(log.writableLength, Buffer.byteLength(event));
  releaseFirstWrite();
  await drained;
  child.emit('close', 0);
  assert.equal(await result, 0);
  assert.equal(chunks.join('').split(event).length - 1, 3);
  assert(chunks.includes(diagnostic));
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
