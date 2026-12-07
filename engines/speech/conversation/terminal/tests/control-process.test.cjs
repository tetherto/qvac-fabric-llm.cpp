const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const test = require('node:test');

const executable = process.env.CONVERSATION_CONTROL_TEST_EXECUTABLE;
const PROCESS_TIMEOUT_MS = 8000;

async function runProcess(t, mode, action) {
  const child = spawn(executable, [mode], { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
  t.after(() => {
    child.kill();
    for (const stream of child.stdio) stream?.destroy();
  });
  let diagnostics = '';
  let announceReady;
  const ready = new Promise(resolve => { announceReady = resolve; });
  child.stderr.on('data', bytes => {
    diagnostics += bytes;
    if (/(?:^|\n)ready\r?\n/.test(diagnostics)) announceReady();
  });
  child.stdin.on('error', () => {});
  const exit = new Promise((resolve, reject) => {
    child.once('error', reject);
    child.once('exit', (code, signal) => { announceReady(); resolve({ code, signal }); });
  });
  const timer = setTimeout(() => { child.kill(); }, PROCESS_TIMEOUT_MS);
  t.after(() => clearTimeout(timer));
  await ready;
  action?.(child);
  const result = await exit;
  assert.deepEqual(result, { code: 0, signal: null }, diagnostics);
  // stdout remains open and unread until cleanup, including after child exit.
}

test('SIGINT raised in a subprocess reaches the control watcher without stdin commands',
  { skip: !executable }, t => runProcess(t, 'signal-self'));

test('external SIGINT cancels a subprocess independently of its open stdin pipe',
  { skip: !executable || process.platform === 'win32' },
  t => runProcess(t, 'signal-external', child => child.kill('SIGINT')));

test('stdin stop exits while stdout stays open and stalled',
  { skip: !executable }, t => runProcess(t, 'stop-stalled', child => child.stdin.write('stop\n')));

test('event backlog failure exits while stdout stays open and stalled',
  { skip: !executable }, t => runProcess(t, 'backlog-stalled'));
