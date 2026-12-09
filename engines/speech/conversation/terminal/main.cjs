const fs = require('node:fs/promises');
const path = require('node:path');
const readline = require('node:readline');
const { finished } = require('node:stream/promises');
const { spawn } = require('node:child_process');
const { readConfiguration, buildArguments } = require('./config.cjs');
const { TerminalView, escapeTerminalText } = require('./terminal-view.cjs');

const STOP_TIMEOUT_MS = 5000;
const PRIVATE_LOG_MODE = 0o600;

async function openLog(logPath) {
  await fs.mkdir(path.dirname(logPath), { recursive: true });
  const file = await fs.open(logPath, 'wx', PRIVATE_LOG_MODE);
  return file.createWriteStream();
}

function requestStop(child, timeoutMs) {
  if (child.stdin.writable) child.stdin.end('stop\n');
  const timer = setTimeout(() => child.kill(), timeoutMs);
  timer.unref();
  return timer;
}

function readEvents(child, log, view, isLogFailed) {
  const inputs = [child.stdout, child.stderr];
  let waitingForDrain = false;
  const resume = () => {
    if (!waitingForDrain) return;
    waitingForDrain = false;
    for (const input of inputs) input.resume();
  };
  const logChunk = bytes => {
    if (isLogFailed()) return;
    if (!log.write(bytes)) {
      waitingForDrain = true;
      for (const input of inputs) input.pause();
    }
  };
  log.on('drain', resume);
  log.on('error', resume);
  for (const input of inputs) input.on('data', logChunk);
  const lines = readline.createInterface({ input: child.stdout });
  lines.on('line', line => {
    try { view.accept(JSON.parse(line)); } catch { /* Native diagnostics remain in the log. */ }
  });
  return () => {
    log.off('drain', resume);
    log.off('error', resume);
    for (const input of inputs) input.off('data', logChunk);
    lines.close();
  };
}

async function closeLog(log, completion) {
  if (!log.destroyed && !log.writableEnded) log.end();
  await completion;
}

async function runConversation(config, logPath, extraArguments = [], {
  spawnProcess = spawn, createLog = openLog, output = process.stdout,
  errorOutput = process.stderr, signals = process, stopTimeoutMs = STOP_TIMEOUT_MS,
} = {}) {
  const log = await createLog(logPath);
  const view = new TerminalView(output);
  let child, stopTimer, stopReading, failed = false, stopping = false;
  const reportError = message => errorOutput.write(`${escapeTerminalText(message)}\n`);
  const stop = () => {
    if (!child || stopping) return;
    stopping = true;
    stopTimer = requestStop(child, stopTimeoutMs);
  };
  log.on('error', error => {
    failed = true;
    reportError(`Conversation log failed: ${error.message}`);
    stop();
  });
  const logCompletion = finished(log, { cleanup: true }).catch(() => { failed = true; });
  try {
    child = spawnProcess(config.executable, [...buildArguments(config, { events: true }), ...extraArguments], {
      stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true,
    });
    child.stdin.on('error', () => {});
    stopReading = readEvents(child, log, view, () => failed);
    signals.on('SIGINT', stop);
    const code = await waitForChild(child, reportError);
    clearTimeout(stopTimer);
    await closeLog(log, logCompletion);
    if (code && code !== 130) reportError(`Conversation stopped (${code}). Details: ${logPath}`);
    return failed ? 1 : code === 130 ? 0 : (code ?? 1);
  } finally {
    signals.removeListener('SIGINT', stop);
    clearTimeout(stopTimer);
    stopReading?.();
    view.close();
    await closeLog(log, logCompletion);
  }
}

function waitForChild(child, reportError) {
  return new Promise(resolve => {
    child.on('error', error => reportError(`Could not start conversation: ${error.message}`));
    child.once('close', code => resolve(code));
  });
}

async function main() {
  const [settingsPath, logPath, ...extraArguments] = process.argv.slice(2);
  const config = await readConfiguration(settingsPath);
  process.exitCode = await runConversation(config, logPath, extraArguments);
}

if (require.main === module) {
  main().catch(error => {
    process.stderr.write(`${escapeTerminalText(error.message)}\n`);
    process.exitCode = 1;
  });
}

module.exports = { runConversation };
