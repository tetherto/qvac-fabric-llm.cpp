const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const { spawn } = require('node:child_process');
const { readConfiguration, buildArguments } = require('./config.cjs');
const { TerminalView } = require('./terminal-view.cjs');

async function main() {
  const [settingsPath, logPath, ...extraArguments] = process.argv.slice(2);
  const config = await readConfiguration(settingsPath);
  fs.mkdirSync(path.dirname(logPath), { recursive: true });
  const log = fs.createWriteStream(logPath);
  const view = new TerminalView();
  const child = spawn(config.executable, [...buildArguments(config, { events: true }), ...extraArguments], {
    stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true,
  });
  child.stdin.on('error', () => {});
  child.stderr.pipe(log, { end: false });
  const lines = readline.createInterface({ input: child.stdout });
  lines.on('line', line => {
    log.write(`${line}\n`);
    try { view.accept(JSON.parse(line)); } catch { /* Native diagnostics remain in the log. */ }
  });
  const stop = () => child.stdin.end('stop\n');
  process.on('SIGINT', stop);
  child.on('error', error => {
    console.error(`Could not start conversation: ${error.message}`);
    process.exitCode = 1;
  });
  child.on('close', code => {
    process.removeListener('SIGINT', stop);
    view.close();
    log.end();
    if (code && code !== 130) console.error(`Conversation stopped (${code}). Details: ${logPath}`);
    process.exitCode = code === 130 ? 0 : (code ?? 1);
  });
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
