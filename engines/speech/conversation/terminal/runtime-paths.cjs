const path = require('node:path');

const EXPLORATION_DIRECTORY = 'speech-to-speech-exploration';
const RUNTIMES_DIRECTORY = 'runtimes';
const RUNTIME_NAMES = { cpu: 'conversation-cpu', vulkan: 'conversation-vulkan' };
const LEGACY_NAMES = { cpu: 'build-conversation', vulkan: 'build-conversation-vulkan' };

function conversationRuntimeDirectory(workspaceRoot, backend) {
  return path.join(workspaceRoot, EXPLORATION_DIRECTORY, RUNTIMES_DIRECTORY, RUNTIME_NAMES[backend]);
}

function legacyRuntimeDirectory(workspaceRoot, backend) {
  return path.join(workspaceRoot, LEGACY_NAMES[backend]);
}

function runtimeWorkspaceRoot(directory) {
  const runtimes = path.dirname(directory);
  const exploration = path.dirname(runtimes);
  if (Object.values(RUNTIME_NAMES).includes(path.basename(directory)) &&
      path.basename(runtimes) === RUNTIMES_DIRECTORY && path.basename(exploration) === EXPLORATION_DIRECTORY) {
    return path.dirname(exploration);
  }
  return path.dirname(directory);
}

module.exports = { conversationRuntimeDirectory, legacyRuntimeDirectory, runtimeWorkspaceRoot };
