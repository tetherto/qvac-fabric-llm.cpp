const fs = require('node:fs');
const path = require('node:path');
const { conversationRuntimeDirectory, legacyRuntimeDirectory } = require('./runtime-paths.cjs');
const VULKAN_EXECUTABLE_NAMES = ['qvac-conversation-cli-vulkan', 'qvac-conversation-cli-vulkan-updated'];

function vulkanExecutablePaths(workspaceRoot) {
  const suffix = process.platform === 'win32' ? '.exe' : '';
  return VULKAN_EXECUTABLE_NAMES.map(name => path.join(conversationRuntimeDirectory(workspaceRoot, 'vulkan'), `${name}${suffix}`));
}

function createVulkanTtsProfile(workspaceRoot) {
  const candidates = vulkanExecutablePaths(workspaceRoot);
  let newest;
  for (const executable of candidates) {
    try {
      const stat = fs.statSync(executable);
      if (stat.isFile() && (!newest || stat.mtimeMs > newest.modified)) newest = { executable, modified: stat.mtimeMs };
    } catch { /* Another installed Vulkan build remains usable while an update is absent. */ }
  }
  return { available: Boolean(newest), values: { executable: newest?.executable || candidates[0], ttsBackend: 'vulkan', ttsGpuLayers: 1 } };
}

function refreshVulkanTtsExecutable(executable, workspaceRoot) {
  const comparable = value => process.platform === 'win32' ? path.resolve(value).toLowerCase() : path.resolve(value);
  const suffix = process.platform === 'win32' ? '.exe' : '';
  const legacy = VULKAN_EXECUTABLE_NAMES.map(name => path.join(legacyRuntimeDirectory(workspaceRoot, 'vulkan'), `${name}${suffix}`));
  if (![...vulkanExecutablePaths(workspaceRoot), ...legacy].some(candidate => comparable(candidate) === comparable(executable))) return executable;
  const profile = createVulkanTtsProfile(workspaceRoot);
  return profile.available ? profile.values.executable : executable;
}

module.exports = { createVulkanTtsProfile, refreshVulkanTtsExecutable };
