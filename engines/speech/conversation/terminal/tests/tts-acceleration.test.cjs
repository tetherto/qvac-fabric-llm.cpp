const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const { createVulkanTtsProfile } = require('../tts-acceleration.cjs');

test('Vulkan setup is offered only when the optional build executable is a file', async t => {
  const root = await fs.realpath(os.tmpdir());
  const directory = await fs.mkdtemp(path.join(root, 'qvac-vulkan-profile-'));
  t.after(async () => {
    const resolved = await fs.realpath(directory);
    assert.equal(path.dirname(resolved), root);
    assert(path.basename(resolved).startsWith('qvac-vulkan-profile-'));
    await fs.rm(resolved, { recursive: true, force: true });
  });
  const missing = createVulkanTtsProfile(directory);
  assert.equal(missing.available, false);
  await fs.mkdir(path.dirname(missing.values.executable), { recursive: true });
  await fs.mkdir(missing.values.executable);
  assert.equal(createVulkanTtsProfile(directory).available, false);
  await fs.rmdir(missing.values.executable);
  await fs.writeFile(missing.values.executable, 'fixture');
  const installed = createVulkanTtsProfile(directory);
  assert.equal(installed.available, true);
  assert.equal(installed.values.ttsBackend, 'vulkan');
  assert.equal(installed.values.ttsGpuLayers, 1);
  assert.equal(path.basename(path.dirname(installed.values.executable)), 'conversation-vulkan');
  const suffix = process.platform === 'win32' ? '.exe' : '';
  const updated = path.join(path.dirname(installed.values.executable), `qvac-conversation-cli-vulkan-updated${suffix}`);
  await fs.writeFile(updated, 'updated fixture');
  const older = new Date('2025-01-01T00:00:00Z');
  const newer = new Date('2025-01-02T00:00:00Z');
  await fs.utimes(installed.values.executable, older, older);
  await fs.utimes(updated, newer, newer);
  assert.equal(createVulkanTtsProfile(directory).values.executable, updated);
  await fs.utimes(installed.values.executable, new Date('2025-01-03T00:00:00Z'), new Date('2025-01-03T00:00:00Z'));
  assert.equal(createVulkanTtsProfile(directory).values.executable, installed.values.executable);
});
