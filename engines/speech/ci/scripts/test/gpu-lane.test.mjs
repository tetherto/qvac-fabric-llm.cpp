import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, readlinkSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, relative, resolve } from 'node:path'
import { test } from 'node:test'

import {
  BACKEND_PLACEHOLDER, REGISTRY_SOURCE, formatOutputs, lazyRegistry, loadGpuLane, modelDownloader, sha256File,
  stageModels, suitePlan,
} from '../lib/gpu-lane.mjs'
import { readRepoFile } from '../lib/runner-names.mjs'

const GPU_WORKFLOW = '.github/workflows/speech-gpu-ci.yml'
const SHA256_HEX = /^[0-9a-f]{64}$/
const MATRIX_BACKEND = /^ {10}- backend: (\S+)\s*$/
const REGISTRY_PREFIX = 'registry/prefix'

const LANE = {
  backends: ['metal', 'vulkan', 'cuda'],
  suites: {
    engine: [
      { test: 'test-a-gpu', target: 'test-a' },
      { test: `test-b-${BACKEND_PLACEHOLDER}-gpu`, target: 'test-b' },
      { test: `test-c-${BACKEND_PLACEHOLDER}`, target: 'test-b', backends: ['metal', 'vulkan'] },
    ],
  },
}

function digest(text) {
  return createHash('sha256').update(text).digest('hex')
}

function model(file, text) {
  return { file, registry_key: `key/${file}`, sha256: digest(text) }
}

function scratch(t) {
  const root = mkdtempSync(join(tmpdir(), 'gpu-lane-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  return { cacheDir: join(root, 'cache'), outDir: join(root, 'out'), log: () => {} }
}

function writingDownload(contents, calls) {
  return async (entry, destination) => {
    calls.push(entry.file)
    writeFileSync(destination, contents[entry.file])
  }
}

function fakeRegistryClient(calls) {
  return {
    ready: async () => calls.push('ready'),
    close: async () => calls.push('close'),
    downloadModel: async (...args) => calls.push(args),
  }
}

test('the lane manifest pins every model by sha256 and one source', () => {
  const lane = loadGpuLane()
  const files = lane.models.map((entry) => entry.file)
  assert.equal(new Set(files).size, files.length)
  for (const entry of lane.models) {
    assert.match(entry.sha256, SHA256_HEX, entry.file)
    assert.equal(Boolean(entry.registry_key) !== Boolean(entry.url), true, entry.file)
  }
})

test('every suite entry names a test, a target and known backends', () => {
  const lane = loadGpuLane()
  for (const entries of Object.values(lane.suites)) {
    for (const entry of entries) {
      assert.ok(entry.test && entry.target, JSON.stringify(entry))
      for (const backend of entry.backends ?? []) assert.ok(lane.backends.includes(backend), entry.test)
    }
  }
})

test('the workflow matrix runs exactly the manifest backends', () => {
  const backends = readRepoFile(GPU_WORKFLOW).split('\n')
    .map((line) => MATRIX_BACKEND.exec(line))
    .filter(Boolean)
    .map((match) => match[1])
  assert.deepEqual(backends, loadGpuLane().backends)
})

test('every backend plans a non-empty suite with unique tests', () => {
  const lane = loadGpuLane()
  for (const suite of Object.keys(lane.suites)) {
    for (const backend of lane.backends) {
      const plan = suitePlan(lane, suite, backend)
      assert.ok(plan.tests.length > 0, `${suite}/${backend}`)
      assert.equal(new Set(plan.tests).size, plan.tests.length, `${suite}/${backend}`)
      assert.ok(plan.tests.every((name) => !name.includes(BACKEND_PLACEHOLDER)), `${suite}/${backend}`)
    }
  }
})

test('a plan substitutes the backend, honours restrictions and dedupes targets', () => {
  assert.deepEqual(suitePlan(LANE, 'engine', 'metal'), {
    tests: ['test-a-gpu', 'test-b-metal-gpu', 'test-c-metal'],
    targets: ['test-a', 'test-b'],
  })
  assert.deepEqual(suitePlan(LANE, 'engine', 'cuda'), {
    tests: ['test-a-gpu', 'test-b-cuda-gpu'],
    targets: ['test-a', 'test-b'],
  })
})

test('unknown backends and suites are rejected', () => {
  assert.throws(() => suitePlan(LANE, 'engine', 'opencl'), /unknown GPU backend opencl/)
  assert.throws(() => suitePlan(LANE, 'missing', 'metal'), /unknown GPU suite missing/)
})

test('outputs are written one name=value line each', () => {
  assert.equal(formatOutputs({ tests: 'a b', targets: 'c' }), 'tests=a b\ntargets=c\n')
})

test('missing models are downloaded, verified and linked', async (t) => {
  const options = scratch(t)
  const calls = []
  const models = [model('one.gguf', 'one'), model('two.bin', 'two')]
  await stageModels(models, { ...options, download: writingDownload({ 'one.gguf': 'one', 'two.bin': 'two' }, calls) })
  assert.deepEqual(calls, ['one.gguf', 'two.bin'])
  for (const entry of models) {
    const staged = join(options.outDir, entry.file)
    assert.ok(lstatSync(staged).isSymbolicLink())
    assert.equal(readlinkSync(staged), join(options.cacheDir, entry.file))
    assert.equal(await sha256File(staged), entry.sha256)
  }
})

test('relative cache and output paths link to the cached model', async (t) => {
  const { cacheDir, outDir, log } = scratch(t)
  const models = [model('one.gguf', 'one')]
  const options = { cacheDir: relative(process.cwd(), cacheDir), outDir: relative(process.cwd(), outDir), log }
  await stageModels(models, { ...options, download: writingDownload({ 'one.gguf': 'one' }, []) })
  const staged = join(outDir, 'one.gguf')
  assert.equal(readlinkSync(staged), resolve(cacheDir, 'one.gguf'))
  assert.equal(readFileSync(staged, 'utf8'), 'one')
})

test('verified cached models are not downloaded again', async (t) => {
  const options = scratch(t)
  const models = [model('one.gguf', 'one')]
  await stageModels(models, { ...options, download: writingDownload({ 'one.gguf': 'one' }, []) })
  const calls = []
  await stageModels(models, { ...options, download: writingDownload({}, calls) })
  assert.deepEqual(calls, [])
  assert.equal(readFileSync(join(options.outDir, 'one.gguf'), 'utf8'), 'one')
})

test('a corrupted cached model is downloaded again', async (t) => {
  const options = scratch(t)
  const models = [model('one.gguf', 'one')]
  await stageModels(models, { ...options, download: writingDownload({ 'one.gguf': 'one' }, []) })
  writeFileSync(join(options.cacheDir, 'one.gguf'), 'truncated')
  const calls = []
  await stageModels(models, { ...options, download: writingDownload({ 'one.gguf': 'one' }, calls) })
  assert.deepEqual(calls, ['one.gguf'])
  assert.equal(readFileSync(join(options.outDir, 'one.gguf'), 'utf8'), 'one')
})

test('a download with the wrong digest fails and leaves nothing behind', async (t) => {
  const options = scratch(t)
  const models = [model('one.gguf', 'one')]
  await assert.rejects(
    stageModels(models, { ...options, download: writingDownload({ 'one.gguf': 'other' }, []) }),
    /one\.gguf: sha256 .* does not match/)
  assert.deepEqual(readdirSync(options.cacheDir), [])
  assert.equal(existsSync(join(options.outDir, 'one.gguf')), false)
})

test('registry models are fetched through the registry client', async () => {
  const calls = []
  const registry = { client: async () => fakeRegistryClient(calls) }
  const download = modelDownloader({ registry, registryPrefix: REGISTRY_PREFIX, fetchUrl: assert.fail })
  await download({ file: 'one.gguf', registry_key: 'engine/one.gguf' }, '/tmp/one.part')
  assert.equal(calls.length, 1)
  const [path, source, options] = calls[0]
  assert.equal(path, `${REGISTRY_PREFIX}/engine/one.gguf`)
  assert.equal(source, REGISTRY_SOURCE)
  assert.equal(options.outputFile, '/tmp/one.part')
})

test('url models are streamed to the destination and HTTP errors fail', async (t) => {
  const { cacheDir } = scratch(t)
  const destination = join(cacheDir, 'two.bin')
  const registry = { client: assert.fail }
  const ok = modelDownloader({ registry, registryPrefix: REGISTRY_PREFIX, fetchUrl: async () => new Response('two') })
  mkdirSync(cacheDir)
  await ok({ file: 'two.bin', url: 'https://example.invalid/two.bin' }, destination)
  assert.equal(readFileSync(destination, 'utf8'), 'two')
  const missing = modelDownloader({
    registry, registryPrefix: REGISTRY_PREFIX, fetchUrl: async () => new Response('', { status: 404 }),
  })
  await assert.rejects(missing({ file: 'x', url: 'https://example.invalid/x' }, destination), /HTTP 404/)
})

test('the registry connects once, on first use, and closes only when connected', async () => {
  const calls = []
  let created = 0
  const registry = lazyRegistry(() => {
    created += 1
    return fakeRegistryClient(calls)
  })
  await registry.close()
  assert.equal(created, 0)
  assert.equal(await registry.client(), await registry.client())
  await registry.close()
  assert.equal(created, 1)
  assert.deepEqual(calls, ['ready', 'close'])
})

test('closing after a failed connection keeps the original error', async () => {
  const registry = lazyRegistry(() => ({ ready: async () => { throw new Error('offline') }, close: assert.fail }))
  await assert.rejects(registry.client(), /offline/)
  await registry.close()
})
