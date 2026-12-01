import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream, existsSync, mkdirSync, renameSync, rmSync, symlinkSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'

import { readRepoFile } from './runner-names.mjs'

export const GPU_LANE_MANIFEST = 'engines/speech/ci/gpu-lane.json'
export const BACKEND_PLACEHOLDER = '{backend}'
export const REGISTRY_SOURCE = 's3'
export const DOWNLOAD_TIMEOUT_MS = 60 * 60 * 1000
export const PARTIAL_SUFFIX = '.part'

const DIGEST_ALGORITHM = 'sha256'
const DIGEST_ENCODING = 'hex'

export function loadGpuLane() {
  return JSON.parse(readRepoFile(GPU_LANE_MANIFEST))
}

export function suitePlan(lane, suite, backend) {
  assertKnownBackend(lane, backend)
  const entries = selectEntries(suiteEntries(lane, suite), backend)
  return { tests: testNames(entries, backend), targets: buildTargets(entries) }
}

function assertKnownBackend(lane, backend) {
  if (!lane.backends.includes(backend)) {
    throw new Error(`unknown GPU backend ${backend}; expected one of: ${lane.backends.join(', ')}`)
  }
}

function suiteEntries(lane, suite) {
  const entries = lane.suites[suite]
  if (!entries) throw new Error(`unknown GPU suite ${suite}; expected one of: ${Object.keys(lane.suites).join(', ')}`)
  return entries
}

function selectEntries(entries, backend) {
  return entries.filter((entry) => !entry.backends || entry.backends.includes(backend))
}

function testNames(entries, backend) {
  return entries.map((entry) => entry.test.replaceAll(BACKEND_PLACEHOLDER, backend))
}

function buildTargets(entries) {
  return [...new Set(entries.map((entry) => entry.target))]
}

export function formatOutputs(outputs) {
  return Object.entries(outputs).map(([name, value]) => `${name}=${value}\n`).join('')
}

export async function sha256File(path) {
  const hash = createHash(DIGEST_ALGORITHM)
  for await (const chunk of createReadStream(path)) hash.update(chunk)
  return hash.digest(DIGEST_ENCODING)
}

export async function stageModels(models, options) {
  const absolute = { ...options, cacheDir: resolve(options.cacheDir), outDir: resolve(options.outDir) }
  createDirectories([absolute.cacheDir, absolute.outDir])
  await stageEach(models, absolute)
}

function createDirectories(directories) {
  for (const directory of directories) mkdirSync(directory, { recursive: true })
}

async function stageEach(models, options) {
  for (const model of models) await stageModel(model, options)
}

async function stageModel(model, { cacheDir, outDir, download, log = console.log }) {
  const cached = join(cacheDir, model.file)
  if (await hasDigest(cached, model.sha256)) {
    log(`cached ${model.file}`)
  } else {
    log(`fetch ${model.file}`)
    await fetchModel(model, cached, download)
  }
  linkModel(cached, join(outDir, model.file))
}

async function hasDigest(path, sha256) {
  return existsSync(path) && (await sha256File(path)) === sha256
}

async function fetchModel(model, cached, download) {
  const partial = `${cached}${PARTIAL_SUFFIX}-${process.pid}`
  try {
    await download(model, partial)
    await assertDigest(model, partial)
    renameSync(partial, cached)
  } finally {
    rmSync(partial, { force: true })
  }
}

async function assertDigest(model, path) {
  const digest = await sha256File(path)
  if (digest !== model.sha256) {
    throw new Error(`${model.file}: ${DIGEST_ALGORITHM} ${digest} does not match the manifest ${model.sha256}`)
  }
}

function linkModel(cached, staged) {
  rmSync(staged, { force: true })
  symlinkSync(cached, staged)
}

export function modelDownloader({ registry, registryPrefix, fetchUrl = fetch }) {
  return (model, destination) => (model.registry_key
    ? downloadFromRegistry(registry, `${registryPrefix}/${model.registry_key}`, destination)
    : downloadFromUrl(fetchUrl, model.url, destination))
}

async function downloadFromRegistry(registry, path, destination) {
  const client = await registry.client()
  await client.downloadModel(path, REGISTRY_SOURCE, { outputFile: destination, timeout: DOWNLOAD_TIMEOUT_MS })
}

async function downloadFromUrl(fetchUrl, url, destination) {
  const response = await fetchUrl(url)
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`)
  await pipeline(Readable.fromWeb(response.body), createWriteStream(destination))
}

export function lazyRegistry(createClient) {
  let connection = null
  return {
    client: () => (connection ??= connect(createClient)),
    close: () => (connection ? disconnect(connection) : Promise.resolve()),
  }
}

async function connect(createClient) {
  const client = createClient()
  await client.ready()
  return client
}

async function disconnect(connection) {
  const client = await connection.catch(() => null)
  if (client) await client.close()
}
