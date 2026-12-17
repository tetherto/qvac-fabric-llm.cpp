#!/usr/bin/env node
/**
 * Usage: REGISTRY_CLIENT=<@qvac/registry-client dir> node engines/speech/ci/scripts/stage-gpu-fixtures.mjs --cache <dir> --out <dir>
 */
import { createRequire } from 'node:module'
import { parseArgs } from 'node:util'

import { lazyRegistry, loadGpuLane, modelDownloader, stageModels } from './lib/gpu-lane.mjs'

const REGISTRY_CLIENT_ENV = 'REGISTRY_CLIENT'

function createRegistryClient() {
  const modulePath = process.env[REGISTRY_CLIENT_ENV]
  if (!modulePath) throw new Error(`${REGISTRY_CLIENT_ENV} must point at an installed @qvac/registry-client`)
  const { QVACRegistryClient } = createRequire(import.meta.url)(modulePath)
  return new QVACRegistryClient()
}

function parseOptions() {
  const { values } = parseArgs({ options: { cache: { type: 'string' }, out: { type: 'string' } } })
  if (!values.cache || !values.out) throw new Error('usage: stage-gpu-fixtures.mjs --cache <dir> --out <dir>')
  return values
}

async function main() {
  const { cache, out } = parseOptions()
  const lane = loadGpuLane()
  const registry = lazyRegistry(createRegistryClient)
  try {
    const download = modelDownloader({ registry, registryPrefix: lane.registry_prefix })
    await stageModels(lane.models, { cacheDir: cache, outDir: out, download })
  } finally {
    await registry.close()
  }
}

main().catch((error) => {
  console.error(`stage-gpu-fixtures: ${error.message}`)
  process.exit(1)
})
