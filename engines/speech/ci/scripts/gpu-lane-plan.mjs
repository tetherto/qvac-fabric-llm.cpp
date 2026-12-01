#!/usr/bin/env node
/**
 * Usage: node engines/speech/ci/scripts/gpu-lane-plan.mjs --suite parakeet --backend metal
 */
import { appendFileSync } from 'node:fs'
import { parseArgs } from 'node:util'

import { formatOutputs, loadGpuLane, suitePlan } from './lib/gpu-lane.mjs'

const LIST_SEPARATOR = ' '

function parseOptions() {
  const { values } = parseArgs({ options: { suite: { type: 'string' }, backend: { type: 'string' } } })
  if (!values.suite || !values.backend) throw new Error('usage: gpu-lane-plan.mjs --suite <name> --backend <name>')
  return values
}

function main() {
  const { suite, backend } = parseOptions()
  const plan = suitePlan(loadGpuLane(), suite, backend)
  const outputs = formatOutputs({ tests: plan.tests.join(LIST_SEPARATOR), targets: plan.targets.join(LIST_SEPARATOR) })
  if (process.env.GITHUB_OUTPUT) appendFileSync(process.env.GITHUB_OUTPUT, outputs)
  process.stdout.write(outputs)
}

try {
  main()
} catch (error) {
  console.error(`gpu-lane-plan: ${error.message}`)
  process.exit(1)
}
