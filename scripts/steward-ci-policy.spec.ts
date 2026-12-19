import { readFileSync, readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { runInNewContext } from 'node:vm'
import { load } from 'js-yaml'
import { describe, expect, it } from 'vitest'

const directory = resolve(import.meta.dirname, '../.github/workflows')
const upstream = 'deepseek-harness/deepseek-harness'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function workflow(file: string) {
  const value = load(readFileSync(resolve(directory, file), 'utf8'))
  if (!isRecord(value) || !isRecord(value.on) || !isRecord(value.jobs)) {
    throw new TypeError(`${file} must define events and jobs`)
  }
  return { events: value.on, jobs: value.jobs }
}

function admitted(condition: unknown, repository: string, event_name: string, cancelled = false, ref = 'refs/heads/master') {
  if (condition === undefined) return true
  if (typeof condition === 'boolean') return condition
  if (typeof condition !== 'string') throw new TypeError('Job condition must be an expression')
  const expression = condition.trim().replace(/^\$\{\{\s*|\s*\}\}$/g, '')
  return Boolean(runInNewContext(expression, {
    github: { repository, event_name, ref, event: { pull_request: { draft: false,
      head: { repo: { fork: false } }, user: { login: 'maintainer' } } } },
    inputs: { suite: 'wine' },
    vars: { MERGE_POLICY_HEAD_DIFF: 'block', MERGE_POLICY_REVIEW: 'block',
      MERGE_POLICY_MASTER_DIFF: 'block', MERGE_POLICY_PRE_MERGE: 'block' },
    needs: { master: { result: 'success' } },
    cancelled: () => cancelled,
    always: () => true,
    success: () => !cancelled,
    failure: () => false,
  }, { timeout: 1000 }))
}

describe('Steward automatic CI policy', () => {
  it('rejects every inherited automatic job in Steward forks, including push and completion events', () => {
    let checked = 0
    for (const file of readdirSync(directory).filter(file => /\.ya?ml$/.test(file))) {
      const { events, jobs } = workflow(file)
      const automatic = Object.keys(events).filter(event => !['workflow_dispatch', 'workflow_call'].includes(event))
      for (const event of automatic) {
        for (const [name, job] of Object.entries(jobs)) {
          if (!isRecord(job)) throw new TypeError(`${file}/${name} must define a job`)
          for (const repository of ['Mrhonor/steward', 'hengliao1972/steward']) {
            for (const cancelled of [false, true]) {
              expect(admitted(job.if, repository, event, cancelled), `${file}/${name}: ${event} in ${repository}`)
                .toBe(false)
              checked++
            }
          }
        }
      }
    }
    expect(checked).toBeGreaterThan(100)
  })

  it('keeps upstream master validation and trusted E2E admission', () => {
    for (const name of ['python-runtime', 'windows', 'serial-linux-selfhosted', 'serial-windows']) {
      const job = workflow('ci-master.yml').jobs[name]
      if (!isRecord(job)) throw new TypeError(`Missing ${name}`)
      expect(admitted(job.if, upstream, 'push')).toBe(true)
      expect(admitted(job.if, upstream, 'push', false, 'refs/heads/topic')).toBe(false)
    }
    const e2e = workflow('e2e.yml').jobs.e2e
    if (!isRecord(e2e)) throw new TypeError('Missing E2E job')
    expect(admitted(e2e.if, upstream, 'push')).toBe(true)
    expect(admitted(e2e.if, upstream, 'schedule')).toBe(true)
  })

  it('retains upstream release, native, Sandbox and Policy jobs', () => {
    for (const [file, names, event] of [
      ['release.yml', ['dependencies', 'pack'], 'push'],
      ['release-vendor.yml', ['pack'], 'push'],
      ['node-addon-system.yml', ['matrix', 'native'], 'push'],
      ['sandbox.yml', ['sandbox-e2e', 'unit-darwin'], 'push'],
      ['expected-filenames.yml', ['expected-filenames'], 'pull_request'],
      ['pr-check-on-head-branch.yml', ['master', 'pre-merge'], 'pull_request_target'],
      ['pr-check-after-approve.yml', ['approve', 'review'], 'pull_request_target'],
      ['pr-check-on-base-branch.yml', ['recheck'], 'push'],
    ] as const) {
      for (const name of names) {
        const job = workflow(file).jobs[name]
        if (!isRecord(job)) throw new TypeError(`Missing ${file}/${name}`)
        expect(admitted(job.if, upstream, event), `${file}/${name}`).toBe(true)
      }
    }
  })

  it('runs Steward suites only on manual dispatch and reports extensions independently', () => {
    const { events, jobs } = workflow('ci-steward.yml')
    expect(events).toEqual({ workflow_dispatch: null })
    for (const id of ['steward-core', 'steward-live-sam', 'steward-extensions']) {
      const job = jobs[id]
      if (!isRecord(job)) throw new TypeError(`Missing Steward job ${id}`)
      expect(job.if).toBeUndefined()
      expect(job.needs).toBeUndefined()
      expect(job['continue-on-error']).toBeUndefined()
    }
    expect(jobs['steward-checks-passed']).toMatchObject({
      name: 'Steward manual checks passed',
      needs: ['steward-core', 'steward-live-sam'],
      if: '${{ always() }}',
    })
    const verdict = jobs['steward-checks-passed']
    if (!isRecord(verdict) || !Array.isArray(verdict.steps)) throw new TypeError('Missing Steward verdict step')
    const verdictStep = verdict.steps.filter(isRecord)[0]
    expect(verdictStep?.env).toEqual({
      CORE_RESULT: '${{ needs.steward-core.result }}',
      LIVE_SAM_RESULT: '${{ needs.steward-live-sam.result }}',
    })
    expect(verdictStep?.run).toContain('test "$CORE_RESULT" = success && test "$LIVE_SAM_RESULT" = success')

    const liveSam = jobs['steward-live-sam']
    if (!isRecord(liveSam) || !Array.isArray(liveSam.steps)) throw new TypeError('Missing live SAM steps')
    const samStep = liveSam.steps.filter(isRecord).find(step => step.name === 'Verify live SAM segmentation with the Steward client')
    expect(samStep?.run).toBe('uv run --locked --group dev python -m pytest tests/sam_live.py --steward-suite=core -ra')
    expect(samStep?.if).toBeUndefined()
    expect(samStep?.['continue-on-error']).toBeUndefined()
    const extensions = jobs['steward-extensions']
    if (!isRecord(extensions) || !Array.isArray(extensions.steps)) throw new TypeError('Missing Steward extension steps')
    expect(extensions.env).toMatchObject({
      MUJOCO_GL: 'egl',
      PYOPENGL_PLATFORM: 'egl',
      LIBGL_ALWAYS_SOFTWARE: '1',
      STEWARD_TEST_AGILEX_USD: '1',
    })
    expect(extensions.strategy).toMatchObject({
      'fail-fast': false,
      matrix: {
        include: [
          { harness: true, selection: 'not (test_cobot_ego.py or test_chores.py or test_puzzle.py)' },
          { harness: false, selection: 'test_chores.py or test_puzzle.py' },
          { harness: false, selection: 'test_cobot_ego.py and not agilex-usd' },
          { harness: false, selection: 'test_cobot_ego.py and agilex-usd' },
        ],
      },
    })
    expect(extensions.steps.filter(isRecord).find(step => step.name === 'Run optional Steward Python tests'))
      .toMatchObject({
        if: "${{ !cancelled() && steps.steward-deps.outcome == 'success' }}",
        env: { STEWARD_LOCALIZATION_EXPERIMENT: '1', SELECTION: '${{ matrix.selection }}' },
        run: 'uv run --locked --extra usd python -m pytest tests --steward-suite=extensions -k "$SELECTION" -ra',
      })
    const runs = extensions.steps.filter(isRecord).map(step => step.run)
    for (const command of ['python -m pytest rsi/tests', 'python -m pytest tests --steward-suite=extensions',
      'node --test test/*.test.mjs']) {
      expect(runs).toContainEqual(expect.stringContaining(command))
    }
  })
})
