import assert from 'node:assert/strict'
import { readFile, readdir } from 'node:fs/promises'
import { join } from 'node:path'

export async function readTrace(root) {
  const entries = await readdir(root)
  assert.equal(entries.length, 1)
  const directory = join(root, entries[0])
  const read = async file => (await readFile(join(directory, file + '.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse)
  const [run] = await read('run')
  return { directory, run, read }
}
