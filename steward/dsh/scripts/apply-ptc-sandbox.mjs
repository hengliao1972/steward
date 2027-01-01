#!/usr/bin/env node
// Apply the Steward PTC sandbox hardening to the installed DSH PTC runtime.
//
// `pnpm install` owns dsh/node_modules, so the hardening lives in
// guard/ptc-runtime-sandbox.patch and is applied after every install by this script (called from
// scripts/setup-dsh-profiles.sh and setup-dsh-profiles.ps1; run it directly after a manual
// install). The script is idempotent and fails loudly if the installed runtime no longer matches
// the patch, so a DSH upgrade cannot silently run robot programs without the sandbox.
//
// For both launch modes (persistent REPL and one-shot process) the patch starts the Node child
// with:
//   * --permission --allow-fs-read=<dsh tree> --allow-fs-read=<evaluation cwd>: read-only access
//     to the runtime itself and the robot workspace, no writes, no child processes;
//   * --import guard/ptc-network-guard.mjs: refuses network modules, fetch/WebSocket/EventSource
//     and process.getBuiltinModule(network) while a model program runs (Node's permission model
//     does not cover sockets).

import { existsSync, readdirSync, readFileSync, realpathSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const dshRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const guard = join(dshRoot, 'guard', 'ptc-network-guard.mjs');
const patchFile = join(dshRoot, 'guard', 'ptc-runtime-sandbox.patch');
const checkOnly = process.argv.includes('--check');

function fail(message) {
  console.error(`apply-ptc-sandbox: ${message}`);
  process.exit(1);
}

if (!existsSync(guard)) fail(`missing network guard ${guard}`);
if (!existsSync(patchFile)) fail(`missing sandbox patch ${patchFile}`);

function installedLibraries() {
  const found = new Set();
  const pnpm = join(dshRoot, 'node_modules', '.pnpm');
  if (existsSync(pnpm)) {
    for (const entry of readdirSync(pnpm)) {
      const lib = join(pnpm, entry, 'node_modules', '@deepseek-ai', 'dsh-ptc-runtime-node', 'lib');
      if (existsSync(join(lib, 'index.js'))) found.add(realpathSync(lib));
    }
  }
  const direct = join(dshRoot, 'node_modules', '@deepseek-ai', 'dsh-ptc-runtime-node', 'lib');
  if (existsSync(join(direct, 'index.js'))) found.add(realpathSync(direct));
  return [...found];
}

function parsePatch(text) {
  const files = [];
  let file = null;
  let hunk = null;
  for (const line of text.split(/\r?\n/)) {
    if (line.startsWith('--- ')) {
      file = { name: line.slice(4).trim().replace(/^a\//, ''), hunks: [] };
      files.push(file);
      hunk = null;
    } else if (line.startsWith('+++ ')) {
      if (!file) fail('patch has +++ without ---');
      hunk = null;
    } else if (line.startsWith('@@')) {
      if (!file) fail('patch has a hunk without a file');
      hunk = { oldLines: [], newLines: [] };
      file.hunks.push(hunk);
    } else if (hunk && line.startsWith('+')) {
      hunk.newLines.push(line.slice(1));
    } else if (hunk && line.startsWith('-')) {
      hunk.oldLines.push(line.slice(1));
    } else if (hunk && line.startsWith(' ')) {
      hunk.oldLines.push(line.slice(1));
      hunk.newLines.push(line.slice(1));
    }
  }
  for (const entry of files) {
    if (!entry.hunks.length) fail(`patch section ${entry.name} has no hunks`);
  }
  return files;
}

function findBlock(lines, block) {
  const hits = [];
  for (let start = 0; start + block.length <= lines.length; start++) {
    let matches = true;
    for (let offset = 0; offset < block.length; offset++) {
      if (lines[start + offset] !== block[offset]) {
        matches = false;
        break;
      }
    }
    if (matches) hits.push(start);
  }
  return hits;
}

function applyFile(path, hunks) {
  const original = readFileSync(path, 'utf8');
  const eol = original.includes('\r\n') ? '\r\n' : '\n';
  const lines = original.replace(/\r\n/g, '\n').split('\n');
  let changed = false;
  for (const hunk of hunks) {
    const oldHits = findBlock(lines, hunk.oldLines);
    const newHits = findBlock(lines, hunk.newLines);
    if (oldHits.length === 0 && newHits.length === 1) continue; // hunk already applied
    if (oldHits.length !== 1) {
      fail(`${path}: patch hunk matched ${oldHits.length} times (expected 1) near "${hunk.oldLines[0].trim()}"`);
    }
    lines.splice(oldHits[0], hunk.oldLines.length, ...hunk.newLines);
    changed = true;
  }
  return { changed, content: lines.join('\n').replace(/\n/g, eol) };
}

function replaceFile(path, content) {
  // Never write through the installed path: pnpm hardlinks node_modules files to its
  // content-addressable store, so truncating that inode would mutate the shared store object
  // for every project. A fresh inode installed by rename keeps the store pristine.
  const temp = `${path}.ptc-sandbox-${process.pid}.tmp`;
  writeFileSync(temp, content, 'utf8');
  try {
    renameSync(temp, path);
  } catch {
    unlinkSync(path);
    renameSync(temp, path);
  }
}

const patches = parsePatch(readFileSync(patchFile, 'utf8'));
const libraries = installedLibraries();
if (!libraries.length) {
  fail('@deepseek-ai/dsh-ptc-runtime-node is not installed under dsh/node_modules; run pnpm install in dsh/ first');
}

let pending = 0;
for (const lib of libraries) {
  for (const entry of patches) {
    const target = join(lib, entry.name);
    if (!existsSync(target)) fail(`missing runtime file ${target}`);
    const { changed, content } = applyFile(target, entry.hunks);
    if (!changed) continue;
    pending += 1;
    if (checkOnly) {
      console.error(`apply-ptc-sandbox: not patched: ${target}`);
    } else {
      replaceFile(target, content);
      console.log(`patched ${target}`);
    }
  }
}
if (checkOnly && pending) process.exit(1);
console.log(`PTC sandbox ${pending ? 'applied' : 'already applied'} (${libraries.length} runtime package${libraries.length === 1 ? '' : 's'})`);
