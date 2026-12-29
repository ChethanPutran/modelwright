// Every canvas uses one diagram library, and the shared style files hold only rules that some screen uses (ISS-0695).
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { test } from 'node:test';

const SRC = new URL('../src/', import.meta.url);
const files = readdirSync(SRC, { recursive: true }).map(String);
const read = (name) => readFileSync(new URL(name, SRC), 'utf8');
const code = files.filter((f) => /\.jsx?$/.test(f)).map(read).join('\n');

test('no screen imports the old reactflow package', () => {
  assert.doesNotMatch(code, /from ['"]reactflow['"]|import ['"]reactflow/);
});

test('every canvas chooses its colour mode, so dark mode does not repaint it', () => {
  const canvases = files.filter((f) => f.endsWith('.jsx') && /<ReactFlow\s/.test(read(f)));
  assert.ok(canvases.length >= 4);
  assert.deepEqual(canvases.filter((f) => !read(f).includes('forceColorMode=')), []);
});

test('every class in a style file is used by a screen', () => {
  const unused = files.filter((f) => f.endsWith('.css')).flatMap((f) => {
    const selectors = [...read(f).replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]+)\{/g)].map((m) => m[1]).join(' ');
    return [...selectors.matchAll(/\.([A-Za-z_][\w-]*)/g)].map((m) => m[1]).filter((name) => !code.includes(name));
  });
  assert.deepEqual(unused, []);
});
