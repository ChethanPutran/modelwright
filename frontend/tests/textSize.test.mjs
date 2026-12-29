// No text of the interface is under 12 px (ISS-0685). Letters and numbers inside a small avatar or pin are the exception.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

const SRC = new URL('../src/', import.meta.url);
const SMALL = /(?:fontSize: ['"]?|fontSize=")(?:[89]|1[01])(?:\.\d+)?(?!\d|\.|rem|em|%)|fontSize: ['"]0\.(?:[0-6]\d*|7[0-4]\d*)rem/;

test('styles and chart labels use at least 12 px', () => {
  const files = readdirSync(SRC, { recursive: true }).filter((f) => /\.jsx?$/.test(f));
  assert.ok(files.length > 300, `only ${files.length} files found`);
  const small = files.flatMap((file) => readFileSync(new URL(file, SRC), 'utf8').split('\n')
    .flatMap((line, i) => (SMALL.test(line) ? [`${file}:${i + 1} ${line.trim().slice(0, 100)}`] : [])));
  assert.deepEqual(small, []);
});

test('the check finds small text', () => {
  for (const line of ['{ fontSize: 11 }', '{ fontSize: 11.5, x }', "{ fontSize: '10px' }", "{ fontSize: '0.6875rem' }", '<text fontSize="10">']) assert.match(line, SMALL);
  for (const line of ['{ fontSize: 12 }', "{ fontSize: '0.75rem' }", "{ fontSize: '0.92em' }", '<text fontSize="12">', '{ fontSize: 110 }']) assert.doesNotMatch(line, SMALL);
});
