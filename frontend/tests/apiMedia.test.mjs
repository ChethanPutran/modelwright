// A plain src on <img>, <audio> or <video> sends no bearer token or project, so a file of the API has to go through
// ApiImage / ApiAudio / ApiVideo (ISS-0222, ISS-0161).
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import test from 'node:test';

const SRC = new URL('../src/', import.meta.url);
const PLAIN_MEDIA = /<(img|audio|video|source)\b[^>]*\bsrc=\{[^}]*(fileUrl|previewFileUrl|baseURL)/;

test('no media element loads an API file without the token', () => {
  const offending = readdirSync(SRC, { recursive: true })
    .filter((name) => name.endsWith('.jsx'))
    .filter((name) => PLAIN_MEDIA.test(readFileSync(new URL(name, SRC), 'utf8')));
  assert.deepEqual(offending, []);
});
