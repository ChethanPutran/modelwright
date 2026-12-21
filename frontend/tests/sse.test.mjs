// Server-sent events of the streamed assistant reply: parsing complete events and keeping the unfinished rest.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { parseSse, readSse } = await import('../src/services/sse.js');

test('complete events are parsed and a partial one is kept for the next chunk', () => {
  const { events, rest } = parseSse('event: text\ndata: {"text": "Hi "}\n\nevent: text\ndata: {"te');
  assert.deepEqual(events, [{ event: 'text', data: { text: 'Hi ' } }]);
  assert.equal(rest, 'event: text\ndata: {"te');
  const next = parseSse(`${rest}xt": "there"}\n\nevent: message\ndata: {"id": "am_1"}\n\n`);
  assert.deepEqual(next.events.map((e) => e.event), ['text', 'message']);
  assert.equal(next.rest, '');
});

test('readSse reads a body split anywhere, even inside a multi-byte character', async () => {
  const bytes = new TextEncoder().encode('event: text\ndata: {"text": "é"}\n\nevent: message\ndata: {"id": "x"}\n\n');
  const cut = bytes.indexOf(0xc3) + 1; // between the two bytes of "é"
  const chunks = [bytes.slice(0, cut), bytes.slice(cut)];
  const body = new ReadableStream({ start(c) { chunks.forEach((x) => c.enqueue(x)); c.close(); } });
  const seen = [];
  await readSse({ body }, (event, data) => seen.push([event, data]));
  assert.deepEqual(seen, [['text', { text: 'é' }], ['message', { id: 'x' }]]);
});
