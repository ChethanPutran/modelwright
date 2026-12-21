// Server-sent events from a POST (the assistant's streamed replies). EventSource cannot POST, so the response body is
// read with fetch; this module only parses the stream and is pure, so it is unit tested.

/** Split buffered text into complete events and the unfinished rest: { events: [{ event, data }], rest }. */
export function parseSse(buffer) {
  const blocks = buffer.split('\n\n');
  const rest = blocks.pop();
  const events = [];
  for (const block of blocks) {
    let event = 'message';
    const data = [];
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) data.push(line.slice(5).trimStart());
    }
    if (data.length) events.push({ event, data: JSON.parse(data.join('\n')) });
  }
  return { events, rest };
}

/** Read a fetch Response body as SSE, calling onEvent(event, data) for each complete event. */
export async function readSse(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const { events, rest } = parseSse(buffer);
    buffer = rest;
    events.forEach(({ event, data }) => onEvent(event, data));
    if (done) break;
  }
}
