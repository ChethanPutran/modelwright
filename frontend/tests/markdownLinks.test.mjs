// Links in the assistant's replies: only pages of the app and websites are links.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { linkTarget } = await import('../src/components/assistant/markdownLinks.js');

test('a path of the app opens in place, a website by its address', () => {
  assert.deepEqual(linkTarget('/automations?new=1'), { to: '/automations?new=1' });
  assert.deepEqual(linkTarget('https://huggingface.co'), { href: 'https://huggingface.co' });
});

test('scripts, other schemes and addresses that only look like paths are not links', () => {
  ['javascript:alert(1)', 'data:text/html,x', '//evil.example', '/\\evil.example', '', undefined, 'runs'].forEach((href) => {
    assert.equal(linkTarget(href), null, String(href));
  });
});
