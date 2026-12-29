// The rules that keep the screens usable on phones and tablets (ISS-0700, ISS-0701; docs/design/d10-visual-editor.md §3).
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { test } from 'node:test';
import { tapToAdd } from '../src/components/ui/tapToAdd.js';

const SRC = new URL('../src/', import.meta.url);
const files = readdirSync(SRC, { recursive: true }).map(String).filter((f) => /\.(jsx?|css)$/.test(f));
const read = (name) => readFileSync(new URL(name, SRC), 'utf8');

const click = (pointerType) => ({ nativeEvent: { pointerType } });

test('a tap adds a palette item once, also when the browser reports a double click after it', () => {
  let added = 0;
  const row = tapToAdd(() => { added += 1; });
  row.onClick(click('touch'));
  row.onDoubleClick();
  assert.equal(added, 1);
});

test('with a mouse one click does nothing and a double click adds', () => {
  let added = 0;
  const row = tapToAdd(() => { added += 1; });
  row.onClick(click('mouse'));
  assert.equal(added, 0);
  row.onClick(click('mouse'));
  row.onDoubleClick();
  assert.equal(added, 1);
});

test('heights use dvh: 100vh is taller than a phone window while its address bar shows', () => {
  assert.deepEqual(files.filter((f) => /\b100vh\b/.test(read(f))), []);
});

test('a drawer that opens over the page goes over the toolbar', () => {
  assert.match(read('components/Theme.jsx'), /MuiModal-root': \{ zIndex: 1300 \}/);
});

test('the page may be zoomed and is as wide as the window', () => {
  const viewport = readFileSync(new URL('../index.html', import.meta.url), 'utf8').match(/<meta name="viewport" content="([^"]*)"/)?.[1] || '';
  assert.match(viewport, /width=device-width/);
  assert.doesNotMatch(viewport, /user-scalable=no|maximum-scale/);
});

test('a control that resets its styles keeps a position, which its larger touch area is placed on', () => {
  const resets = files.flatMap((f) => (read(f).match(/\{[^{}]*all: 'unset'[^{}]*/g) || []).map((style) => [f, style]));
  assert.ok(resets.length > 0);
  assert.deepEqual(resets.filter(([, style]) => !/position: '(relative|absolute)'/.test(style)), []);
});

test('a card as wide as the window includes its padding: no screen before sign-in scrolls sideways', () => {
  for (const name of ['components/StageCatalogGate.jsx', 'pages/AcceptInvite.jsx']) {
    const cards = read(name).match(/<Paper[^>]*sx=\{\{[^}]*\}\}/g) || [];
    assert.ok(cards.length > 0, name);
    assert.deepEqual(cards.filter((card) => !card.includes("boxSizing: 'border-box'")), []);
  }
});
