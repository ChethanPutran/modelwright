// The Plugins screen's list of plugins that can be installed: when to ask again, and what has just been installed.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const a = await import('../src/pages/Plugins/availability.js');

const plugin = (name, installed, install_state = 'idle') => ({ name, installed, install_state });

test('the list is asked again only while a plugin is being installed', () => {
  assert.equal(a.installing(null), false);
  assert.equal(a.installing([plugin('rl', false), plugin('sciml', false, 'failed')]), false);
  assert.equal(a.installing([plugin('rl', false), plugin('sciml', false, 'installing')]), true);
});

test('a plugin that was missing and is now installed is reported once', () => {
  const before = [plugin('rl', true), plugin('sciml', false, 'installing')];
  const after = [plugin('rl', true), plugin('sciml', true, 'installed')];
  assert.deepEqual(a.justInstalled(before, after), ['sciml']);
  assert.deepEqual(a.justInstalled(after, after), []);
});
