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

test('the state of an installed plugin says why it does not run', () => {
  const state = (over) => a.stateText({ compatible: true, enabled: true, status: 'loaded', ...over });
  assert.equal(state({}), 'Enabled');
  assert.equal(state({ enabled: false, status: 'disabled' }), 'Disabled');
  assert.match(state({ status: 'failed' }), /failed to load/);
  assert.match(state({ compatible: false, enabled: false }), /incompatible/);
});

test('an update is followed until the copy is up to date', () => {
  const copy = (id, update = null) => ({ id, update });
  const before = [copy('rl', { state: 'installing' }), copy('sciml', { state: 'installing' }), copy('audio')];
  const after = [copy('rl'), copy('sciml', { state: 'failed', message: 'no network' }), copy('audio')];
  assert.deepEqual(a.updating(before).map((p) => p.id), ['rl', 'sciml']);
  assert.deepEqual(a.justUpdated(before, after).map((p) => p.id), ['rl']);
  assert.deepEqual(a.justUpdated(null, after), []);
});

test('an installation or update that fails is reported once, not when it had failed before', () => {
  const failed = plugin('sciml', false, 'failed');
  const after = [failed, plugin('rl', false, 'installing')];
  assert.deepEqual(a.justFailedInstall([plugin('sciml', false, 'installing')], after), [failed]);
  assert.deepEqual(a.justFailedInstall(after, after), []);
  assert.deepEqual(a.justFailedInstall(null, after), []);
  const updated = { id: 'p1', update: { state: 'failed' } };
  assert.deepEqual(a.justFailedUpdate([{ id: 'p1', update: { state: 'installing' } }], [updated]), [updated]);
  assert.deepEqual(a.justFailedUpdate([updated], [updated]), []);
});
